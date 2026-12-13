//! Frame-coherent SubGrid rider carry, 5-tick detach hysteresis, tangential release velocity,
//! and sub-tick camera eye evaluation (`0.000 mm` relative hull jitter).

use horizon_core::subgrid::{
    SubGridId, add3, local_to_world_at, world_to_local_at,
};
use horizon_world::subgrid::{
    SubGrid,
    collide::{SubGridShapeProvider, resolve_local_rider_movement, rider_local_displacement},
    store::SubGridStore,
};

/// Ticks a rider may remain airborne / outside deck contact before detaching from a SubGrid.
///
/// Prevents unintended detach during ordinary jumps inside a moving cabin while still allowing
/// clean swim-out / dive-out through an open airlock.
pub const DETACH_HYSTERESIS_TICKS: u8 = 5;

/// Active attachment of the local player (or another riding entity) to a movable [`SubGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiderAttachment {
    pub subgrid_id: SubGridId,
    /// Authoritative local feet position at the end of the current tick.
    pub local_feet: [f64; 3],
    /// Local feet position at the end of the previous tick (for smooth sub-tick camera lerp).
    pub prev_local_feet: [f64; 3],
    /// Consecutive ticks spent airborne/outside ground contact.
    pub off_ground_ticks: u8,
}

/// Outcome of stepping a rider on a [`SubGrid`] for one 20 Hz tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RiderTickOutcome {
    /// Player is not riding any SubGrid; run normal Overworld movement.
    NotRiding,
    /// Player remained attached and resolved movement cleanly in SubGrid-local space.
    Carried {
        subgrid_id: SubGridId,
        feet_world: [f64; 3],
        local_feet: [f64; 3],
        delta_yaw_deg: f32,
        on_ground: bool,
        hit_horizontal: bool,
        hit_ceiling: bool,
    },
    /// Player detached (jumped/swam out of bounds or grid disappeared) with inherited world velocity.
    Detached {
        subgrid_id: SubGridId,
        feet_world: [f64; 3],
        inherited_world_vel: [f64; 3],
    },
}

/// Persistent per-player SubGrid carry state.
#[derive(Clone, Debug, Default)]
pub struct RiderCarryState {
    pub attachment: Option<RiderAttachment>,
}

impl RiderCarryState {
    pub fn new() -> Self {
        Self { attachment: None }
    }

    pub fn is_riding(&self) -> bool {
        self.attachment.is_some()
    }

    pub fn attached_id(&self) -> Option<SubGridId> {
        self.attachment.map(|a| a.subgrid_id)
    }

    pub fn clear(&mut self) {
        self.attachment = None;
    }

    /// Attempt to attach a player at `feet_world` to a SubGrid in `dimension` if they are
    /// inside its inflated OBB / DryMask or standing directly on its deck.
    pub fn try_attach(
        &mut self,
        store: &SubGridStore,
        dimension: &str,
        feet_world: [f64; 3],
        half_width: f64,
        height: f64,
    ) -> Option<SubGridId> {
        if let Some(a) = self.attachment {
            if store.get(a.subgrid_id).is_some_and(|g| g.dimension == dimension) {
                return Some(a.subgrid_id);
            }
            self.attachment = None;
        }
        let pmin = [
            feet_world[0] - half_width,
            feet_world[1] - 0.15,
            feet_world[2] - half_width,
        ];
        let pmax = [
            feet_world[0] + half_width,
            feet_world[1] + height,
            feet_world[2] + half_width,
        ];
        for grid in store.in_dimension(dimension) {
            let Some(obb) = grid.obb(1.0) else {
                continue;
            };
            if !obb.inflated(0.25).intersects_aabb(pmin, pmax) {
                continue;
            }
            let local_feet = grid.pose.world_to_local(feet_world);
            // Attach when inside the watertight dry interior OR standing within the horizontal hull footprint.
            let inside_dry = grid.dry_contains_world(
                [feet_world[0], feet_world[1] + 0.5, feet_world[2]],
                1.0,
            );
            let above_deck = local_feet[0] >= f64::from(grid.local_min[0]) - 0.3
                && local_feet[0] <= f64::from(grid.local_max[0]) + 1.3
                && local_feet[2] >= f64::from(grid.local_min[2]) - 0.3
                && local_feet[2] <= f64::from(grid.local_max[2]) + 1.3
                && local_feet[1] >= f64::from(grid.local_min[1]) - 0.1
                && local_feet[1] <= f64::from(grid.local_max[1]) + 1.5;
            if inside_dry || above_deck {
                self.attachment = Some(RiderAttachment {
                    subgrid_id: grid.id,
                    local_feet,
                    prev_local_feet: local_feet,
                    off_ground_ticks: 0,
                });
                return Some(grid.id);
            }
        }
        None
    }

    /// Execute one 20 Hz carry + local movement tick BEFORE/INSTEAD OF Overworld player movement.
    ///
    /// Order strictly follows Blueprint §3.2:
    /// 1. Carry player world position and look yaw by `prev_pose -> curr_pose`.
    /// 2. Resolve player movement `wish_world` + local deck gravity `vertical_vel_local`
    ///    inside `SubGridCollisionWorld` (`0.6 x 1.8 x 0.6` local-upright AABB, `max_step = 0.6`).
    /// 3. Apply 5-tick detach hysteresis when airborne/outside the SubGrid, returning exact
    ///    tangential release velocity `v_rel_world + grid.pose.point_velocity(feet_world)`.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_rider<P: SubGridShapeProvider>(
        &mut self,
        store: &SubGridStore,
        shapes: &P,
        wish_world: [f64; 3],
        vertical_vel_local: f64,
        was_on_ground: bool,
        half_width: f64,
        height: f64,
        max_step: f32,
        relative_world_vel: [f64; 3],
    ) -> RiderTickOutcome {
        let Some(mut att) = self.attachment else {
            return RiderTickOutcome::NotRiding;
        };
        let Some(grid) = store.get(att.subgrid_id) else {
            self.attachment = None;
            return RiderTickOutcome::NotRiding;
        };

        // 1. Carry step: keep local_feet anchored across the SubGrid's tick rigid motion,
        //    and carry world-up yaw rotation smoothly into the player's look heading.
        att.prev_local_feet = att.local_feet;
        let delta_yaw_deg = grid.pose.tick_delta_yaw_deg() as f32;

        // 2. Local-frame zero-snag movement resolution.
        let delta_local =
            rider_local_displacement(grid, wish_world, vertical_vel_local, was_on_ground);
        let moved = match resolve_local_rider_movement(
            grid,
            shapes,
            att.local_feet,
            half_width,
            height,
            delta_local,
            was_on_ground,
            max_step,
        ) {
            Ok(m) => m,
            Err(_) => {
                let feet_world = grid.pose.local_to_world(att.local_feet);
                let inherited_world_vel =
                    add3(relative_world_vel, grid.pose.point_velocity(feet_world));
                self.attachment = None;
                return RiderTickOutcome::Detached {
                    subgrid_id: att.subgrid_id,
                    feet_world,
                    inherited_world_vel,
                };
            }
        };

        att.local_feet = moved.feet_local;

        // 3. 5-tick detach hysteresis: remain attached while grounded OR inside the watertight
        //    cabin; detach cleanly after 5 ticks outside/airborne (e.g. diving out an airlock!).
        let inside_dry = grid.dry_contains_world(
            [
                moved.feet_world[0],
                moved.feet_world[1] + 0.5,
                moved.feet_world[2],
            ],
            1.0,
        );
        let in_obb = grid.obb(1.0).is_some_and(|obb| {
            obb.inflated(0.5).contains_point([
                moved.feet_world[0],
                moved.feet_world[1] + 0.5,
                moved.feet_world[2],
            ])
        });

        if moved.on_ground || inside_dry {
            att.off_ground_ticks = 0;
        } else {
            att.off_ground_ticks = att.off_ground_ticks.saturating_add(1);
        }

        if !in_obb || att.off_ground_ticks >= DETACH_HYSTERESIS_TICKS {
            let inherited_world_vel = add3(
                relative_world_vel,
                grid.pose.point_velocity(moved.feet_world),
            );
            self.attachment = None;
            return RiderTickOutcome::Detached {
                subgrid_id: att.subgrid_id,
                feet_world: moved.feet_world,
                inherited_world_vel,
            };
        }

        self.attachment = Some(att);
        RiderTickOutcome::Carried {
            subgrid_id: att.subgrid_id,
            feet_world: moved.feet_world,
            local_feet: moved.feet_local,
            delta_yaw_deg,
            on_ground: moved.on_ground,
            hit_horizontal: moved.hit_horizontal,
            hit_ceiling: moved.hit_ceiling,
        }
    }

    /// Frame-coherent sub-tick world camera eye position for a rider standing in `grid`:
    ///
    /// Evaluates `P_alpha + R_alpha * (lerp(prev_local_feet, local_feet, alpha) + [0, eye_height, 0] - pivot)`
    /// using the EXACT SAME interpolated `(P_alpha, R_alpha)` as `SubGridGpu`, guaranteeing
    /// `0.000 mm` relative camera-to-hull jitter at every frame rate and angular velocity!
    pub fn rider_camera_eye(
        &self,
        store: &SubGridStore,
        alpha: f64,
        eye_height: f64,
    ) -> Option<[f64; 3]> {
        let att = self.attachment?;
        let grid = store.get(att.subgrid_id)?;
        Some(rider_eye_at_alpha(
            grid,
            att.prev_local_feet,
            att.local_feet,
            eye_height,
            alpha,
        ))
    }
}

/// Evaluate exact camera-coherent world eye position at partial tick `alpha in [0.0, 1.0]`.
#[inline]
pub fn rider_eye_at_alpha(
    grid: &SubGrid,
    prev_local_feet: [f64; 3],
    local_feet: [f64; 3],
    eye_height: f64,
    alpha: f64,
) -> [f64; 3] {
    let a = alpha.clamp(0.0, 1.0);
    let local_eye = [
        prev_local_feet[0] + (local_feet[0] - prev_local_feet[0]) * a,
        prev_local_feet[1] + (local_feet[1] - prev_local_feet[1]) * a + eye_height,
        prev_local_feet[2] + (local_feet[2] - prev_local_feet[2]) * a,
    ];
    let (p_a, r_a) = grid.pose.interpolated(a);
    local_to_world_at(p_a, r_a, grid.pose.pivot, local_eye)
}

/// Carry an arbitrary non-riding point from `grid.pose.prev_pos/prev_rot` to `pos/rot`.
#[inline]
pub fn carry_world_point(grid: &SubGrid, prev_world: [f64; 3]) -> [f64; 3] {
    let local = world_to_local_at(
        grid.pose.prev_pos,
        grid.pose.prev_rot,
        grid.pose.pivot,
        prev_world,
    );
    grid.pose.local_to_world(local)
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::subgrid::{
        SubGridPose, quat_from_yaw_pitch_roll_deg, quat_inv_rotate, sub3,
    };
    use horizon_world::registry::BlockStateId;
    use horizon_world::subgrid::collide::SolidCubeShapes;

    const HULL: BlockStateId = BlockStateId(1);

    fn build_moving_leviathan() -> SubGridStore {
        let mut store = SubGridStore::new();
        let mut pose = SubGridPose::at(
            [10_000.0, -3000.0, -10_000.0],
            quat_from_yaw_pitch_roll_deg(37.4, 12.0, 0.0),
            [0.5, 4.0, 0.5],
        );
        pose.vel = [0.4, -0.05, 0.3];
        pose.ang_vel = [0.005, 0.035, 0.004]; // turning + pitching + rolling!
        let id = store.create("minecraft:overworld", pose, [32, 16, 16], true, true);
        let sg = store.get_mut(id).unwrap();
        for x in -12..=12 {
            for y in 0..=8 {
                for z in -4..=4 {
                    if x == -12 || x == 12 || y == 0 || y == 8 || z == -4 || z == 4 {
                        sg.set_block([x, y, z], HULL).unwrap();
                    }
                }
            }
        }
        sg.rebuild_dry_and_hull(|s| s == HULL, |s| s == HULL);
        store
    }

    #[test]
    fn rider_camera_has_zero_jitter_relative_to_turning_gliding_hull_at_all_alphas() {
        let mut store = build_moving_leviathan();
        let shapes = SolidCubeShapes {
            is_solid: |s| s == HULL,
        };
        let id = SubGridId(1);
        let start_local = [0.5, 1.0, 0.5];
        let start_world = store.get(id).unwrap().pose.local_to_world(start_local);

        let mut carry = RiderCarryState::new();
        assert_eq!(
            carry.try_attach(&store, "minecraft:overworld", start_world, 0.3, 1.8),
            Some(id)
        );

        let eye_height = 1.62;
        let console_local = [-5.0, 2.0, 0.5]; // bridge helm console block
        let expected_local_offset = sub3(
            [start_local[0], start_local[1] + eye_height, start_local[2]],
            console_local,
        );

        for _tick in 0..20 {
            store.get_mut(id).unwrap().pose.integrate_tick();
            let outcome = carry.tick_rider(
                &store,
                &shapes,
                [0.0; 3],
                -0.08,
                true,
                0.3,
                1.8,
                0.6,
                [0.0; 3],
            );
            assert!(matches!(
                outcome,
                RiderTickOutcome::Carried {
                    on_ground: true,
                    ..
                }
            ));

            let sg = store.get(id).unwrap();
            for &alpha in &[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
                let eye_w = carry.rider_camera_eye(&store, alpha, eye_height).unwrap();
                let console_w = sg.pose.local_to_world_interpolated(alpha, console_local);
                let (_, q_a) = sg.pose.interpolated(alpha);
                let actual_local_offset = quat_inv_rotate(q_a, sub3(eye_w, console_w));
                for axis in 0..3 {
                    let err = (actual_local_offset[axis] - expected_local_offset[axis]).abs();
                    assert!(
                        err < 1e-10,
                        "camera-to-hull jitter detected at alpha={alpha} axis={axis}: err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn rider_detaches_cleanly_with_inherited_tangential_velocity_when_exiting_hull() {
        let mut store = build_moving_leviathan();
        let shapes = SolidCubeShapes {
            is_solid: |s| s == HULL,
        };
        let id = SubGridId(1);
        // Place rider just outside the roof (+Y = 9.5) so they are outside DryMask and airborne.
        let outside_local = [0.5, 9.5, 0.5];
        let mut carry = RiderCarryState {
            attachment: Some(RiderAttachment {
                subgrid_id: id,
                local_feet: outside_local,
                prev_local_feet: outside_local,
                off_ground_ticks: 0,
            }),
        };

        let mut detached_vel = None;
        for _ in 0..DETACH_HYSTERESIS_TICKS {
            store.get_mut(id).unwrap().pose.integrate_tick();
            match carry.tick_rider(
                &store,
                &shapes,
                [0.0; 3],
                0.15, // swimming upward away from roof
                false,
                0.3,
                1.8,
                0.6,
                [0.0, 0.15, 0.0],
            ) {
                RiderTickOutcome::Detached {
                    feet_world,
                    inherited_world_vel,
                    ..
                } => {
                    let expected = add3(
                        [0.0, 0.15, 0.0],
                        store.get(id).unwrap().pose.point_velocity(feet_world),
                    );
                    for i in 0..3 {
                        assert!((inherited_world_vel[i] - expected[i]).abs() < 1e-9);
                    }
                    detached_vel = Some(inherited_world_vel);
                    break;
                }
                RiderTickOutcome::Carried { .. } => {}
                RiderTickOutcome::NotRiding => panic!("unexpected NotRiding"),
            }
        }
        assert!(detached_vel.is_some(), "expected clean detach within hysteresis window");
        assert!(!carry.is_riding());
    }

    #[test]
    fn headless_600_tick_360_deg_glide_carry_dock_and_canyon_deflection() {
        use horizon_world::subgrid::dock::compute_docked_transforms;
        use horizon_world::subgrid::world_contact::{SolidWorldQuery, step_subgrid_world_contact};

        struct CanyonWall {
            wall_x: i32,
        }
        impl SolidWorldQuery for CanyonWall {
            fn is_solid_world(&self, block: [i32; 3]) -> bool {
                block[0] >= self.wall_x
            }
        }

        let mut store = SubGridStore::new();
        let pose = SubGridPose::at(
            [100.0, -500.0, 0.0],
            quat_from_yaw_pitch_roll_deg(0.0, 0.0, 0.0),
            [0.5, 4.0, 0.5],
        );
        let id = store.create("minecraft:overworld", pose, [32, 16, 16], true, true);
        {
            let sg = store.get_mut(id).unwrap();
            for x in -12..=12 {
                for y in 0..=8 {
                    for z in -4..=4 {
                        if x == -12 || x == 12 || y == 0 || y == 8 || z == -4 || z == 4 {
                            sg.set_block([x, y, z], HULL).unwrap();
                        }
                    }
                }
            }
            sg.rebuild_dry_and_hull(|s| s == HULL, |s| s == HULL);
            sg.dock_entity(
                99,
                [-1.5, 1.5, 0.0],
                quat_from_yaw_pitch_roll_deg(0.0, 0.0, 0.0),
                true,
            );
        }

        let shapes = SolidCubeShapes {
            is_solid: |s| s == HULL,
        };
        let start_local = [0.5, 1.0, 0.5];
        let start_world = store.get(id).unwrap().pose.local_to_world(start_local);
        let mut carry = RiderCarryState::new();
        assert_eq!(
            carry.try_attach(&store, "minecraft:overworld", start_world, 0.3, 1.8),
            Some(id)
        );

        let wall = CanyonWall { wall_x: 135 };
        let mut contacted_wall = false;
        let yaw_step = std::f64::consts::TAU / 600.0; // full 360 deg over 600 ticks
        for tick in 0..600 {
            let phase = f64::from(tick) * std::f64::consts::TAU / 300.0;
            {
                let sg = store.get_mut(id).unwrap();
                // Drive toward canyon wall early, then sweep smoothly across full 360 deg & +-12 deg pitch.
                sg.pose.vel = if tick < 120 {
                    [0.35, 0.02 * phase.sin(), 0.25]
                } else {
                    [0.15 * phase.cos(), 0.02 * phase.sin(), 0.25]
                };
                sg.pose.ang_vel = [0.002 * phase.cos(), yaw_step, 0.0];
                let contact = step_subgrid_world_contact(sg, &wall);
                if contact.had_contact {
                    contacted_wall = true;
                }
                for &sample in &sg.hull_samples {
                    let w = sg.pose.local_to_world(sample);
                    assert!(
                        w[0] <= f64::from(wall.wall_x) + 0.05,
                        "hull tunneled past canyon wall at tick {tick}: w={w:?}"
                    );
                }
            }
            let outcome = carry.tick_rider(
                &store,
                &shapes,
                [0.0; 3],
                -0.08,
                true,
                0.3,
                1.8,
                0.6,
                [0.0; 3],
            );
            match outcome {
                RiderTickOutcome::Carried {
                    local_feet,
                    on_ground,
                    ..
                } => {
                    assert!(on_ground, "lost ground at tick {tick}");
                    let drift = ((local_feet[0] - start_local[0]).powi(2)
                        + (local_feet[1] - start_local[1]).powi(2)
                        + (local_feet[2] - start_local[2]).powi(2))
                    .sqrt();
                    assert!(drift < 1e-4, "rider drift {drift} at tick {tick}");
                }
                other => panic!("expected Carried at tick {tick}, got {other:?}"),
            }

            let sg = store.get(id).unwrap();
            let docked = compute_docked_transforms(sg, 0.5);
            assert_eq!(docked.len(), 1);
            let expect_dock = sg.pose.local_to_world_interpolated(0.5, [-1.5, 1.5, 0.0]);
            let dock_err = sub3(docked[0].pos, expect_dock);
            let dock_dist =
                (dock_err[0] * dock_err[0] + dock_err[1] * dock_err[1] + dock_err[2] * dock_err[2])
                    .sqrt();
            assert!(dock_dist < 1e-4, "docked Nautilus drift {dock_dist} at tick {tick}");
        }
        assert!(contacted_wall, "expected submarine to graze canyon wall during 600-tick glide");
    }
}
