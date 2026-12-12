//! Reach, wall and aim for a guest's attack (`horizon_client::lan::combat_geometry`): the boxes of
//! the players and the mobs near them, recorded each server tick, and an attack judged from the
//! server's own eyes and blocks before handleAttack.
use super::*;
use horizon_anticheat::combat_geometry::{self as geo, Cell, Hitbox};
use horizon_client::lan::combat_geometry::Attack;

fn hitbox(b: &Aabb) -> Hitbox {
    let (lo, hi) = (b.min_position(), b.max_position());
    Hitbox::new([lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z])
}

fn column(x: f64, z: f64) -> (i32, i32) {
    ((x.floor() as i32) >> 4, (z.floor() as i32) >> 4)
}

/// A shape that fills its block: the client's pick stops at it whatever part it aims at.
fn full_block(shape: &horizon_core::geometry::VoxelShape) -> bool {
    shape.is_block()
        || matches!(shape.boxes(), [b] if {
            let (lo, hi) = (b.min_position(), b.max_position());
            [lo.x, lo.y, lo.z] == [0.0; 3] && [hi.x, hi.y, hi.z] == [1.0; 3]
        })
}

impl Game<'_> {
    /// Where the vehicle `id` a guest rides is, and its yaw: a mob, a boat or a minecart.
    fn ridden(&self, id: u32) -> Option<([f64; 3], f32)> {
        let (p, yaw) = self
            .mobs
            .iter()
            .find(|m| m.id == id)
            .map(|m| (m.position, m.yaw))
            .or_else(|| {
                self.boats
                    .iter()
                    .find(|b| b.id == id)
                    .map(|b| (b.position, b.yaw))
            })
            .or_else(|| {
                self.carts
                    .iter()
                    .find(|c| c.id == id)
                    .map(|c| (c.position, c.yaw))
            })?;
        Some(([p.x, p.y, p.z], yaw))
    }

    /// After handleMoveVehicle: when the server took guest `conn`'s move of its vehicle (the
    /// vehicle is where the move put it), the guest drives it.
    pub(super) fn combat_geometry_drove(&mut self, conn: u32, p: &play::MoveVehicleRequest) {
        let Some(host) = self.lan.as_ref() else {
            return;
        };
        if !host.hub.geometry_runs() {
            return;
        }
        let Some(gi) = host.hub.guests.iter().position(|g| g.conn == conn) else {
            return;
        };
        let Some(vehicle) = host.hub.guests[gi].vehicle else {
            return;
        };
        if let Some(host) = self.lan.as_mut() {
            host.hub
                .guests
                .update(gi, |g| g.anticheat.geometry.rides(Some(vehicle)));
        }
        let [x, y, z] = p.position;
        let to = [
            x.clamp(-3.0E7, 3.0E7),
            y.clamp(-2.0E7, 2.0E7),
            z.clamp(-3.0E7, 3.0E7),
        ];
        if self.ridden(vehicle).is_some_and(|(at, _)| at == to)
            && let Some(host) = self.lan.as_mut()
        {
            let tick = host.hub.ticks;
            host.hub
                .guests
                .update(gi, |g| g.anticheat.geometry.drove = Some((vehicle, tick)));
        }
    }

    /// The end of a server tick, before its ping: the boxes of the players here, of the mobs and
    /// end crystals in the columns around them, for the attacks to come, and where each rider
    /// sits on its vehicle.
    pub(in crate::game) fn lan_record_hitboxes(&mut self) {
        let Some(host) = self.lan.as_ref() else {
            return;
        };
        let hub = &host.hub;
        if !hub.geometry_runs() {
            return;
        }
        let players: Vec<(i32, Hitbox)> = hub
            .guests
            .iter()
            .filter(|g| g.placed && !g.dead && hub.here(g))
            .map(|g| (g.entity_id, hitbox(&g.bounds())))
            .collect();
        if players.is_empty() {
            return;
        }
        let mut near = std::collections::HashSet::new();
        for (_, b) in &players {
            let (cx, cz) = column(b.min[0], b.min[2]);
            for dx in -1..=1 {
                for dz in -1..=1 {
                    near.insert((cx + dx, cz + dz));
                }
            }
        }
        let mobs: Vec<(i32, Hitbox)> = self
            .mobs
            .iter()
            .filter(|m| near.contains(&column(m.position.x, m.position.z)))
            .map(|m| (m.id as i32, hitbox(&m.bounds())))
            .collect();
        // `EntityType.END_CRYSTAL`: 2 by 2, never moving.
        let crystals: Vec<(i32, Hitbox)> = self
            .crystals
            .iter()
            .filter(|c| c.id != 0 && near.contains(&column(c.position.x, c.position.z)))
            .map(|c| {
                let p = c.position;
                let b = Hitbox::new([p.x - 1.0, p.y, p.z - 1.0], [p.x + 1.0, p.y + 2.0, p.z + 1.0]);
                (c.id as i32, b)
            })
            .collect();
        let seats: Vec<Option<geo::Seat>> = hub
            .guests
            .iter()
            .map(|g| {
                g.vehicle
                    .and_then(|v| self.ridden(v))
                    .map(|(vehicle, yaw)| geo::Seat {
                        vehicle,
                        yaw,
                        feet: g.position,
                    })
            })
            .collect();
        if let Some(host) = self.lan.as_mut() {
            for (i, seat) in seats.into_iter().enumerate() {
                host.hub.guests.update(i, |g| {
                    g.anticheat.geometry.rides(g.vehicle);
                    g.anticheat.geometry.seat = seat;
                });
            }
            host.hub
                .geometry_record(players.into_iter().chain(mobs).chain(crystals));
        }
    }

    /// Before handleAttack: reach, wall and aim for guest `conn`'s attack on entity `id`. True when
    /// the anticheat drops the attack.
    pub(super) fn combat_geometry_drops(&mut self, conn: u32, gi: usize, id: i32) -> bool {
        let Some(host) = self.lan.as_ref() else {
            return false;
        };
        if !host.hub.geometry_runs() {
            return false;
        }
        let vehicle = host.hub.guests[gi].vehicle;
        let vehicle_at = vehicle.and_then(|v| self.ridden(v));
        let Some(host) = self.lan.as_mut() else {
            return false;
        };
        let tick = host.hub.ticks;
        let drives = host.hub.guests.update(gi, |g| {
            g.anticheat.geometry.rides(vehicle);
            vehicle.is_some_and(|v| g.anticheat.geometry.drives(v, tick))
        });
        let Some(window) = host.hub.geometry_window(conn, id) else {
            return host.hub.geometry_drops_unheard(conn);
        };
        let g = &host.hub.guests[gi];
        // Nothing the client picked from: the game refuses the attack anyway, or the server hasn't
        // the client's position (a teleport not yet accepted).
        let judged = g.placed
            && !g.dead
            && !g.spectator()
            && g.client_loaded()
            && g.awaiting_teleport.is_none()
            && host.hub.here(g)
            && g.entity_id != id;
        let d = g.dimensions();
        let (half, height) = (f64::from(d.width) / 2.0, f64::from(d.height));
        let heights = geo::eye_heights(g.eye_height(), height);
        let feet = if drives {
            geo::driver_feet(g.position, g.anticheat.geometry.seat, vehicle_at)
        } else {
            vec![g.position]
        };
        // A passenger's client shows its vehicle as the server sent it, a few ticks late, and the
        // target up to its lag behind that.
        let behind = g.anticheat.geometry.lag.behind(g.record.as_deref().and_then(|r| r.seen()));
        let passenger = (vehicle.is_some() && !drives).then_some((g.entity_id, behind));
        let pairs = if judged {
            host.hub
                .geometry_pairs(id, window, passenger, &feet, &heights, half, height)
        } else {
            Vec::new()
        };
        if pairs.is_empty() {
            host.hub.geometry_forget(conn, id);
            return host.hub.geometry_at_setback(gi);
        }
        let since = window.0;
        let (world, collision) = (&self.world, &self.collision);
        let hub = &host.hub;
        let sight = geo::sight(&pairs, &mut |c: [i32; 3]| {
            if !world.loaded(c[0], c[2]) {
                return Cell::Open;
            }
            let state = world.block(c[0], c[1], c[2]);
            match collision.cached_shapes().cached_shape(state) {
                Ok(Some(shape)) if full_block(shape) => {
                    if hub.geometry_changed_since(c, since) {
                        Cell::Changed
                    } else {
                        Cell::Solid
                    }
                }
                _ => Cell::Open,
            }
        });
        let Ok(range) = self.as_guest_at(gi, conn, |g| {
            let stack = g.held().cloned();
            let default = g.interaction_range("minecraft:entity_interaction_range", 3.0, 5.0);
            let range = g.stack_attack_range(stack.as_ref(), true, g.creative, default);
            f64::from(range.max + range.hitbox_margin)
        }) else {
            if let Some(host) = self.lan.as_mut() {
                host.hub.geometry_forget(conn, id);
            }
            return false;
        };
        let attack = Attack {
            target: id,
            range,
            pairs,
            sight,
        };
        let Some(host) = self.lan.as_mut() else {
            return false;
        };
        let (dropped, events) = host.hub.anticheat_geometry(conn, attack);
        for event in events {
            self.lan_log_event(event);
        }
        dropped
    }
}

#[cfg(test)]
#[path = "tests/combat_geometry_tests.rs"]
mod combat_geometry_tests;
