//! Inventory clicks a vanilla client can't send (docs/anticheat.md): the `inventory` check.
//!
//! Vanilla's client clicks a slot (ServerboundContainerClickPacket) only from an open screen, and
//! opening any screen releases every key (`Gui.setScreen` calls `KeyMapping.releaseAll`); while it
//! is open, keys no longer reach the game (`KeyboardHandler.keyPress` sets a key only with no screen).
//! The next client tick's ServerboundPlayerInputPacket says so. So a client still walking, strafing,
//! jumping or sprinting by its input two client ticks after a click, and clicking again, had no
//! screen open (an inventory move or a chest stealer's walk).
//!
//! Click rates only log: holding shift and dragging the mouse over a chest's slots quick-moves each
//! slot it passes (`AbstractContainerScreen.mouseDragged`), many in one tick. Every rule counts client
//! ticks (ServerboundClientTickEndPacket), so latency and bursts change nothing.

/// The input flags that move the player: forward, backward, left, right, jump and sprint
/// (ServerboundPlayerInputPacket's `Input`).
pub const MOVING: u8 = 0x1f | 0x40;

/// What breaks vanilla's way of clicking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Foul {
    /// A click with movement keys held through the ticks since an earlier click also made with
    /// them held: how many client ticks apart.
    WhileMoving(u64),
    /// More clicks in one client tick than `burst`: how many.
    Burst(u32),
}

/// One player's clicks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Clicks {
    /// Client tick ends heard.
    ticks: u64,
    /// The client tick of the first click heard while movement keys were held, since they last
    /// were all let go.
    moving_click: Option<u64>,
    /// Clicks in the tick being heard.
    this_tick: u32,
    /// The client tick of the last burst counted, so one tick flags once.
    burst_tick: Option<u64>,
}

impl Clicks {
    /// ServerboundContainerClickPacket, with the client's last input flags `input`. `burst`: the
    /// clicks a tick may have before they count (0: never).
    pub fn click(&mut self, input: u8, burst: u32) -> Option<Foul> {
        self.this_tick = self.this_tick.saturating_add(1);
        if input & MOVING != 0 {
            let first = *self.moving_click.get_or_insert(self.ticks);
            let apart = self.ticks - first;
            if apart >= 2 {
                return Some(Foul::WhileMoving(apart));
            }
        }
        if burst > 0 && self.this_tick > burst && self.burst_tick != Some(self.ticks) {
            self.burst_tick = Some(self.ticks);
            return Some(Foul::Burst(self.this_tick));
        }
        None
    }

    /// ServerboundContainerClosePacket, with the client's last input flags: a close made moving as
    /// long after a click made moving is the same, and the next screen's count starts again.
    pub fn close(&mut self, input: u8) -> Option<Foul> {
        let first = self.moving_click.take()?;
        let apart = self.ticks - first;
        (input & MOVING != 0 && apart >= 2).then_some(Foul::WhileMoving(apart))
    }

    /// ServerboundClientTickEndPacket, with the client's input flags then: movement keys all let go
    /// start the count again.
    pub fn tick_end(&mut self, input: u8) {
        self.ticks += 1;
        self.this_tick = 0;
        if input & MOVING == 0 {
            self.moving_click = None;
        }
    }
}

/// A totem clicked into the offhand right after one was used up (an auto-totem). Vanilla's player
/// first opens its inventory and finds the totem, and the client ticks counted from the use
/// include the ones its answer was on the way, so a quick human's count is far above a few.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Totem {
    /// The client tick, in the order the game handles them, a totem was last used up in.
    popped: Option<u64>,
    /// The offhand held a totem at the last client tick's end.
    held: bool,
    /// The game handled a click in this client tick.
    clicked: bool,
}

impl Totem {
    /// A totem saved the player in client tick `tick`.
    pub fn popped(&mut self, tick: u64) {
        self.popped = Some(tick);
        self.held = false;
    }

    /// The game handled a ServerboundContainerClickPacket.
    pub fn clicked(&mut self) {
        self.clicked = true;
    }

    /// The end of client tick `tick`, the offhand now holding a totem or not: how many client ticks
    /// after the last use a click put one there, when it's at most `window` (0: never).
    pub fn tick_end(&mut self, tick: u64, holds: bool, window: u64) -> Option<u64> {
        let fresh = holds && !self.held && self.clicked;
        self.clicked = false;
        self.held = holds;
        let since = tick.checked_sub(self.popped?)?;
        if !fresh || window == 0 || since > window {
            return None;
        }
        self.popped = None;
        Some(since)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chest stealer walks on through its clicks and closes the chest still walking; a player
    /// closing it while still running let go of the keys when the screen opened, and pressed them
    /// again only once it closed.
    #[test]
    fn a_close_made_walking_since_a_click_made_walking_counts() {
        let mut stealer = Clicks::default();
        stealer.click(FORWARD, 30);
        stealer.tick_end(FORWARD);
        stealer.tick_end(FORWARD);
        assert_eq!(stealer.close(FORWARD), Some(Foul::WhileMoving(2)));

        let mut runner = Clicks::default();
        runner.tick_end(FORWARD);
        runner.tick_end(0);
        runner.click(0, 30);
        runner.tick_end(0);
        runner.tick_end(0);
        assert_eq!(runner.close(FORWARD), None);
        // A screen the server opened under a walking player: its click comes a frame before the
        // tick that lets go of the keys, and it closes the screen running on.
        let mut walker = Clicks::default();
        walker.click(FORWARD, 30);
        walker.tick_end(0);
        walker.tick_end(0);
        assert_eq!(walker.close(FORWARD), None);
    }

    /// A totem clicked into the offhand the tick after the use counts; one clicked there by a
    /// human, many ticks later, and one put there without a click (a swap key) don't.
    #[test]
    fn a_totem_clicked_in_right_after_a_use_counts() {
        let mut auto = Totem::default();
        auto.tick_end(9, true, 4);
        auto.popped(10);
        auto.tick_end(10, false, 4);
        auto.clicked();
        assert_eq!(auto.tick_end(11, true, 4), Some(1));

        let mut human = Totem::default();
        human.popped(10);
        for t in 10..18 {
            human.tick_end(t, false, 4);
        }
        human.clicked();
        assert_eq!(human.tick_end(18, true, 4), None);

        let mut swapped = Totem::default();
        swapped.popped(10);
        assert_eq!(swapped.tick_end(11, true, 4), None);
    }

    const FORWARD: u8 = 1;
    const SNEAK: u8 = 0x20;

    /// A player walking opens its inventory (E) and clicks in the same tick, before the input that
    /// lets go of the keys is sent; the next tick's input has them let go. Then it shift-clicks on.
    #[test]
    fn a_screen_opened_while_walking_is_clean() {
        let mut c = Clicks::default();
        for _ in 0..10 {
            c.tick_end(FORWARD);
        }
        assert_eq!(c.click(FORWARD, 0), None);
        c.tick_end(FORWARD);
        assert_eq!(c.click(FORWARD, 0), None);
        // The keys let go reach the server with the next tick.
        c.tick_end(0);
        for _ in 0..40 {
            assert_eq!(c.click(SNEAK, 0), None);
            c.tick_end(SNEAK);
        }
    }

    #[test]
    fn clicks_while_walking_on_are_counted() {
        let mut c = Clicks::default();
        assert_eq!(c.click(FORWARD, 0), None);
        c.tick_end(FORWARD);
        c.tick_end(FORWARD);
        assert_eq!(c.click(FORWARD, 0), Some(Foul::WhileMoving(2)));
        c.tick_end(FORWARD | 0x40);
        assert_eq!(c.click(0x40, 0), Some(Foul::WhileMoving(3)));
    }

    #[test]
    fn a_tick_past_the_burst_counts_once() {
        let mut c = Clicks::default();
        for _ in 0..8 {
            assert_eq!(c.click(0, 8), None);
        }
        assert_eq!(c.click(0, 8), Some(Foul::Burst(9)));
        assert_eq!(c.click(0, 8), None);
        c.tick_end(0);
        assert_eq!(c.click(0, 8), None);
    }
}
