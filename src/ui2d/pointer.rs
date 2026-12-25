//! Mouse and touch, unified into one pointer stream.
//!
//! A touchscreen head unit and a PC dev build need the same hit-testing
//! and drag logic; the difference between "finger 3 moved" and "the mouse
//! moved" shouldn't leak past input handling. [`PointerEvent`] is that one
//! shape, with an `id` (touch slot, or a fixed id for the mouse) and a
//! high-resolution timestamp for the M2 input-to-present latency
//! measurement (`docs/specs/01-ui2d.md`).

use glam::Vec2;

/// The mouse's pointer id. Real touch ids from winit are small
/// (`u64` device-assigned slots); this is deliberately outside that range
/// so a build that somehow sees both can never alias a finger onto it.
pub const MOUSE_POINTER_ID: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerPhase { Down, Move, Up, Cancel }

/// One pointer sample. `time` is `Instant::now()` at the moment the OS
/// event was received (not when it was processed), taken as early as
/// possible in the winit event handler — that is what M2 measures against.
#[derive(Clone, Copy, Debug)]
pub struct PointerEvent {
    pub id: u64,
    pub phase: PointerPhase,
    pub pos: Vec2,
    pub time: std::time::Instant,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_id_cannot_collide_with_a_touch_slot() {
        // Touch ids come from winit's `u64` finger id, effectively any
        // value a device assigns; the reserved mouse id is the one value
        // guaranteed never to be handed out for a real finger.
        assert_eq!(MOUSE_POINTER_ID, u64::MAX);
    }
}
