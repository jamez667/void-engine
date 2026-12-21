//! Stand-ins for `winit::keyboard::KeyCode` / `winit::event::MouseButton`
//! when the `window` feature (and so `winit`) is off.
//!
//! [`crate::input`] is compiled in every build, including a headless server
//! and the Android `character`-only build, neither of which link winit. Both
//! of those only ever consume key/mouse events as the plain bitset data
//! `InputState` turns them into — nothing here needs to agree with a real OS
//! scan code — so this only defines the variants this crate's own code
//! ([`crate::input::keybinds`] and its tests) actually names. A windowed
//! build never sees this type; it uses winit's real one instead (see the
//! `window` feature).
#![allow(dead_code)]

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum KeyCode {
    KeyA, KeyB, KeyC, KeyD, KeyE, KeyF, KeyG, KeyH, KeyI, KeyJ, KeyK, KeyL, KeyM,
    KeyN, KeyO, KeyP, KeyQ, KeyR, KeyS, KeyT, KeyU, KeyV, KeyW, KeyX, KeyY, KeyZ,
    Space,
    ShiftLeft, ShiftRight,
    ControlLeft, ControlRight,
    AltLeft, AltRight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Other(u16),
}
