//! Visual effects that run on top of `renderer::batch::Batch`. Each
//! submodule is a self-contained effect (starfield, floaty text, warp
//! bubble, …) with no game-crate coupling.
//!
//! Most are screen-space overlays; `bubble` is world-space and takes a
//! world-to-screen projection from the caller.

pub mod bubble;
pub mod floaty_text;
pub mod particles;
/// Needs `ui` (the cooldown chip uses `Anchor`/`UiRect`/`style`), which is
/// `window`-gated — see `crate::ui`'s doc comment. The rest of `fx` has no
/// such dependency and stays available to a `client`-only, windowless build
/// (e.g. `CharacterGpu` on Android).
#[cfg(feature = "window")]
pub mod rings;
pub mod starfield;
