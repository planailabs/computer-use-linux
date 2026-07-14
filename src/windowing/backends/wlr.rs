//! Generic wlroots window backend via `zwlr_foreign_toplevel_manager_v1`.
//!
//! Covers Wayland compositors that expose the [wlr-foreign-toplevel-management]
//! protocol and have no dedicated backend of their own — Budgie's Wayland
//! session (labwc), Sway, river, Wayfire, and most other wlroots compositors.
//! Hyprland also implements the protocol but keeps its richer `hyprctl`
//! backend, which is probed first; this backend is the generic fallback.
//!
//! The protocol lists toplevels with title, app_id, and state (activated /
//! minimized / …) and supports activation through a `wl_seat`, but carries no
//! pid, no geometry, and — unlike `ext_foreign_toplevel_list_v1` — no stable
//! identifier. Window ids are therefore fingerprints of `app_id` + `title`
//! (+ an occurrence counter for duplicates, in announcement order), recomputed
//! from a fresh snapshot on every call: they stay stable across calls as long
//! as the window's title does not change in between. Programmatic move/resize
//! is not part of the protocol, so those operations stay unsupported here.
//!
//! [wlr-foreign-toplevel-management]: https://wayland.app/protocols/wlr-foreign-toplevel-management-unstable-v1

use crate::terminal::enrich_terminal_windows;
use crate::windowing::registry::BackendProbe;
use crate::windowing::types::WindowInfo;
use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use wayland_client::{
    event_created_child,
    globals::{registry_queue_init, GlobalListContents},
    protocol::{wl_registry, wl_seat},
    Connection, Dispatch, Proxy, QueueHandle,
};
use wayland_protocols_wlr::foreign_toplevel::v1::client::{
    zwlr_foreign_toplevel_handle_v1::{self, ZwlrForeignToplevelHandleV1},
    zwlr_foreign_toplevel_manager_v1::{self, ZwlrForeignToplevelManagerV1},
};

pub const WLR_FOREIGN_TOPLEVEL_BACKEND: &str = "wlr-foreign-toplevel";

pub fn probe() -> BackendProbe {
    match Snapshot::collect() {
        Ok(snapshot) => {
            let windows = snapshot.windows();
            let can_activate = !snapshot.app_data.seats.is_empty();
            BackendProbe {
                id: WLR_FOREIGN_TOPLEVEL_BACKEND,
                ok: true,
                can_list_windows: true,
                can_focus_apps: can_activate,
                can_focus_windows: can_activate,
                detail: if can_activate {
                    format!(
                        "wlr-foreign-toplevel-management listed {} window(s) and a wl_seat is available for activation.",
                        windows.len()
                    )
                } else {
                    format!(
                        "wlr-foreign-toplevel-management listed {} window(s), but no wl_seat is available so activation is unsupported.",
                        windows.len()
                    )
                },
            }
        }
        Err(error) => BackendProbe {
            id: WLR_FOREIGN_TOPLEVEL_BACKEND,
            ok: false,
            can_list_windows: false,
            can_focus_apps: false,
            can_focus_windows: false,
            detail: format!("{error:#}"),
        },
    }
}

pub fn list_windows() -> Result<Vec<WindowInfo>> {
    let snapshot = Snapshot::collect()?;
    let mut windows = snapshot.windows();
    windows.sort_by_key(|window| window.window_id);
    enrich_terminal_windows(&mut windows);
    Ok(windows)
}

pub fn activate_window(window_id: u64) -> Result<()> {
    let mut snapshot = Snapshot::collect()?;
    snapshot.activate(window_id)
}

/// One toplevel as reported by the compositor, accumulated from handle events.
#[derive(Debug, Default)]
struct ToplevelRecord {
    handle: Option<ZwlrForeignToplevelHandleV1>,
    title: Option<String>,
    app_id: Option<String>,
    focused: bool,
    hidden: bool,
    closed: bool,
}

#[derive(Default)]
struct AppData {
    seats: Vec<wl_seat::WlSeat>,
    records: Vec<ToplevelRecord>,
    by_handle_id: HashMap<u32, usize>,
}

struct Snapshot {
    event_queue: wayland_client::EventQueue<AppData>,
    app_data: AppData,
}

impl Snapshot {
    fn collect() -> Result<Self> {
        let conn = Connection::connect_to_env().context("failed to connect to Wayland display")?;
        let (globals, event_queue) =
            registry_queue_init(&conn).context("failed to initialize Wayland registry queue")?;
        let mut snapshot = Self {
            event_queue,
            app_data: AppData::default(),
        };
        let qh = snapshot.event_queue.handle();
        globals
            .bind::<ZwlrForeignToplevelManagerV1, _, _>(&qh, 1..=3, ())
            .context("compositor does not expose zwlr_foreign_toplevel_manager_v1")?;
        globals.contents().with_list(|entries| {
            for global in entries {
                if global.interface == "wl_seat" {
                    snapshot
                        .app_data
                        .seats
                        .push(globals.registry().bind::<wl_seat::WlSeat, _, _>(
                            global.name,
                            global.version.min(5),
                            &qh,
                            (),
                        ));
                }
            }
        });
        snapshot.prime()?;
        Ok(snapshot)
    }

    fn prime(&mut self) -> Result<()> {
        // The manager announces existing toplevels on bind and each handle then
        // streams its metadata; a couple of roundtrips drain both waves.
        for _ in 0..3 {
            self.event_queue
                .roundtrip(&mut self.app_data)
                .context("Wayland roundtrip failed")?;
        }
        Ok(())
    }

    fn windows(&self) -> Vec<WindowInfo> {
        let mut occurrences: HashMap<(String, String), u64> = HashMap::new();
        self.app_data
            .records
            .iter()
            .filter(|record| !record.closed)
            .map(|record| {
                let app_id = record.app_id.clone().unwrap_or_default();
                let title = record.title.clone().unwrap_or_default();
                let occurrence = occurrences
                    .entry((app_id.clone(), title.clone()))
                    .and_modify(|count| *count += 1)
                    .or_insert(0);
                WindowInfo {
                    window_id: stable_window_id(&app_id, &title, *occurrence),
                    title: record
                        .title
                        .clone()
                        .filter(|value| !value.trim().is_empty()),
                    app_id: record
                        .app_id
                        .clone()
                        .filter(|value| !value.trim().is_empty()),
                    wm_class: None,
                    pid: None,
                    bounds: None,
                    workspace: None,
                    focused: record.focused,
                    hidden: record.hidden,
                    client_type: Some("wayland".to_string()),
                    backend: WLR_FOREIGN_TOPLEVEL_BACKEND.to_string(),
                    terminal: None,
                }
            })
            .collect()
    }

    fn activate(&mut self, window_id: u64) -> Result<()> {
        let seat = self
            .app_data
            .seats
            .first()
            .cloned()
            .ok_or_else(|| anyhow!("no wl_seat available for activation"))?;
        // Recompute fingerprints exactly like windows() so the caller's id from
        // an earlier list_windows resolves to the same toplevel.
        let index = self
            .windows()
            .iter()
            .position(|window| window.window_id == window_id)
            .ok_or_else(|| {
                anyhow!(
                    "no wlr toplevel matched window_id {window_id}; the window may have closed or changed title — call list_windows again"
                )
            })?;
        let handle = self
            .app_data
            .records
            .iter()
            .filter(|record| !record.closed)
            .nth(index)
            .and_then(|record| record.handle.clone())
            .ok_or_else(|| anyhow!("matched wlr toplevel has no live handle"))?;
        handle.activate(&seat);
        self.event_queue
            .roundtrip(&mut self.app_data)
            .context("Wayland roundtrip after activation failed")?;
        Ok(())
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for AppData {
    fn event(
        _app_data: &mut Self,
        _registry: &wl_registry::WlRegistry,
        _event: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrForeignToplevelManagerV1, ()> for AppData {
    fn event(
        app_data: &mut Self,
        _manager: &ZwlrForeignToplevelManagerV1,
        event: zwlr_foreign_toplevel_manager_v1::Event,
        _: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_foreign_toplevel_manager_v1::Event::Toplevel { toplevel } => {
                app_data
                    .by_handle_id
                    .insert(toplevel.id().protocol_id(), app_data.records.len());
                app_data.records.push(ToplevelRecord {
                    handle: Some(toplevel),
                    ..Default::default()
                });
            }
            zwlr_foreign_toplevel_manager_v1::Event::Finished => {}
            _ => {}
        }
    }

    event_created_child!(
        AppData,
        ZwlrForeignToplevelManagerV1,
        [
            zwlr_foreign_toplevel_manager_v1::EVT_TOPLEVEL_OPCODE => (ZwlrForeignToplevelHandleV1, ()),
        ]
    );
}

impl Dispatch<ZwlrForeignToplevelHandleV1, ()> for AppData {
    fn event(
        app_data: &mut Self,
        handle: &ZwlrForeignToplevelHandleV1,
        event: zwlr_foreign_toplevel_handle_v1::Event,
        _: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(index) = app_data
            .by_handle_id
            .get(&handle.id().protocol_id())
            .copied()
        else {
            return;
        };
        let record = &mut app_data.records[index];
        match event {
            zwlr_foreign_toplevel_handle_v1::Event::Title { title } => {
                record.title = Some(title);
            }
            zwlr_foreign_toplevel_handle_v1::Event::AppId { app_id } => {
                record.app_id = Some(app_id);
            }
            zwlr_foreign_toplevel_handle_v1::Event::State { state } => {
                let flags = parse_state_flags(&state);
                record.focused = flags.activated;
                record.hidden = flags.minimized;
            }
            zwlr_foreign_toplevel_handle_v1::Event::Closed => {
                record.closed = true;
                record.handle = None;
            }
            zwlr_foreign_toplevel_handle_v1::Event::OutputEnter { .. }
            | zwlr_foreign_toplevel_handle_v1::Event::OutputLeave { .. }
            | zwlr_foreign_toplevel_handle_v1::Event::Parent { .. }
            | zwlr_foreign_toplevel_handle_v1::Event::Done => {}
            _ => {}
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for AppData {
    fn event(
        _app_data: &mut Self,
        _seat: &wl_seat::WlSeat,
        _event: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct StateFlags {
    activated: bool,
    minimized: bool,
}

/// Decode the `state` event's native-endian u32 array into the flags we track.
fn parse_state_flags(state: &[u8]) -> StateFlags {
    let mut flags = StateFlags::default();
    for chunk in state.chunks_exact(4) {
        let Ok(value) = zwlr_foreign_toplevel_handle_v1::State::try_from(u32::from_ne_bytes(
            chunk.try_into().expect("chunks_exact yields 4-byte chunks"),
        )) else {
            continue;
        };
        match value {
            zwlr_foreign_toplevel_handle_v1::State::Activated => flags.activated = true,
            zwlr_foreign_toplevel_handle_v1::State::Minimized => flags.minimized = true,
            _ => {}
        }
    }
    flags
}

/// Fingerprint a toplevel into a window id that is reproducible across
/// separate Wayland connections. `occurrence` disambiguates windows that share
/// both `app_id` and `title`, counted in the compositor's announcement order.
fn stable_window_id(app_id: &str, title: &str, occurrence: u64) -> u64 {
    let mut bytes = Vec::with_capacity(app_id.len() + title.len() + 9);
    bytes.extend_from_slice(app_id.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(title.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&occurrence.to_le_bytes());
    fnv1a_64(&bytes)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_window_id_is_reproducible() {
        assert_eq!(
            stable_window_id("firefox", "Home — Mozilla Firefox", 0),
            stable_window_id("firefox", "Home — Mozilla Firefox", 0)
        );
    }

    #[test]
    fn stable_window_id_disambiguates_duplicates_and_fields() {
        let first = stable_window_id("kitty", "~", 0);
        let second = stable_window_id("kitty", "~", 1);
        assert_ne!(first, second);

        // The separator keeps (app_id, title) boundaries unambiguous.
        assert_ne!(
            stable_window_id("ab", "c", 0),
            stable_window_id("a", "bc", 0)
        );
    }

    #[test]
    fn parses_state_flags_from_native_endian_u32s() {
        let activated = (zwlr_foreign_toplevel_handle_v1::State::Activated as u32).to_ne_bytes();
        let minimized = (zwlr_foreign_toplevel_handle_v1::State::Minimized as u32).to_ne_bytes();
        let maximized = (zwlr_foreign_toplevel_handle_v1::State::Maximized as u32).to_ne_bytes();

        let mut state = Vec::new();
        state.extend_from_slice(&maximized);
        state.extend_from_slice(&activated);
        assert_eq!(
            parse_state_flags(&state),
            StateFlags {
                activated: true,
                minimized: false
            }
        );

        assert_eq!(
            parse_state_flags(&minimized),
            StateFlags {
                activated: false,
                minimized: true
            }
        );

        // Unknown values and trailing partial chunks are ignored.
        let mut noisy = 999u32.to_ne_bytes().to_vec();
        noisy.push(0xff);
        assert_eq!(parse_state_flags(&noisy), StateFlags::default());
    }
}
