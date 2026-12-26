//! Native Pure-Rust Wayland Client Window for `com.opluscam.linux` (`deniald` / wlroots).
//!
//! Zero GTK / Cairo / X11 dependencies: speaks directly to `wl_compositor`, `xdg_wm_base`,
//! `wp_fractional_scale_manager_v1`, `wp_viewporter`, `wl_seat` (`wl_touch` + `wl_pointer`
//! + `wl_keyboard`), and `wl_surface.frame` (120 Hz LTPO OLED vblank pacing), exposing raw
//! `wl_display` / `wl_surface` pointers directly to `ash::khr::wayland_surface`.

use std::collections::HashMap;
use std::ffi::c_void;
use wayland_client::protocol::{
    wl_callback, wl_compositor, wl_keyboard, wl_output, wl_pointer, wl_registry, wl_seat,
    wl_surface, wl_touch,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
use wayland_protocols::wp::fractional_scale::v1::client::{
    wp_fractional_scale_manager_v1, wp_fractional_scale_v1,
};
use wayland_protocols::wp::viewporter::client::{wp_viewport, wp_viewporter};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

/// Unified input event delivered in **physical surface pixels** (`0..phys_w`, `0..phys_h`).
#[derive(Clone, Copy, Debug)]
pub enum InputEvent {
    TouchDown {
        id: i32,
        x: f32,
        y: f32,
    },
    TouchMove {
        id: i32,
        x: f32,
        y: f32,
    },
    TouchUp {
        id: i32,
    },
    TouchCancel,
    /// Hardware volume up/down shutter or keyboard shortcut.
    ShutterKey,
    /// Escape / Android-style Back key.
    BackKey,
    CloseRequested,
}

pub struct WaylandWindow {
    conn: Connection,
    event_queue: EventQueue<WlState>,
    state: WlState,
}

struct WlState {
    compositor: Option<wl_compositor::WlCompositor>,
    wm_base: Option<xdg_wm_base::XdgWmBase>,
    viewporter: Option<wp_viewporter::WpViewporter>,
    frac_scale_mgr: Option<wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1>,
    seat: Option<wl_seat::WlSeat>,
    surface: Option<wl_surface::WlSurface>,
    viewport: Option<wp_viewport::WpViewport>,
    _frac_scale: Option<wp_fractional_scale_v1::WpFractionalScaleV1>,
    xdg_surface: Option<xdg_surface::XdgSurface>,
    xdg_toplevel: Option<xdg_toplevel::XdgToplevel>,
    _touch: Option<wl_touch::WlTouch>,
    _pointer: Option<wl_pointer::WlPointer>,
    _keyboard: Option<wl_keyboard::WlKeyboard>,
    _outputs: Vec<wl_output::WlOutput>,

    logical_w: u32,
    logical_h: u32,
    /// Scale factor in 1/120th units (e.g. `360` = 3.0x, `120` = 1.0x).
    scale_120: u32,
    output_int_scale: u32,
    configured: bool,
    size_dirty: bool,
    closed: bool,
    frame_ready: bool,

    // Pointer emulation -> single touch id = -100 so desktop/mouse testing works seamlessly.
    pointer_xy: (f32, f32),
    pointer_down: bool,
    touch_coords: HashMap<i32, (f32, f32)>,
    pending_events: Vec<InputEvent>,
}

impl WlState {
    fn new() -> Self {
        Self {
            compositor: None,
            wm_base: None,
            viewporter: None,
            frac_scale_mgr: None,
            seat: None,
            surface: None,
            viewport: None,
            _frac_scale: None,
            xdg_surface: None,
            xdg_toplevel: None,
            _touch: None,
            _pointer: None,
            _keyboard: None,
            _outputs: Vec::new(),
            logical_w: 480,
            logical_h: 1072,
            scale_120: 360, // 3.0x default -> 1440x3216 on RMX3301 until compositor reports exact scale
            output_int_scale: 1,
            configured: false,
            size_dirty: true,
            closed: false,
            frame_ready: true,
            pointer_xy: (0.0, 0.0),
            pointer_down: false,
            touch_coords: HashMap::new(),
            pending_events: Vec::with_capacity(64),
        }
    }

    fn scale_f32(&self) -> f32 {
        (self.scale_120 as f32 / 120.0).max(1.0)
    }

    fn physical_size(&self) -> (u32, u32) {
        let s = self.scale_f32();
        let pw = ((self.logical_w as f32 * s).round() as u32).max(64);
        let ph = ((self.logical_h as f32 * s).round() as u32).max(64);
        (pw, ph)
    }

    fn to_phys(&self, lx: f64, ly: f64) -> (f32, f32) {
        let s = self.scale_f32();
        (lx as f32 * s, ly as f32 * s)
    }

    fn apply_viewport(&self) {
        if let Some(vp) = &self.viewport {
            vp.set_destination(self.logical_w as i32, self.logical_h as i32);
        } else if let Some(surf) = &self.surface {
            let int_scale = (self.scale_120 / 120).max(1) as i32;
            surf.set_buffer_scale(int_scale);
        }
    }
}

impl WaylandWindow {
    pub fn connect(app_id: &str, title: &str) -> Result<Self, String> {
        let conn = Connection::connect_to_env()
            .map_err(|e| format!("Wayland connect_to_env failed: {e}"))?;
        let display = conn.display();
        let mut event_queue = conn.new_event_queue::<WlState>();
        let qh = event_queue.handle();

        let mut state = WlState::new();
        let _registry = display.get_registry(&qh, ());
        event_queue
            .roundtrip(&mut state)
            .map_err(|e| format!("Wayland initial roundtrip failed: {e}"))?;
        // Second roundtrip to receive wl_output scale & wl_seat capabilities.
        event_queue
            .roundtrip(&mut state)
            .map_err(|e| format!("Wayland seat/output roundtrip failed: {e}"))?;

        if state.frac_scale_mgr.is_none() {
            state.scale_120 = state.output_int_scale.max(1) * 120;
        }

        let compositor = state
            .compositor
            .clone()
            .ok_or_else(|| "Wayland compositor missing wl_compositor".to_string())?;
        let wm_base = state
            .wm_base
            .clone()
            .ok_or_else(|| "Wayland compositor missing xdg_wm_base".to_string())?;

        let surface = compositor.create_surface(&qh, ());
        if let Some(vp_mgr) = &state.viewporter {
            state.viewport = Some(vp_mgr.get_viewport(&surface, &qh, ()));
        }
        if let Some(fs_mgr) = &state.frac_scale_mgr {
            state._frac_scale = Some(fs_mgr.get_fractional_scale(&surface, &qh, ()));
        }

        let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
        let xdg_toplevel = xdg_surface.get_toplevel(&qh, ());
        xdg_toplevel.set_app_id(app_id.to_string());
        xdg_toplevel.set_title(title.to_string());
        // Fullscreen on mobile phone OLED gives edge-to-edge commercial viewfinder experience.
        xdg_toplevel.set_fullscreen(None);

        surface.commit();
        state.surface = Some(surface);
        state.xdg_surface = Some(xdg_surface);
        state.xdg_toplevel = Some(xdg_toplevel);

        // Wait for initial xdg_surface.configure (up to 40 roundtrips / ~400ms).
        for _ in 0..40 {
            event_queue
                .roundtrip(&mut state)
                .map_err(|e| format!("Wayland configure roundtrip failed: {e}"))?;
            if state.configured {
                break;
            }
        }
        state.apply_viewport();

        Ok(Self {
            conn,
            event_queue,
            state,
        })
    }

    pub fn raw_display_ptr(&self) -> *mut c_void {
        self.conn.backend().display_ptr().cast::<c_void>()
    }

    pub fn raw_surface_ptr(&self) -> *mut c_void {
        self.state
            .surface
            .as_ref()
            .map_or(std::ptr::null_mut(), |s| s.id().as_ptr().cast::<c_void>())
    }

    pub fn physical_size(&self) -> (u32, u32) {
        self.state.physical_size()
    }

    pub fn scale_factor(&self) -> f32 {
        self.state.scale_f32()
    }

    pub fn take_size_dirty(&mut self) -> bool {
        let d = self.state.size_dirty;
        self.state.size_dirty = false;
        d
    }

    pub fn is_closed(&self) -> bool {
        self.state.closed
    }

    pub fn is_frame_ready(&self) -> bool {
        self.state.frame_ready
    }

    /// Requests a `wl_surface.frame` callback paced 1:1 with the 120Hz OLED vblank.
    pub fn request_next_frame(&mut self) {
        if let Some(surf) = &self.state.surface {
            let qh = self.event_queue.handle();
            let _ = surf.frame(&qh, ());
            self.state.frame_ready = false;
            let _ = self.conn.flush();
        }
    }

    /// Non-blocking dispatch of all pending Wayland events + returns queued input events.
    pub fn poll_events(&mut self, wait_ms: i32) -> Result<Vec<InputEvent>, String> {
        let _ = self.conn.flush();
        self.event_queue
            .dispatch_pending(&mut self.state)
            .map_err(|e| format!("Wayland dispatch_pending: {e}"))?;

        if let Some(guard) = self.conn.prepare_read() {
            let fd = guard.connection_fd();
            use std::os::fd::AsRawFd;
            let mut pfd = libc::pollfd {
                fd: fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, wait_ms.max(0)) };
            if ready > 0 {
                let _ = guard.read();
            } else {
                drop(guard);
            }
            self.event_queue
                .dispatch_pending(&mut self.state)
                .map_err(|e| format!("Wayland dispatch after read: {e}"))?;
        }

        if self.state.size_dirty {
            self.state.apply_viewport();
        }
        Ok(std::mem::take(&mut self.state.pending_events))
    }
}

// ============================================================================
// Wayland Protocol Dispatch Implementations
// ============================================================================

impl Dispatch<wl_registry::WlRegistry, ()> for WlState {
    fn event(
        state: &mut Self,
        reg: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(reg.bind(name, version.min(5), qh, ()));
                }
                "xdg_wm_base" => {
                    state.wm_base = Some(reg.bind(name, version.min(5), qh, ()));
                }
                "wp_viewporter" => {
                    state.viewporter = Some(reg.bind(name, version.min(1), qh, ()));
                }
                "wp_fractional_scale_manager_v1" => {
                    state.frac_scale_mgr = Some(reg.bind(name, version.min(1), qh, ()));
                }
                "wl_seat" if state.seat.is_none() => {
                    state.seat = Some(reg.bind(name, version.min(7), qh, ()));
                }
                "wl_output" => {
                    state._outputs.push(reg.bind(name, version.min(4), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &wl_compositor::WlCompositor,
        _: wl_compositor::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &wl_surface::WlSurface,
        _: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Scale { factor } = event {
            if factor > 0 {
                state.output_int_scale = state.output_int_scale.max(factor as u32);
                if state.frac_scale_mgr.is_none() {
                    let next = (factor as u32) * 120;
                    if next != state.scale_120 {
                        state.scale_120 = next;
                        state.size_dirty = true;
                    }
                }
            }
        }
    }
}

impl Dispatch<wp_viewporter::WpViewporter, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &wp_viewporter::WpViewporter,
        _: wp_viewporter::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wp_viewport::WpViewport, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &wp_viewport::WpViewport,
        _: wp_viewport::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
        _: wp_fractional_scale_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wp_fractional_scale_v1::WpFractionalScaleV1, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wp_fractional_scale_v1::WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            if scale >= 60 && scale != state.scale_120 {
                state.scale_120 = scale;
                state.size_dirty = true;
            }
        }
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for WlState {
    fn event(
        _: &mut Self,
        wm: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for WlState {
    fn event(
        state: &mut Self,
        xs: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xs.ack_configure(serial);
            state.configured = true;
            state.apply_viewport();
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure { width, height, .. } => {
                if width > 0 && height > 0 {
                    let nw = width as u32;
                    let nh = height as u32;
                    if nw != state.logical_w || nh != state.logical_h {
                        state.logical_w = nw;
                        state.logical_h = nh;
                        state.size_dirty = true;
                    }
                }
            }
            xdg_toplevel::Event::Close => {
                state.closed = true;
                state.pending_events.push(InputEvent::CloseRequested);
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            state.frame_ready = true;
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for WlState {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Touch) && state._touch.is_none() {
                state._touch = Some(seat.get_touch(qh, ()));
            }
            if caps.contains(wl_seat::Capability::Pointer) && state._pointer.is_none() {
                state._pointer = Some(seat.get_pointer(qh, ()));
            }
            if caps.contains(wl_seat::Capability::Keyboard) && state._keyboard.is_none() {
                state._keyboard = Some(seat.get_keyboard(qh, ()));
            }
        }
    }
}

impl Dispatch<wl_touch::WlTouch, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_touch::WlTouch,
        event: wl_touch::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_touch::Event::Down { id, x, y, .. } => {
                let (px, py) = state.to_phys(x, y);
                state.touch_coords.insert(id, (px, py));
                state
                    .pending_events
                    .push(InputEvent::TouchDown { id, x: px, y: py });
            }
            wl_touch::Event::Motion { id, x, y, .. } => {
                let (px, py) = state.to_phys(x, y);
                state.touch_coords.insert(id, (px, py));
                state
                    .pending_events
                    .push(InputEvent::TouchMove { id, x: px, y: py });
            }
            wl_touch::Event::Up { id, .. } => {
                state.touch_coords.remove(&id);
                state.pending_events.push(InputEvent::TouchUp { id });
            }
            wl_touch::Event::Cancel => {
                state.touch_coords.clear();
                state.pending_events.push(InputEvent::TouchCancel);
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                let (px, py) = state.to_phys(surface_x, surface_y);
                state.pointer_xy = (px, py);
                if state.pointer_down {
                    state.pending_events.push(InputEvent::TouchMove {
                        id: -100,
                        x: px,
                        y: py,
                    });
                }
            }
            wl_pointer::Event::Button {
                button,
                state: WEnum::Value(bstate),
                ..
            } if button == 272 => {
                // BTN_LEFT
                let (px, py) = state.pointer_xy;
                match bstate {
                    wl_pointer::ButtonState::Pressed => {
                        state.pointer_down = true;
                        state.pending_events.push(InputEvent::TouchDown {
                            id: -100,
                            x: px,
                            y: py,
                        });
                    }
                    wl_pointer::ButtonState::Released => {
                        if state.pointer_down {
                            state.pointer_down = false;
                            state.pending_events.push(InputEvent::TouchUp { id: -100 });
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_keyboard::Event::Key {
            key,
            state: WEnum::Value(wl_keyboard::KeyState::Pressed),
            ..
        } = event
        {
            match key {
                // Linux evdev keycodes: KEY_ESC=1, KEY_BACK=158, KEY_VOLUMEDOWN=114, KEY_VOLUMEUP=115, KEY_SPACE=57
                1 | 158 => state.pending_events.push(InputEvent::BackKey),
                114 | 115 | 57 => state.pending_events.push(InputEvent::ShutterKey),
                _ => {}
            }
        }
    }
}
