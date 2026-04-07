"""Native macOS scroll-wheel support for Tk canvases via pyobjc.

Tk 9.x on macOS (Aqua) does not deliver <MouseWheel> events from external
(discrete) scroll devices.  This module installs a lightweight NSEvent local
monitor that forwards scroll deltas to registered Tk canvas widgets, fully
bypassing the broken Tk event pipeline.

The NSEvent handler cannot touch Tk directly (GIL / thread-safety), so it
drops scroll steps into a :class:`queue.Queue`.  A fast Tk ``after()`` poll
drains the queue and applies the scrolls on the main thread.

Usage:
    from utils.macos_scroll import NativeScrollMonitor

    monitor = NativeScrollMonitor(tk_root)
    monitor.register(canvas_widget)
    ...
    monitor.unregister(canvas_widget)
    monitor.stop()            # remove NSEvent observer
"""

from __future__ import annotations

import queue
import sys

if sys.platform != "darwin":
    class NativeScrollMonitor:
        """No-op stub on non-macOS platforms."""
        def __init__(self, tk_root):
            pass
        def register(self, canvas):
            pass
        def unregister(self, canvas):
            pass
        def stop(self):
            pass

else:
    try:
        from AppKit import NSEvent, NSScrollWheel
        _PYOBJC_AVAILABLE = True
    except ImportError:
        _PYOBJC_AVAILABLE = False

    _POLL_MS = 16  # ~60 fps

    class NativeScrollMonitor:
        """Intercepts macOS scroll-wheel events and routes them to Tk canvases."""

        def __init__(self, tk_root):
            self._root = tk_root
            self._canvases: list = []
            self._observer = None
            self._queue: queue.Queue = queue.Queue()
            self._poll_id = None
            if _PYOBJC_AVAILABLE:
                self._install()

        # -- public API ---------------------------------------------------

        def register(self, canvas) -> None:
            if canvas not in self._canvases:
                self._canvases.append(canvas)

        def unregister(self, canvas) -> None:
            try:
                self._canvases.remove(canvas)
            except ValueError:
                pass

        def stop(self) -> None:
            if self._observer is not None:
                NSEvent.removeMonitor_(self._observer)
                self._observer = None
            if self._poll_id is not None:
                try:
                    self._root.after_cancel(self._poll_id)
                except Exception:
                    pass
                self._poll_id = None
            self._canvases.clear()

        # -- internals ----------------------------------------------------

        def _install(self) -> None:
            self._observer = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
                1 << NSScrollWheel, self._handle
            )
            self._schedule_poll()

        def _schedule_poll(self) -> None:
            try:
                self._poll_id = self._root.after(_POLL_MS, self._poll)
            except Exception:
                self._poll_id = None

        def set_active_canvas(self, canvas) -> None:
            """Called from Tk <Enter> bindings to track the hovered canvas."""
            self._active_canvas = canvas

        def _handle(self, ns_event):
            """Called on the Cocoa event thread — must NOT touch Tk."""
            dy = ns_event.scrollingDeltaY()
            if abs(dy) >= 0.01:
                step = -1 if dy > 0 else 1
                self._queue.put(step)
            return ns_event

        def _poll(self) -> None:
            """Drains the queue on the Tk main thread."""
            accumulated = 0
            try:
                while True:
                    accumulated += self._queue.get_nowait()
            except queue.Empty:
                pass

            if accumulated != 0:
                canvas = getattr(self, "_active_canvas", None)
                if canvas is None:
                    canvas = self._find_hovered_canvas()
                if canvas is not None:
                    try:
                        if canvas.yview() != (0.0, 1.0):
                            canvas.yview_scroll(accumulated, "units")
                    except Exception:
                        pass

            self._schedule_poll()

        def _find_hovered_canvas(self):
            """Return the registered canvas under the mouse pointer, if any."""
            # Drop dead widgets first.
            alive = []
            for c in self._canvases:
                try:
                    if c.winfo_exists():
                        alive.append(c)
                except Exception:
                    pass
            self._canvases = alive

            if not alive:
                return None

            try:
                px, py = self._root.winfo_pointerxy()
            except Exception:
                return None

            for canvas in alive:
                try:
                    cx = canvas.winfo_rootx()
                    cy = canvas.winfo_rooty()
                    cw = canvas.winfo_width()
                    ch = canvas.winfo_height()
                    if cx <= px <= cx + cw and cy <= py <= cy + ch:
                        return canvas
                except Exception:
                    continue

            return None
