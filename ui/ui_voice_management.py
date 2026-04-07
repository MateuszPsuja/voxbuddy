import os
import sys
import threading
from tkinter import Canvas, filedialog

import customtkinter as ctk
import numpy as np

from utils.macos_scroll import NativeScrollMonitor
from engines.mlx_chatterbox_engine import MLXChatterboxGenerator as ChatterboxGenerator
from ui.ui_button_theme import POPUP_BUTTON_GAP, POPUP_BUTTON_HEIGHT, apply_button_style, get_button_style
from ui.ui_dialogs import draw_waveform, extract_waveform_levels
from ui.ui_playback_state import apply_playback_finish, apply_playback_progress, is_active_session, reset_playback_position, start_playback_session
from config.voice_catalog import build_voice_dropdown_state, get_builtin_voice_sections, get_language_name, _short_display_name_from_voice_id


class VoiceManagementMixin:
    def _ensure_voice_dropdown_mousewheel_dispatcher(self):
        if getattr(self, "_voice_dropdown_mousewheel_bound", False):
            return

        self._voice_dropdown_mousewheel_bound = True
        self.bind_all("<MouseWheel>", self._dispatch_voice_dropdown_mousewheel, add="+")
        self.bind_all("<Button-4>", self._dispatch_voice_dropdown_mousewheel, add="+")
        self.bind_all("<Button-5>", self._dispatch_voice_dropdown_mousewheel, add="+")

    def _bind_voice_dropdown_mousewheel(self):
        if not hasattr(self, "voice_dropdown"):
            return

        self._ensure_voice_dropdown_mousewheel_dispatcher()

        dropdown_menu = getattr(self.voice_dropdown, "_dropdown_menu", None)

        if dropdown_menu is not None:
            dropdown_menu.bind("<MouseWheel>", self._on_voice_dropdown_mousewheel, add="+")
            dropdown_menu.bind("<Button-4>", self._on_voice_dropdown_mousewheel, add="+")
            dropdown_menu.bind("<Button-5>", self._on_voice_dropdown_mousewheel, add="+")

    def _is_popup_overlay_active(self):
        popup_dialog = getattr(self, "popup_dialog", None)
        if popup_dialog is None:
            return False

        overlay = getattr(popup_dialog, "overlay", None)
        if overlay is None:
            return False

        try:
            return bool(overlay.winfo_exists())
        except Exception:
            return False

    def _dispatch_voice_dropdown_mousewheel(self, event):
        if self._is_popup_overlay_active():
            return None

        if not hasattr(self, "voice_dropdown"):
            return None

        x_root = getattr(event, "x_root", None)
        y_root = getattr(event, "y_root", None)
        if x_root is None or y_root is None:
            try:
                x_root, y_root = self.winfo_pointerxy()
            except Exception:
                return None

        hovered_widget = self.winfo_containing(x_root, y_root)
        if hovered_widget is None:
            return None

        try:
            dropdown_menu = getattr(self.voice_dropdown, "_dropdown_menu", None)
            over_dropdown = self._is_widget_descendant_of(hovered_widget, self.voice_dropdown)
            over_menu = dropdown_menu is not None and self._is_widget_descendant_of(hovered_widget, dropdown_menu)
            if not over_dropdown and not over_menu:
                return None
        except Exception:
            return None

        return self._on_voice_dropdown_mousewheel(event)

    def _on_voice_dropdown_mousewheel(self, event):
        if not hasattr(self, "voice_dropdown"):
            return None

        direction = self._scroll_step_from_mousewheel_event(event)
        if direction == 0:
            return None

        self._cycle_voice_selection(direction)
        return "break"

    def _cycle_voice_selection(self, direction):
        selectable_voices = [name for name in self._all_voice_names if not name.startswith("---")]
        if not selectable_voices:
            return

        current_voice = self.voice_var.get()
        try:
            current_index = selectable_voices.index(current_voice)
        except ValueError:
            current_index = 0

        next_index = (current_index + direction) % len(selectable_voices)
        next_voice = selectable_voices[next_index]
        self.voice_var.set(next_voice)
        self._on_voice_change(next_voice)

    def _scroll_step_from_mousewheel_event(self, event):
        if getattr(event, "num", None) == 4:
            return -1
        if getattr(event, "num", None) == 5:
            return 1
        if sys.platform == "darwin":
            delta = float(getattr(event, "delta", 0) or 0)
            if delta == 0:
                return 0
            return -1 if delta > 0 else 1
        if sys.platform.startswith("win"):
            return -int(event.delta / 120) if event.delta else 0

        delta = float(getattr(event, "delta", 0) or 0)
        if delta == 0:
            return 0
        if abs(delta) >= 120:
            return -int(delta / 120)
        return -1 if delta > 0 else 1

    def _resolve_scrollable_canvas(self, scrollable_frame):
        # CustomTkinter internals can differ by version, so probe likely canvas attrs.
        for attr in ("_parent_canvas", "_canvas"):
            canvas = getattr(scrollable_frame, attr, None)
            if canvas is not None:
                return canvas
        return None

    def _is_widget_descendant_of(self, widget, ancestor):
        current = widget
        while current is not None:
            if current == ancestor:
                return True
            current = getattr(current, "master", None)
        return False

    def _ensure_voice_popup_list_mousewheel_dispatcher(self):
        if getattr(self, "_voice_popup_list_mousewheel_bound", False):
            return

        self._voice_popup_list_mousewheel_bound = True
        self.bind_all("<MouseWheel>", self._dispatch_voice_popup_list_mousewheel, add="+")
        self.bind_all("<Button-4>", self._dispatch_voice_popup_list_mousewheel, add="+")
        self.bind_all("<Button-5>", self._dispatch_voice_popup_list_mousewheel, add="+")
        self.bind_all("<Motion>", self._track_active_voice_popup_canvas, add="+")

    def _track_active_voice_popup_canvas(self, event):
        canvases = getattr(self, "_voice_popup_list_canvases", None)
        if not canvases:
            self._active_voice_popup_list_canvas = None
            return None

        x_root = getattr(event, "x_root", None)
        y_root = getattr(event, "y_root", None)
        if x_root is None or y_root is None:
            try:
                x_root, y_root = self.winfo_pointerxy()
            except Exception:
                self._active_voice_popup_list_canvas = None
                return None

        hovered_widget = self.winfo_containing(x_root, y_root)
        if hovered_widget is None:
            self._active_voice_popup_list_canvas = None
            return None

        for canvas in canvases:
            try:
                if canvas.winfo_exists() and self._is_widget_descendant_of(hovered_widget, canvas):
                    self._active_voice_popup_list_canvas = canvas
                    return None
            except Exception:
                continue

        self._active_voice_popup_list_canvas = None
        return None

    def _dispatch_voice_popup_list_mousewheel(self, event):
        active_canvas = getattr(self, "_active_voice_popup_list_canvas", None)
        if active_canvas is not None:
            try:
                if active_canvas.winfo_exists():
                    step = self._scroll_step_from_mousewheel_event(event)
                    if step != 0:
                        active_canvas.yview_scroll(step, "units")
                        return "break"
            except Exception:
                self._active_voice_popup_list_canvas = None

        canvases = getattr(self, "_voice_popup_list_canvases", None)
        if not canvases:
            return None

        # Drop stale popup canvases before routing scroll.
        alive_canvases = []
        for canvas in canvases:
            try:
                if canvas.winfo_exists():
                    alive_canvases.append(canvas)
            except Exception:
                pass
        self._voice_popup_list_canvases = alive_canvases
        canvases = alive_canvases
        if not canvases:
            return None

        x_root = getattr(event, "x_root", None)
        y_root = getattr(event, "y_root", None)
        if x_root is None or y_root is None:
            try:
                x_root, y_root = self.winfo_pointerxy()
            except Exception:
                return None

        hovered_widget = self.winfo_containing(x_root, y_root)
        if hovered_widget is None:
            return None

        for canvas in canvases:

            if not self._is_widget_descendant_of(hovered_widget, canvas):
                continue

            try:
                if not canvas.winfo_exists():
                    continue
            except Exception:
                continue

            step = self._scroll_step_from_mousewheel_event(event)
            if step == 0:
                return None

            canvas.yview_scroll(step, "units")
            return "break"

        return None

    def _bind_scrollable_frame_mousewheel(self, scrollable_frame):
        canvas = self._resolve_scrollable_canvas(scrollable_frame)
        if canvas is None:
            return

        def focus_canvas(_event=None):
            try:
                canvas.focus_set()
            except Exception:
                pass

        # Keep the list canvas focused so MouseWheel events are delivered in
        # modal overlays across macOS mouse/trackpad input paths.
        canvas.bind("<Enter>", focus_canvas, add="+")
        scrollable_frame.bind("<Enter>", focus_canvas, add="+")
        parent_frame = getattr(scrollable_frame, "_parent_frame", None)
        if parent_frame is not None:
            parent_frame.bind("<Enter>", focus_canvas, add="+")
        focus_canvas()

        # Direct widget-level MouseWheel bindings – immune to the macOS
        # grab_set + bind_all delivery issue with external scroll wheels.
        def direct_scroll(event):
            step = self._scroll_step_from_mousewheel_event(event)
            if step != 0:
                canvas.yview_scroll(step, "units")
            return "break"

        canvas.bind("<MouseWheel>", direct_scroll, add="+")
        canvas.bind("<Button-4>", direct_scroll, add="+")
        canvas.bind("<Button-5>", direct_scroll, add="+")
        scrollable_frame.bind("<MouseWheel>", direct_scroll, add="+")
        scrollable_frame.bind("<Button-4>", direct_scroll, add="+")
        scrollable_frame.bind("<Button-5>", direct_scroll, add="+")
        if parent_frame is not None:
            parent_frame.bind("<MouseWheel>", direct_scroll, add="+")
            parent_frame.bind("<Button-4>", direct_scroll, add="+")
            parent_frame.bind("<Button-5>", direct_scroll, add="+")

        def check_if_master_is_canvas(_widget):
            try:
                pointer_x, pointer_y = self.winfo_pointerxy()
                hovered_widget = self.winfo_containing(pointer_x, pointer_y)
            except Exception:
                return False

            if hovered_widget is None:
                return False
            return self._is_widget_descendant_of(hovered_widget, canvas)

        # CustomTkinter wheel routing checks event.widget ancestry, which can break
        # in modal overlays; use pointer position for this popup instance instead.
        scrollable_frame.check_if_master_is_canvas = check_if_master_is_canvas

        def activate_canvas(_event=None):
            self._active_voice_popup_list_canvas = canvas
            monitor = getattr(self, "_native_scroll_monitor", None)
            if monitor is not None:
                monitor.set_active_canvas(canvas)

        def deactivate_canvas(_event=None):
            if getattr(self, "_active_voice_popup_list_canvas", None) == canvas:
                self._active_voice_popup_list_canvas = None

        canvas.bind("<Enter>", activate_canvas, add="+")
        canvas.bind("<Leave>", deactivate_canvas, add="+")
        scrollable_frame.bind("<Enter>", activate_canvas, add="+")
        scrollable_frame.bind("<Leave>", deactivate_canvas, add="+")

        canvases = getattr(self, "_voice_popup_list_canvases", None)
        if canvases is None:
            canvases = []
            self._voice_popup_list_canvases = canvases

        if canvas not in canvases:
            canvases.append(canvas)

        # Register with native macOS scroll monitor (Tk 9.x workaround).
        monitor = getattr(self, "_native_scroll_monitor", None)
        if monitor is not None:
            monitor.register(canvas)

        self._ensure_voice_popup_list_mousewheel_dispatcher()

    def _focus_first_alive_popup_canvas(self):
        canvases = getattr(self, "_voice_popup_list_canvases", None)
        if not canvases:
            return
        for canvas in canvases:
            try:
                if canvas.winfo_exists():
                    canvas.focus_set()
                    return
            except Exception:
                continue

    def _init_voice_dropdown(self):
        self._update_voice_list()
        self.voice_var = ctk.StringVar(value=self._all_voice_names[0])
        self.voice_dropdown = ctk.CTkOptionMenu(
            self.voice_frame,
            variable=self.voice_var,
            values=self._all_voice_names,
            font=ctk.CTkFont(size=12),
            width=260,
            command=self._on_voice_change,
        )
        self._bind_voice_dropdown_mousewheel()

    def _update_voice_list(self):
        # Determine current language code from display mapping
        lang_code = None
        try:
            current_display = self.language_var.get()
            lang_code = self._display_to_language.get(current_display)
        except Exception:
            lang_code = None

        self._all_voice_names, self._voice_display_to_info = build_voice_dropdown_state(lang_code)

        if hasattr(self, "voice_dropdown"):
            self.voice_dropdown.configure(values=self._all_voice_names)
            first_voice = next((name for name in self._all_voice_names if not name.startswith("---")), None)
            if first_voice:
                self.voice_var.set(first_voice)

        if hasattr(self, "_custom_voices"):
            self._update_voice_list_with_custom()

    def _on_voice_change(self, selection):
        is_custom_voice = False
        if selection in self._voice_display_to_info:
            gender, voice_id = self._voice_display_to_info[selection]
            if gender == "custom":
                is_custom_voice = True
                self._current_custom_voice = self._custom_voices.get(voice_id)
                if self._current_custom_voice:
                    self._update_status(f"Selected custom voice: {voice_id}")
                else:
                    self._update_status(f"Selected voice: {selection}")

        if not is_custom_voice:
            self._current_custom_voice = None

        if selection in self._voice_display_to_info:
            gender, voice_id = self._voice_display_to_info[selection]
            if gender == "custom":
                return

            if voice_id in ChatterboxGenerator.POLISH_VOICES:
                current_lang = self.language_var.get()
                if self._display_to_language.get(current_lang, "en") != "pl":
                    self.language_var.set("Polish")
                    self._update_status(f"Selected {gender} voice: {voice_id} (Polish language auto-enabled)")
                    return

            self._update_status(f"Selected {gender} voice: {voice_id}")
        else:
            self._update_status(f"Selected voice: {selection}")

    def _load_custom_voices(self):
        # Keep legacy mapping (name -> path) for compatibility, and metadata separately
        self._custom_voices = self.voice_recorder.get_custom_voices()
        # Sidecar JSON metadata is deprecated; rely on filename-based inference.
        self._custom_voices_meta = {}
        self._update_voice_list_with_custom()

    def _create_voice_clone_buttons(self):
        self.clone_btn_frame = ctk.CTkFrame(self.voice_frame, fg_color="transparent")
        self.clone_btn_frame.grid(row=2, column=0, padx=10, pady=(4, 10), sticky="ew")
        self.clone_btn_frame.grid_columnconfigure((0, 1, 2), weight=1, uniform="voice-actions")

        self.load_voice_btn = ctk.CTkButton(
            self.clone_btn_frame,
            text="Load File",
            font=ctk.CTkFont(size=12),
            width=90,
            height=28,
            fg_color=get_button_style("accent")["fg_color"],
            hover_color=get_button_style("accent")["hover_color"],
            text_color=get_button_style("accent")["text_color"],
            command=self._load_voice_file,
        )
        self.load_voice_btn.grid(row=0, column=0, padx=(0, 4), pady=(0, 2), sticky="ew")

        self.record_voice_btn = ctk.CTkButton(
            self.clone_btn_frame,
            text="Record",
            font=ctk.CTkFont(size=12),
            width=90,
            height=28,
            fg_color=get_button_style("record")["fg_color"],
            hover_color=get_button_style("record")["hover_color"],
            text_color=get_button_style("record")["text_color"],
            command=self._record_voice,
        )
        self.record_voice_btn.grid(row=0, column=1, padx=4, pady=(0, 2), sticky="ew")

        self.manage_voices_btn = ctk.CTkButton(
            self.clone_btn_frame,
            text="Voices",
            font=ctk.CTkFont(size=12),
            width=90,
            height=28,
            fg_color=get_button_style("success")["fg_color"],
            hover_color=get_button_style("success")["hover_color"],
            text_color=get_button_style("success")["text_color"],
            command=self._manage_voices,
        )
        self.manage_voices_btn.grid(row=0, column=2, padx=(4, 0), pady=(0, 2), sticky="ew")

    def _update_voice_list_with_custom(self):
        if not hasattr(self, "_all_voice_names"):
            return

        # Determine the currently active language code for filtering
        active_lang = None
        try:
            current_display = self.language_var.get()
            active_lang = self._display_to_language.get(current_display)
        except Exception:
            active_lang = None

        custom_section = "--- My Voices ---"
        # Custom entries are appended after this section; trimming from here avoids stale duplicates.
        if custom_section in self._all_voice_names:
            section_index = self._all_voice_names.index(custom_section)
            self._all_voice_names = self._all_voice_names[:section_index]

        keys_to_remove = [
            key
            for key, info in self._voice_display_to_info.items()
            if (isinstance(info, tuple) and info and info[0] == "custom") or key.startswith("🎤")
        ]
        for key in keys_to_remove:
            del self._voice_display_to_info[key]

        if self._custom_voices:
            visible = []
            for voice_name in sorted(self._custom_voices.keys()):
                # Infer language code from filename prefix like 'en_name'
                voice_lang = None
                if "_" in voice_name:
                    prefix = voice_name.split("_", 1)[0]
                    if 1 < len(prefix) <= 3:
                        voice_lang = prefix

                # Apply language filter: if an active language is selected and doesn't match, skip
                if active_lang and voice_lang and voice_lang != active_lang:
                    continue

                # Normalize recorded voice display to match built-in voices.
                # Use the short display name helper to strip any filename prefixes
                # (e.g. language tokens) from the visible name.
                short_name = _short_display_name_from_voice_id(voice_name)
                if voice_lang:
                    lang_name = get_language_name(voice_lang)
                    display_name = f"{lang_name} — {short_name}"
                else:
                    display_name = short_name
                visible.append((display_name, voice_name))

            if visible:
                self._all_voice_names.append(custom_section)
                for display_name, voice_name in visible:
                    self._all_voice_names.append(display_name)
                    self._voice_display_to_info[display_name] = ("custom", voice_name)

        if hasattr(self, "voice_dropdown"):
            self.voice_dropdown.configure(values=self._all_voice_names)

    def _load_voice_file(self):
        self._show_load_voice_popup()

    def _ensure_voice_file_popup_state(self):
        state = getattr(self, "_voice_file_popup_state", None)
        if state is None:
            state = {
                "audio_data": None,
                "sample_rate": 24000,
                "duration_seconds": 0.0,
                "waveform_levels": [],
                "phase": "idle",
                "progress": 0.0,
                "elapsed_seconds": 0.0,
                "current_frame": 0,
                "session_id": 0,
                "source_name": "",
                "voice_name": "",
                "popup_open": False,
                "widgets": {},
                "error_message": None,
                "lang_prefix_var": None,
                "lang_prefix_display_to_code": {},
            }
            self._voice_file_popup_state = state
        return state

    def _show_load_voice_popup(self):
        state = self._ensure_voice_file_popup_state()
        state.update(
            {
                "audio_data": None,
                "sample_rate": 24000,
                "duration_seconds": 0.0,
                "waveform_levels": [],
                "phase": "idle",
                "progress": 0.0,
                "elapsed_seconds": 0.0,
                "current_frame": 0,
                "session_id": state["session_id"] + 1,
                "source_name": "",
                "voice_name": "",
                "popup_open": True,
                "widgets": {},
                "error_message": None,
                "lang_prefix_var": None,
                "lang_prefix_display_to_code": {},
            }
        )

        self.popup_dialog.show(
            title="Load Voice File",
            message="",
            buttons=[],
            content_builder=self._build_load_voice_file_content,
            content_expand=False,
        )

    def _build_load_voice_file_content(self, parent, popup_width, popup_height):
        state = self._ensure_voice_file_popup_state()

        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=0)

        main_content = ctk.CTkFrame(parent, fg_color="transparent")
        main_content.grid(row=0, column=0, sticky="nsew")
        main_content.grid_columnconfigure(0, weight=1)

        helper_label = ctk.CTkLabel(
            main_content,
            text="Select an audio file, preview it, then use this file to save as a custom voice.",
            font=ctk.CTkFont(size=13),
            justify="left",
            anchor="w",
            wraplength=max(popup_width - 30, 320),
        )
        helper_label.pack(fill="x", pady=(0, 8))

        # Error message label (hidden by default)
        error_label = ctk.CTkLabel(
            main_content,
            text="",
            font=ctk.CTkFont(size=12),
            justify="left",
            anchor="w",
            text_color="#FF6B6B",
            wraplength=max(popup_width - 30, 320),
        )


        ctk.CTkFrame(main_content, height=2, fg_color="#454545").pack(fill="x", pady=(0, 12))

        preview_frame = ctk.CTkFrame(main_content, fg_color="#303030")
        preview_frame.pack(fill="x", pady=(0, 10))
        preview_frame.grid_columnconfigure(0, weight=1)

        preview_title = ctk.CTkLabel(
            preview_frame,
            text="Waveform Preview",
            font=ctk.CTkFont(size=13, weight="bold"),
            justify="left",
            anchor="w",
        )
        preview_title.pack(fill="x", padx=12, pady=(10, 6))

        waveform_canvas = Canvas(
            preview_frame,
            height=128,
            bg="#151515",
            highlightthickness=1,
            highlightbackground="#404040",
            relief="flat",
        )
        waveform_canvas.pack(fill="x", padx=12, pady=(0, 8))

        time_label = ctk.CTkLabel(
            preview_frame,
            text="00.0s / 00.0s",
            font=ctk.CTkFont(size=12),
            justify="left",
            anchor="w",
        )
        time_label.pack(fill="x", padx=12, pady=(0, 10))

        playback_buttons = ctk.CTkFrame(preview_frame, fg_color="transparent")
        playback_buttons.pack(fill="x", padx=12, pady=(0, 12))
        playback_buttons.grid_columnconfigure((0, 1), weight=1)

        play_pause_button = ctk.CTkButton(
            playback_buttons,
            text="Play",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("primary")["fg_color"],
            hover_color=get_button_style("primary")["hover_color"],
            text_color=get_button_style("primary")["text_color"],
            command=self._toggle_loaded_voice_play_pause,
        )
        play_pause_button.grid(row=0, column=0, padx=POPUP_BUTTON_GAP, sticky="ew")

        stop_button = ctk.CTkButton(
            playback_buttons,
            text="Stop",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("danger")["fg_color"],
            hover_color=get_button_style("danger")["hover_color"],
            text_color=get_button_style("danger")["text_color"],
            command=self._stop_loaded_voice_playback,
        )
        stop_button.grid(row=0, column=1, padx=POPUP_BUTTON_GAP, sticky="ew")

        name_frame = ctk.CTkFrame(main_content, fg_color="transparent")
        name_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            name_frame,
            text="Voice Name",
            font=ctk.CTkFont(size=12, weight="bold"),
            justify="left",
            anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))

        voice_name_var = ctk.StringVar(value=state.get("voice_name", ""))
        voice_name_entry = ctk.CTkEntry(
            name_frame,
            textvariable=voice_name_var,
            placeholder_text="Enter a name for this voice",
            height=36,
        )
        voice_name_entry.grid(row=1, column=0, sticky="ew")
        voice_name_entry.bind("<KeyRelease>", lambda _event: self._refresh_load_voice_popup_ui())

        ctk.CTkLabel(
            name_frame,
            text="Language Prefix",
            font=ctk.CTkFont(size=12, weight="bold"),
            justify="left",
            anchor="w",
        ).grid(row=2, column=0, sticky="w", pady=(8, 4))

        prefix_languages = [("— none —", None)] + list(ChatterboxGenerator.LANGUAGES)
        lang_prefix_display_to_code = {display: code for display, code in prefix_languages}
        lang_prefix_var = ctk.StringVar(value="— none —")
        state["lang_prefix_var"] = lang_prefix_var
        state["lang_prefix_display_to_code"] = lang_prefix_display_to_code

        lang_prefix_dropdown = ctk.CTkOptionMenu(
            name_frame,
            variable=lang_prefix_var,
            values=[display for display, _ in prefix_languages],
            height=36,
        )
        lang_prefix_dropdown.grid(row=3, column=0, sticky="ew")

        action_buttons = ctk.CTkFrame(parent, fg_color="transparent")
        action_buttons.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        action_buttons.grid_columnconfigure((0, 1, 2), weight=1)

        load_button = ctk.CTkButton(
            action_buttons,
            text="Load File",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("accent")["fg_color"],
            hover_color=get_button_style("accent")["hover_color"],
            text_color=get_button_style("accent")["text_color"],
            command=self._do_load_voice_file,
        )
        load_button.grid(row=0, column=0, padx=POPUP_BUTTON_GAP, sticky="ew")

        use_button = ctk.CTkButton(
            action_buttons,
            text="Use this file",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("primary")["fg_color"],
            hover_color=get_button_style("primary")["hover_color"],
            text_color=get_button_style("primary")["text_color"],
            command=self._use_loaded_voice_file,
        )
        use_button.grid(row=0, column=1, padx=POPUP_BUTTON_GAP, sticky="ew")

        cancel_button = ctk.CTkButton(
            action_buttons,
            text="Close",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("close")["fg_color"],
            hover_color=get_button_style("close")["hover_color"],
            text_color=get_button_style("close")["text_color"],
            command=self._cancel_load_voice_popup,
        )
        cancel_button.grid(row=0, column=2, padx=POPUP_BUTTON_GAP, sticky="ew")

        state["widgets"] = {
            "preview_title": preview_title,
            "preview_frame": preview_frame,
            "name_frame": name_frame,
            "waveform_canvas": waveform_canvas,
            "time_label": time_label,
            "play_pause_button": play_pause_button,
            "stop_button": stop_button,
            "use_button": use_button,
            "playback_buttons": playback_buttons,
            "voice_name_var": voice_name_var,
            "voice_name_entry": voice_name_entry,
            "error_label": error_label,
            "lang_prefix_dropdown": lang_prefix_dropdown,
        }

        self._refresh_load_voice_popup_ui()

    def _refresh_load_voice_popup_ui(self):
        state = self._ensure_voice_file_popup_state()
        widgets = state.get("widgets") or {}
        if not widgets:
            return

        has_audio = state.get("audio_data") is not None
        has_error = state.get("error_message") is not None
        preview_title = widgets.get("preview_title")
        waveform_canvas = widgets.get("waveform_canvas")
        preview_frame = widgets.get("preview_frame")
        name_frame = widgets.get("name_frame")
        time_label = widgets.get("time_label")
        play_pause_button = widgets.get("play_pause_button")
        stop_button = widgets.get("stop_button")
        use_button = widgets.get("use_button")
        playback_buttons = widgets.get("playback_buttons")
        error_label = widgets.get("error_label")
        
        # Clear error label if no error
        if error_label is not None:
            if has_error:
                error_label.configure(text=state["error_message"])
                if not error_label.winfo_manager():
                    error_label.pack(fill="x", pady=(0, 8), before=preview_frame)
            else:
                error_label.configure(text="")
                if error_label.winfo_manager():
                    error_label.pack_forget()

        # (No non-blocking warnings displayed here)

        voice_name_var = widgets.get("voice_name_var")

        voice_name = ""
        if voice_name_var is not None:
            voice_name = voice_name_var.get().strip()
            state["voice_name"] = voice_name

        if preview_title is not None:
            if has_error:
                preview_title.configure(text="Error")
            else:
                selected_name = state.get("source_name")
                if selected_name:
                    preview_title.configure(text=f"Waveform Preview - {selected_name}")
                else:
                    preview_title.configure(text="Waveform Preview")

        if not has_audio:
            # Show error message on waveform canvas if present
            if has_error and waveform_canvas is not None:
                waveform_canvas.delete("all")
                waveform_canvas.create_text(
                    150, 64,
                    text=state["error_message"],
                    fill="#FF6B6B",
                    font=ctk.CTkFont(size=11),
                    anchor="center",
                    width=280,
                )
            
            if preview_frame is not None and preview_frame.winfo_manager():
                preview_frame.pack_forget()
            if name_frame is not None and name_frame.winfo_manager():
                name_frame.pack_forget()
            if play_pause_button is not None:
                apply_button_style(play_pause_button, "primary", disabled=True, text="Play")
            if stop_button is not None:
                apply_button_style(stop_button, "danger", disabled=True)
            if use_button is not None:
                apply_button_style(use_button, "primary", disabled=True)
        else:
            if preview_frame is not None and not preview_frame.winfo_manager():
                preview_frame.pack(fill="x", pady=(0, 10))
            if name_frame is not None and not name_frame.winfo_manager():
                name_frame.pack(fill="x", pady=(0, 10))

            if use_button is not None:
                apply_button_style(use_button, "primary", disabled=not bool(voice_name))

            phase = state.get("phase", "idle")
            if play_pause_button is not None:
                if phase == "playing":
                    apply_button_style(play_pause_button, "playback", text="Pause")
                elif phase == "paused":
                    apply_button_style(play_pause_button, "primary", text="Resume")
                else:
                    apply_button_style(play_pause_button, "primary", text="Play")

            if stop_button is not None:
                stop_state = "disabled" if state.get("progress", 0.0) <= 0.0 and phase in {"idle", "finished", "stopped"} else "normal"
                apply_button_style(stop_button, "danger", disabled=(stop_state == "disabled"))

            self._draw_loaded_voice_waveform()

            if time_label is not None:
                elapsed = float(state.get("elapsed_seconds", 0.0) or 0.0)
                duration = float(state.get("duration_seconds", 0.0) or 0.0)
                time_label.configure(text=f"{elapsed:04.1f}s / {duration:04.1f}s")

        popup_card = getattr(self.popup_dialog, "popup_card", None)
        if popup_card is not None:
            try:
                popup_card.update_idletasks()
                popup_card.place(relx=0.5, rely=0.5, anchor="center")
            except Exception:
                pass

    def _draw_loaded_voice_waveform(self):
        state = self._ensure_voice_file_popup_state()
        widgets = state.get("widgets") or {}
        canvas = widgets.get("waveform_canvas")
        if canvas is None:
            return

        levels = list(state.get("waveform_levels", []))
        phase = state.get("phase", "idle")
        if phase == "playing":
            line_color = "#4CAF50"
        else:
            line_color = "#5C6BC0"
        draw_waveform(
            canvas,
            levels,
            progress=float(state.get("progress", 0.0) or 0.0),
            line_color=line_color,
            playhead_color="#FF9800",
            empty_text="Waveform preview will appear here",
        )

    def _do_load_voice_file(self):
        state = self._ensure_voice_file_popup_state()

        self._clear_error_in_popup()

        filepath = filedialog.askopenfilename(
            title="Select Voice File",
            filetypes=[
                ("Audio files", "*.wav *.mp3"),
                ("WAV files", "*.wav"),
                ("MP3 files", "*.mp3"),
                ("All files", "*.*"),
            ],
        )

        if not filepath:
            return

        # Load voice file - now returns (audio_data, sample_rate, error_message)
        audio_data, sample_rate, load_error = self.voice_recorder.load_voice_file(filepath)
        
        # Handle file loading errors
        if load_error is not None:
            self._clear_loaded_voice_preview_state()
            self._update_status(f"Error: {load_error}")
            self._show_error_in_popup(load_error)
            self._refresh_load_voice_popup_ui()
            return

        if audio_data is None or sample_rate is None:
            self._clear_loaded_voice_preview_state()
            self._update_status("Error: Failed to load audio file")
            self._show_error_in_popup("Failed to load audio file")
            self._refresh_load_voice_popup_ui()
            return

        # Validate audio duration and quality
        is_valid, validation_message, *_ = self.voice_recorder.validate_audio(audio_data, sample_rate)
        # If a hard validation error, show blocking popup as before
        if not is_valid:
            self._clear_loaded_voice_preview_state()
            self._update_status(f"Validation error: {validation_message}")
            self._show_error_in_popup(validation_message)
            self._refresh_load_voice_popup_ui()
            return

        audio_np = np.asarray(audio_data, dtype=np.float32)
        sample_rate = int(sample_rate or 24000)
        duration = len(audio_np) / max(sample_rate, 1)

        state.update(
            {
                "audio_data": audio_np,
                "sample_rate": sample_rate,
                "duration_seconds": duration,
                "waveform_levels": extract_waveform_levels(audio_np, 180),
                "phase": "idle",
                "progress": 0.0,
                "elapsed_seconds": 0.0,
                "current_frame": 0,
                "session_id": state["session_id"] + 1,
                "source_name": os.path.basename(filepath),
                "error_message": None,
            }
        )

        self._refresh_load_voice_popup_ui()

    def _toggle_loaded_voice_play_pause(self):
        state = self._ensure_voice_file_popup_state()
        if state.get("audio_data") is None:
            return

        if state["phase"] == "playing":
            self._pause_loaded_voice_playback()
            return

        if state["phase"] == "paused":
            self._resume_loaded_voice_playback()
            return

        self._start_loaded_voice_playback()

    def _start_loaded_voice_playback(self):
        state = self._ensure_voice_file_popup_state()
        audio_data = state.get("audio_data")
        if audio_data is None:
            return

        session_id = start_playback_session(state)
        sample_rate = int(state.get("sample_rate") or 24000)
        start_frame = int(state.get("current_frame") or 0)
        audio_copy = np.asarray(audio_data, dtype=np.float32)

        self._refresh_load_voice_popup_ui()

        play_thread = threading.Thread(
            target=self._play_loaded_voice_thread,
            args=(session_id, audio_copy, sample_rate, start_frame),
            daemon=True,
        )
        play_thread.start()

    def _pause_loaded_voice_playback(self):
        state = self._ensure_voice_file_popup_state()
        if state.get("phase") != "playing":
            return

        active_generator = self._get_active_generator()
        if hasattr(active_generator, "pause_audio"):
            active_generator.pause_audio()

        state["phase"] = "paused"
        self._refresh_load_voice_popup_ui()

    def _resume_loaded_voice_playback(self):
        state = self._ensure_voice_file_popup_state()
        if state.get("phase") != "paused":
            return

        active_generator = self._get_active_generator()
        if hasattr(active_generator, "resume_audio"):
            active_generator.resume_audio()

        state["phase"] = "playing"
        self._refresh_load_voice_popup_ui()

    def _stop_loaded_voice_playback(self):
        state = self._ensure_voice_file_popup_state()
        if state.get("audio_data") is None:
            return

        active_generator = self._get_active_generator()
        if hasattr(active_generator, "stop_audio"):
            active_generator.stop_audio()

        state["phase"] = "stopped"
        reset_playback_position(state)
        state["session_id"] += 1
        self._refresh_load_voice_popup_ui()

    def _play_loaded_voice_thread(self, session_id: int, audio_data: np.ndarray, sample_rate: int, start_frame: int):
        try:
            active_generator = self._get_active_generator()

            def progress_callback(played_frames, total_frames):
                self.after(
                    0,
                    lambda pf=played_frames, tf=total_frames, sid=session_id: self._handle_loaded_voice_playback_progress(sid, pf, tf),
                )

            play_result = active_generator.play_audio(
                audio_data,
                sample_rate=sample_rate,
                start_frame=start_frame,
                progress_callback=progress_callback,
            )

            self.after(0, lambda result=play_result, sid=session_id: self._handle_loaded_voice_playback_finished(sid, result))
        except Exception as error:
            self.after(0, lambda err=error, sid=session_id: self._handle_loaded_voice_playback_error(sid, err))

    def _handle_loaded_voice_playback_progress(self, session_id: int, played_frames: int, total_frames: int):
        state = self._ensure_voice_file_popup_state()
        if not is_active_session(state, session_id, require_popup_open=True, required_phase="playing"):
            return

        apply_playback_progress(state, played_frames, total_frames)
        self._refresh_load_voice_popup_ui()

    def _handle_loaded_voice_playback_finished(self, session_id: int, play_result):
        state = self._ensure_voice_file_popup_state()
        if not is_active_session(state, session_id, require_popup_open=True):
            return
        stopped = bool(play_result and play_result.get("stopped"))

        if state.get("phase") == "paused":
            return

        if stopped and state.get("phase") == "stopped":
            reset_playback_position(state)
            self._refresh_load_voice_popup_ui()
            return

        audio_data = state.get("audio_data")
        total_frames_fallback = len(audio_data) if audio_data is not None else 0
        apply_playback_finish(state, play_result, total_frames_fallback=total_frames_fallback)

        self._refresh_load_voice_popup_ui()

    def _handle_loaded_voice_playback_error(self, session_id: int, error: Exception):
        state = self._ensure_voice_file_popup_state()
        if not is_active_session(state, session_id, require_popup_open=True):
            return

        state["phase"] = "idle"
        self._refresh_load_voice_popup_ui()

    def _use_loaded_voice_file(self):
        state = self._ensure_voice_file_popup_state()
        audio_data = state.get("audio_data")
        sample_rate = int(state.get("sample_rate") or 24000)
        widgets = state.get("widgets") or {}
        voice_name_var = widgets.get("voice_name_var")
        voice_name = (voice_name_var.get().strip() if voice_name_var is not None else state.get("voice_name", "").strip())
        if audio_data is None:
            return

        if not voice_name:
            name_entry = widgets.get("voice_name_entry")
            if name_entry is not None:
                try:
                    name_entry.focus_set()
                except Exception:
                    pass
            return

        lang_prefix_var = state.get("lang_prefix_var")
        lang_prefix_display_to_code = state.get("lang_prefix_display_to_code") or {}
        lang_code = None
        if lang_prefix_var is not None:
            lang_code = lang_prefix_display_to_code.get(lang_prefix_var.get())
        if lang_code and not voice_name.startswith(lang_code + "_"):
            voice_name = lang_code + "_" + voice_name

        saved_path = self.voice_recorder.save_voice(audio_data, sample_rate, voice_name, language=lang_code)
        if saved_path:
            # Use the actual saved filename as the canonical custom voice name
            import os as _os

            saved_name = _os.path.splitext(_os.path.basename(saved_path))[0]
            self._custom_voices[saved_name] = saved_path
            self._update_voice_list_with_custom()
            selected_display_name = next(
                (
                    display_name
                    for display_name, info in getattr(self, "_voice_display_to_info", {}).items()
                    if info == ("custom", saved_name)
                ),
                None,
            )
            if hasattr(self, "voice_var") and selected_display_name:
                self.voice_var.set(selected_display_name)
                self._on_voice_change(selected_display_name)
            self._cancel_load_voice_popup()
        else:
            self._refresh_load_voice_popup_ui()

    def _clear_loaded_voice_preview_state(self):
        state = self._ensure_voice_file_popup_state()

        if state.get("phase") in {"playing", "paused"}:
            active_generator = self._get_active_generator()
            if hasattr(active_generator, "stop_audio"):
                active_generator.stop_audio()

        state.update(
            {
                "audio_data": None,
                "sample_rate": 24000,
                "duration_seconds": 0.0,
                "waveform_levels": [],
                "phase": "idle",
                "progress": 0.0,
                "elapsed_seconds": 0.0,
                "current_frame": 0,
                "session_id": state["session_id"] + 1,
                "source_name": "",
            }
        )

    def _show_error_in_popup(self, error_message: str):
        """Display an error message in the popup."""
        state = self._ensure_voice_file_popup_state()
        state["error_message"] = error_message
        
        # Show error in the error label
        widgets = state.get("widgets") or {}
        error_label = widgets.get("error_label")
        preview_title = widgets.get("preview_title")
        
        if error_label is not None:
            error_label.configure(text=error_message)
        
        if preview_title is not None:
            preview_title.configure(text="Error")

    def _clear_error_in_popup(self):
        """Clear error message in the popup."""
        state = self._ensure_voice_file_popup_state()
        state["error_message"] = None
        
        widgets = state.get("widgets") or {}
        preview_title = widgets.get("preview_title")
        
        if preview_title is not None:
            preview_title.configure(text="Waveform Preview")

    def _cancel_load_voice_popup(self):
        state = self._ensure_voice_file_popup_state()
        state["popup_open"] = False
        state["session_id"] += 1

        if state.get("phase") in {"playing", "paused"}:
            active_generator = self._get_active_generator()
            if hasattr(active_generator, "stop_audio"):
                active_generator.stop_audio()

        state["phase"] = "idle"
        state["progress"] = 0.0
        state["elapsed_seconds"] = 0.0
        state["current_frame"] = 0
        state["audio_data"] = None
        state["waveform_levels"] = []
        state["duration_seconds"] = 0.0
        state["source_name"] = ""
        state["voice_name"] = ""
        state["widgets"] = {}
        state["error_message"] = None

        self.popup_dialog.close()

    def _manage_voices(self):
        # Start native macOS scroll monitor for popup lifetime.
        self._native_scroll_monitor = NativeScrollMonitor(self)

        def _on_close():
            monitor = getattr(self, "_native_scroll_monitor", None)
            if monitor is not None:
                monitor.stop()
                self._native_scroll_monitor = None

        self.popup_dialog.show(
            title="Manage Voices",
            message="View or delete the custom voices saved on this device.",
            buttons=[("Close", _on_close, "close")],
            content_builder=self._build_manage_voices_content,
        )

    def _build_manage_voices_content(self, parent, popup_width, popup_height):
        tabview = ctk.CTkTabview(parent)
        tabview.pack(fill="both", expand=True)

        recorded_tab = tabview.add("Recorded Voices")
        built_in_tab = tabview.add("Built-in Voices")

        list_height = max(min(popup_height - 130, 360), 220)
        self._build_recorded_voices_tab(recorded_tab, list_height)
        self._build_builtin_voices_tab(built_in_tab, list_height)

        # Schedule focus after grab_set() completes (it runs after content_builder returns).
        # This ensures the canvas receives MouseWheel events on macOS with external mice.
        canvases = getattr(self, "_voice_popup_list_canvases", None)
        if canvases:
            self.after(100, lambda: self._focus_first_alive_popup_canvas())

        # Overlay-level fallback: catch MouseWheel landing on the overlay background.
        overlay = getattr(self.popup_dialog, "overlay_frame", None)
        if overlay is not None:
            def overlay_scroll(event):
                active = getattr(self, "_active_voice_popup_list_canvas", None)
                if active is not None:
                    try:
                        if active.winfo_exists():
                            step = self._scroll_step_from_mousewheel_event(event)
                            if step != 0:
                                active.yview_scroll(step, "units")
                            return "break"
                    except Exception:
                        pass
                return None
            overlay.bind("<MouseWheel>", overlay_scroll, add="+")
            overlay.bind("<Button-4>", overlay_scroll, add="+")
            overlay.bind("<Button-5>", overlay_scroll, add="+")

    def _build_recorded_voices_tab(self, parent, list_height):
        list_frame = ctk.CTkScrollableFrame(parent, height=list_height)
        list_frame.pack(fill="both", expand=True, pady=(10, 0))
        list_frame.grid_columnconfigure(0, weight=1)

        def refresh_list():
            for widget in list_frame.winfo_children():
                widget.destroy()

            voices = self.voice_recorder.get_custom_voices()
            if not voices:
                ctk.CTkLabel(
                    list_frame,
                    text="No custom voices yet.\nUse Load File or Record to add voices.",
                    font=ctk.CTkFont(size=12),
                    justify="left",
                ).grid(row=0, column=0, padx=10, pady=20, sticky="w")
                return

            for idx, voice_name in enumerate(sorted(voices.keys())):
                row_frame = ctk.CTkFrame(list_frame, fg_color="transparent")
                row_frame.grid(row=idx, column=0, sticky="ew", pady=2)
                row_frame.grid_columnconfigure(0, weight=1)

                # Display a normalized name: use short display helper and show
                # a human-friendly language prefix when present.
                short_name = _short_display_name_from_voice_id(voice_name)
                voice_lang = None
                if "_" in voice_name:
                    prefix = voice_name.split("_", 1)[0]
                    if 1 < len(prefix) <= 3:
                        voice_lang = prefix

                if voice_lang:
                    lang_name = get_language_name(voice_lang)
                    display_text = f"{lang_name} — {short_name}"
                else:
                    display_text = short_name

                ctk.CTkLabel(
                    row_frame,
                    text=display_text,
                    font=ctk.CTkFont(size=12),
                    anchor="w",
                ).grid(row=0, column=0, padx=(4, 0), sticky="w")

                def make_delete(name):
                    def _delete():
                        if self.voice_recorder.delete_voice(name):
                            if name in self._custom_voices:
                                del self._custom_voices[name]
                            self._update_voice_list_with_custom()
                            refresh_list()

                    return _delete

                ctk.CTkButton(
                    row_frame,
                    text="Delete",
                    font=ctk.CTkFont(size=12),
                    width=70,
                    height=26,
                    fg_color=get_button_style("danger")["fg_color"],
                    hover_color=get_button_style("danger")["hover_color"],
                    text_color=get_button_style("danger")["text_color"],
                    command=make_delete(voice_name),
                ).grid(row=0, column=1, padx=(8, 4))

        self._bind_scrollable_frame_mousewheel(list_frame)

        refresh_list()

    def _build_builtin_voices_tab(self, parent, list_height):
        list_frame = ctk.CTkScrollableFrame(parent, height=list_height)
        list_frame.pack(fill="both", expand=True, pady=(10, 0))
        list_frame.grid_columnconfigure(0, weight=1)

        row_index = 0
        # Ensure custom voices are loaded
        try:
            if not hasattr(self, "_custom_voices"):
                self._load_custom_voices()
        except Exception:
            pass

        for section_title, voice_names in self._get_builtin_voice_sections():
            # If a section title is provided, render it; empty titles mean hide header
            if section_title:
                section_label = ctk.CTkLabel(
                    list_frame,
                    text=section_title,
                    font=ctk.CTkFont(size=12, weight="bold"),
                    anchor="w",
                )
                section_label.grid(row=row_index, column=0, padx=8, pady=(8, 4), sticky="w")
                row_index += 1

            for voice_name in voice_names:
                ctk.CTkLabel(
                    list_frame,
                    text=voice_name,
                    font=ctk.CTkFont(size=12),
                    anchor="w",
                ).grid(row=row_index, column=0, padx=20, pady=2, sticky="w")
                row_index += 1

        self._bind_scrollable_frame_mousewheel(list_frame)

    def _get_builtin_voice_sections(self):
        return get_builtin_voice_sections()