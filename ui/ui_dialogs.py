import os
import sys
import time
from tkinter import Canvas

import customtkinter as ctk
from customtkinter import CTkImage
import numpy as np
from PIL import Image

from config.app_paths import get_asset_dir
from utils.generation_stats import normalize_generation_stats
from ui.ui_button_theme import (
    POPUP_BUTTON_GAP,
    POPUP_BUTTON_HEIGHT,
    apply_button_style,
    get_button_colors,
    get_button_style,
)


POPUP_LOGO_SIZE = (200, 46)
_popup_logo_cache = {}


def _get_popup_logo_image(size=POPUP_LOGO_SIZE):
    """Return a cached popup logo image to avoid blocking work during popup open."""
    if size not in _popup_logo_cache:
        logo_path = os.path.join(get_asset_dir(), "png", "voxbuddy_logo.png")
        _popup_logo_cache[size] = CTkImage(Image.open(logo_path), size=size)
    return _popup_logo_cache[size]


def _get_popup_dimensions(parent):
    """Return parent dimensions and the matching popup size."""
    parent_width = parent.winfo_width()
    parent_height = parent.winfo_height()

    if parent_width < 100:
        parent_width = 1100
        parent_height = 900

    return parent_width, parent_height, int(parent_width * 0.85), int(parent_height * 0.75)


def _place_popup_card(popup_card, popup_width):
    """Keep the popup card centered after content changes."""
    popup_card.update_idletasks()
    popup_card.place(relx=0.5, rely=0.5, anchor="center")


def extract_waveform_levels(audio_data: np.ndarray, target_points: int):
    if audio_data is None or len(audio_data) == 0 or target_points <= 0:
        return []

    absolute_audio = np.abs(np.asarray(audio_data, dtype=np.float32))
    chunk_size = max(len(absolute_audio) // target_points, 1)
    levels = []
    for start_idx in range(0, len(absolute_audio), chunk_size):
        chunk = absolute_audio[start_idx:start_idx + chunk_size]
        if len(chunk) == 0:
            continue
        levels.append(float(np.max(chunk)))
        if len(levels) >= target_points:
            break
    return levels


def draw_waveform(canvas: Canvas, levels, progress: float = 0.0, line_color: str = "#4CAF50", playhead_color: str = "#FF9800", empty_text: str = "Waveform preview will appear here"):
    if canvas is None:
        return

    canvas.update_idletasks()
    width = max(canvas.winfo_width(), 320)
    height = max(canvas.winfo_height(), 80)
    center_y = height / 2

    canvas.delete("all")
    canvas.create_rectangle(0, 0, width, height, fill="#151515", outline="#151515")
    canvas.create_line(0, center_y, width, center_y, fill="#2A2A2A", width=1)

    levels = list(levels or [])
    if not levels:
        canvas.create_text(width / 2, center_y, text=empty_text, fill="#707070", font=("Helvetica", 11))
        return

    max_points = max(min(width // 4, 180), 60)
    if len(levels) > max_points:
        levels = levels[-max_points:]

    step_x = width / max(len(levels), 1)
    amplitude_scale = (height / 2) - 12
    for index, level in enumerate(levels):
        x = index * step_x + (step_x / 2)
        amplitude = max(2.0, min(level, 1.0) * amplitude_scale)
        canvas.create_line(x, center_y - amplitude, x, center_y + amplitude, fill=line_color, width=2)

    if playhead_color:
        clamped_progress = max(0.0, min(progress, 1.0))
        playhead_x = clamped_progress * width
        canvas.create_line(playhead_x, 0, playhead_x, height, fill=playhead_color, width=2)


class BaseOverlayDialog:
    """Common widget state management for in-app modal overlays."""

    def __init__(self, parent):
        self.parent = parent
        self._active_overlay = None

    def _activate_overlay(self, overlay_widget):
        self._active_overlay = overlay_widget
        try:
            overlay_widget.lift()
        except Exception:
            pass
        # Skip grab_set on macOS: Aqua Tk misroutes <MouseWheel> events
        # under a grab, breaking scroll in popup lists.  The full-screen
        # overlay frame already blocks interaction with underlying widgets.
        if sys.platform != "darwin":
            try:
                overlay_widget.grab_set()
            except Exception:
                pass

    def _deactivate_overlay(self):
        overlay_widget = self._active_overlay
        self._active_overlay = None
        if overlay_widget is None:
            return
        try:
            if overlay_widget.winfo_exists() and overlay_widget.grab_current() == overlay_widget:
                overlay_widget.grab_release()
        except Exception:
            pass


class PopupDialog(BaseOverlayDialog):
    """A reusable in-app modal popup overlay that matches app styling."""

    def __init__(self, parent):
        super().__init__(parent)
        self.overlay = None
        self.callback_result = None
        self._closing = False
        self.overlay_frame = None
        self.popup_card = None
        self.content_frame = None
        self.overlay_container = None
        self.overlay_canvas = None
        self.popup_logo_image = _get_popup_logo_image()
        self.popup_width = 0

    def show(
        self,
        title: str,
        message: str = "",
        buttons: list = None,
        width: int = 400,
        content_builder=None,
        content_expand: bool = True,
        fit_height_to_content: bool = False,
    ):
        self._closing = False
        buttons = buttons or []

        _, _, popup_width, popup_height = _get_popup_dimensions(self.parent)
        self.popup_width = popup_width

        from tkinter import Frame

        self.overlay_frame = Frame(self.parent, bg="#2d2d2d")
        self.overlay = self.overlay_frame

        logo_label = ctk.CTkLabel(self.overlay_frame, text="", image=self.popup_logo_image)
        logo_label.place(relx=0.02, rely=0.02, anchor="nw")

        self.overlay_container = None
        self.popup_card = ctk.CTkFrame(self.overlay_frame, corner_radius=25, border_width=0, fg_color="#3a3a3a")
        self.popup_card.place(relx=0.5, rely=0.5, anchor="center")

        title_label = ctk.CTkLabel(self.popup_card, text=title, font=ctk.CTkFont(size=22, weight="bold"))
        title_label.pack(pady=(20, 10), padx=30, anchor="w")

        separator = ctk.CTkFrame(self.popup_card, height=2, fg_color=("#555555", "#444444"))
        separator.pack(fill="x", padx=30, pady=(0, 15))

        if message:
            message_label = ctk.CTkLabel(
                self.popup_card,
                text=message,
                font=ctk.CTkFont(size=16),
                wraplength=popup_width - 120,
                justify="left",
            )
            message_label.pack(pady=(0, 20), padx=30, anchor="w")

        self.content_frame = None
        if content_builder:
            self.content_frame = ctk.CTkFrame(self.popup_card, fg_color="transparent")
            content_fill = "both" if content_expand else "x"
            self.content_frame.pack(padx=30, pady=(0, 20), fill=content_fill, expand=bool(content_expand))
            content_builder(self.content_frame, popup_width - 60, popup_height - 140)
        elif not fit_height_to_content:
            # Keep legacy spacing behavior unless explicitly asked to fit content height.
            self.content_frame = ctk.CTkFrame(self.popup_card, fg_color="transparent")
            content_fill = "both" if content_expand else "x"
            self.content_frame.pack(padx=30, pady=(0, 20), fill=content_fill, expand=bool(content_expand))

        if buttons:
            buttons_frame = ctk.CTkFrame(self.popup_card, fg_color="transparent")
            buttons_frame.pack(pady=(0, 20), padx=30, fill="x")
            buttons_frame.grid_columnconfigure(tuple(range(len(buttons))), weight=1)

            for idx, button in enumerate(buttons):
                if len(button) == 3:
                    btn_text, btn_callback, btn_variant = button
                else:
                    btn_text, btn_callback = button
                    btn_variant = None

                btn_color, hover_color = self._get_button_colors(idx, len(buttons), btn_variant, btn_callback, btn_text)

                btn = ctk.CTkButton(
                    buttons_frame,
                    text=btn_text,
                    font=ctk.CTkFont(size=16, weight="bold"),
                    width=150,
                    height=POPUP_BUTTON_HEIGHT,
                    fg_color=btn_color,
                    hover_color=hover_color,
                    corner_radius=10,
                    command=lambda cb=btn_callback: self._handle_button(cb),
                )
                btn.grid(row=0, column=idx, padx=POPUP_BUTTON_GAP, sticky="ew")

        self.overlay_frame.update_idletasks()
        self.overlay_frame.place(relx=0, rely=0, relwidth=1.0, relheight=1.0)
        self._activate_overlay(self.overlay_frame)
        self.parent.update_idletasks()
        return self.callback_result

    def _get_button_colors(self, index, total_buttons, variant, callback, button_text):
        if isinstance(button_text, str) and button_text.strip().lower() == "close":
            return get_button_colors("close")
        if variant is not None:
            return get_button_colors(variant)
        if total_buttons == 1 and callback is None:
            return get_button_colors("close")
        if index == 0:
            return get_button_colors("primary")
        return get_button_colors("danger")

    def close(self):
        self._closing = True
        self._deactivate_overlay()

        if self.overlay_container:
            try:
                self.overlay_container.destroy()
            except Exception:
                pass
            self.overlay_container = None

        if self.overlay:
            try:
                self.overlay.destroy()
            except Exception:
                pass
            self.overlay = None
        self.overlay_canvas = None

    def _handle_button(self, callback):
        self.close()
        if callback:
            self.parent.after(0, callback)


class GenerationPopup(BaseOverlayDialog):
    """A popup overlay for showing generation progress and stats."""

    def __init__(self, parent):
        super().__init__(parent)
        self.title_label = None
        self.overlay_frame = None
        self.popup_card = None
        self.progress_bar = None
        self.progress_frame = None
        self.status_label = None
        self.waveform_frame = None
        self.waveform_title_label = None
        self.waveform_canvas = None
        self.details_frame = None
        self.details_wraplength = 0
        self.close_button = None
        self._closing = False
        self.popup_logo_image = _get_popup_logo_image()
        self.popup_width = 0

    def _get_details_columns(self) -> int:
        return 4

    def _add_section_header(self, title: str):
        header = ctk.CTkLabel(
            self.details_frame,
            text=title,
            font=ctk.CTkFont(size=15, weight="bold"),
            justify="left",
            anchor="w",
            text_color="#B8D4FF",
        )
        header.pack(fill="x", anchor="w", pady=(4, 4))

    def _add_metric_grid(self, items):
        columns = self._get_details_columns()
        grid_frame = ctk.CTkFrame(self.details_frame, fg_color="transparent")
        grid_frame.pack(fill="x", anchor="w", pady=(0, 2))

        for column_index in range(columns):
            grid_frame.grid_columnconfigure(column_index, weight=1)

        card_wrap = max((self.details_wraplength // max(columns, 1)) - 24, 160)
        for index, (title, value) in enumerate(items):
            row = index // columns
            column = index % columns
            metric_card = ctk.CTkFrame(grid_frame, fg_color="#303030")
            metric_card.grid(row=row, column=column, padx=4, pady=4, sticky="ew")

            ctk.CTkLabel(
                metric_card,
                text=title,
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color="#B0B0B0",
                justify="left",
                anchor="w",
            ).pack(anchor="w", padx=8, pady=(6, 0))

            ctk.CTkLabel(
                metric_card,
                text=value,
                font=ctk.CTkFont(size=13, weight="bold"),
                justify="left",
                anchor="w",
                wraplength=card_wrap,
            ).pack(anchor="w", padx=8, pady=(1, 6))

    def _render_details(self, stats: dict = None):
        for child in self.details_frame.winfo_children():
            child.destroy()

        if not stats:
            self._add_metric_grid(
                [
                    ("Model", self.model_name),
                    ("Voice", self.voice_name),
                    ("Words", str(self.word_count)),
                    ("Chunks", str(self.chunk_count)),
                ]
            )
            return

        stats = normalize_generation_stats(stats)
        prompt_tokens = stats.get("prompt_tokens")
        prompt_rate = stats.get("prompt_tokens_per_sec")
        if prompt_tokens is None:
            prompt_text = "n/a"
        else:
            prompt_text = f"{prompt_tokens} tokens"
            if prompt_rate is not None:
                prompt_text = f"{prompt_text}, {prompt_rate:.1f} tokens/sec"
        generation_rate = stats.get("generation_samples_per_sec")
        real_time_factor = stats.get("real_time_factor")
        processing_time = stats.get("processing_time_seconds")
        peak_memory_gb = stats.get("peak_memory_gb")

        self._add_metric_grid(
            [
                ("Model", self.model_name),
                ("Voice", self.voice_name),
                ("Words", str(self.word_count)),
                ("Chunks", str(self.chunk_count)),
                ("File", stats["filename"]),
                ("Duration", stats["audio_duration_display"]),
                ("Audio", f"{stats['generated_samples']} @ {stats['sample_rate']} Hz"),
                ("Tokens", prompt_text),
                ("Generation", f"{generation_rate:.1f} samples/sec" if generation_rate is not None else "n/a"),
                ("Real-time", f"{real_time_factor:.2f}x" if real_time_factor is not None else "n/a"),
                ("Processing", f"{processing_time:.2f}s" if processing_time is not None else "n/a"),
                ("Peak", f"{peak_memory_gb:.2f} GB" if peak_memory_gb is not None else "n/a"),
            ]
        )

    def _render_completion_waveform(self, waveform_levels=None):
        if self.waveform_canvas is None:
            return

        if self.waveform_frame is not None and self.details_frame is not None and not self.waveform_frame.winfo_manager():
            self.waveform_frame.pack(fill="x", padx=30, pady=(0, 14), before=self.details_frame)

        draw_waveform(
            self.waveform_canvas,
            levels=waveform_levels or [],
            progress=0.0,
            line_color="#4CAF50",
            playhead_color=None,
            empty_text="Waveform preview unavailable",
        )

    def show(self, model_name: str, voice_name: str, word_count: int, chunk_count: int):
        self._closing = False
        self.model_name = model_name
        self.voice_name = voice_name
        self.word_count = word_count
        self.chunk_count = chunk_count

        _, _, popup_width, popup_height = _get_popup_dimensions(self.parent)
        self.popup_width = popup_width

        from tkinter import Frame

        self.overlay_frame = Frame(self.parent, bg="#2d2d2d")

        logo_label = ctk.CTkLabel(self.overlay_frame, text="", image=self.popup_logo_image)
        logo_label.place(relx=0.02, rely=0.02, anchor="nw")

        self.popup_card = ctk.CTkFrame(self.overlay_frame, corner_radius=25, border_width=0, fg_color="#3a3a3a")
        self.popup_card.place(relx=0.5, rely=0.5, anchor="center")

        self.title_label = ctk.CTkLabel(self.popup_card, text="Generating Audio", font=ctk.CTkFont(size=22, weight="bold"))
        self.title_label.pack(pady=(20, 10), padx=30, anchor="w")

        separator = ctk.CTkFrame(self.popup_card, height=2, fg_color=("#555555", "#444444"))
        separator.pack(fill="x", padx=30, pady=(0, 15))

        self.waveform_frame = ctk.CTkFrame(self.popup_card)
        self.waveform_frame.grid_columnconfigure(0, weight=1)
        self.waveform_frame.grid_columnconfigure(1, weight=0)

        self.waveform_title_label = ctk.CTkLabel(
            self.waveform_frame,
            text="Generated waveform",
            font=ctk.CTkFont(size=13, weight="bold"),
            justify="left",
            anchor="w",
        )
        self.waveform_title_label.grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        self.waveform_canvas = Canvas(
            self.waveform_frame,
            height=112,
            bg="#151515",
            highlightthickness=1,
            highlightbackground="#404040",
            relief="flat",
        )
        self.waveform_canvas.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="ew")

        self.details_wraplength = popup_width - 120
        self.details_frame = ctk.CTkFrame(self.popup_card, fg_color="transparent")
        self.details_frame.pack(anchor="w", pady=(0, 16), padx=30, fill="x")
        self._render_details()

        # The waveform panel is only shown after generation completes.
        self.waveform_frame.pack_forget()

        self.progress_frame = ctk.CTkFrame(self.popup_card, fg_color="transparent")
        self.progress_frame.pack(pady=(0, 15), padx=30, fill="x")

        self.status_label = ctk.CTkLabel(self.progress_frame, text="Preparing generation...", font=ctk.CTkFont(size=14), justify="left", anchor="w")
        self.status_label.pack(pady=(0, 8), fill="x")

        self.progress_bar = ctk.CTkProgressBar(self.progress_frame, width=popup_width - 120, height=20)
        self.progress_bar.pack(pady=5, fill="x")
        self.progress_bar.set(0)

        self.close_button = ctk.CTkButton(
            self.popup_card,
            text="Close",
            font=ctk.CTkFont(size=16, weight="bold"),
            width=150,
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("close", disabled=True)["fg_color"],
            hover_color=get_button_style("close", disabled=True)["hover_color"],
            text_color=get_button_style("close", disabled=True)["text_color"],
            state="disabled",
            command=self.close,
        )
        self.close_button.pack(pady=(0, 20), padx=30)

        self.overlay_frame.update_idletasks()
        self.overlay_frame.place(relx=0, rely=0, relwidth=1.0, relheight=1.0)
        self._activate_overlay(self.overlay_frame)
        self.parent.update_idletasks()

    def update_progress(self, value: float, status: str = None):
        if self._closing:
            return
        try:
            self.progress_bar.set(value)
            if status and self.status_label is not None:
                self.status_label.configure(text=status)
            self.parent.update_idletasks()
        except Exception:
            pass

    def show_stats(self, stats: dict, text: str = "", waveform_levels=None):
        if self._closing:
            return
        try:
            self._render_details(stats=stats)
            self._render_completion_waveform(waveform_levels=waveform_levels)
            if self.title_label is not None:
                self.title_label.configure(text="Generation Complete")
            if self.status_label is not None:
                self.status_label.configure(text="")

            apply_button_style(self.close_button, "close", disabled=False)
            self.progress_bar.set(1.0)
            if self.progress_frame is not None and self.progress_frame.winfo_manager():
                self.progress_frame.pack_forget()

            if self.popup_card is not None:
                _place_popup_card(self.popup_card, self.popup_width)
            self.parent.update_idletasks()
        except Exception as error:
            print(f"Error showing stats: {error}")

    def show_error(self, message: str):
        if self._closing:
            return
        try:
            self._render_details()
            if self.waveform_frame is not None and self.waveform_frame.winfo_manager():
                self.waveform_frame.pack_forget()
            if self.title_label is not None:
                self.title_label.configure(text="Generation Failed")
            if self.status_label is not None:
                self.status_label.configure(text=message)

            if self.close_button is not None:
                apply_button_style(self.close_button, "close", disabled=False)

            if self.progress_bar is not None:
                self.progress_bar.set(0)

            if self.popup_card is not None:
                _place_popup_card(self.popup_card, self.popup_width)
            self.parent.update_idletasks()
        except Exception as error:
            print(f"Error showing generation failure: {error}")

    def close(self):
        self._closing = True
        self._deactivate_overlay()

        if self.overlay_frame:
            try:
                self.overlay_frame.destroy()
            except Exception:
                pass
            self.overlay_frame = None

        self.title_label = None
        self.popup_card = None
        self.progress_bar = None
        self.progress_frame = None
        self.status_label = None
        self.waveform_frame = None
        self.waveform_title_label = None
        self.waveform_canvas = None
        self.details_frame = None
        self.close_button = None


class PlaybackPopup(BaseOverlayDialog):
    """Persistent popup for playback controls and waveform preview."""

    def __init__(self, parent):
        super().__init__(parent)
        self.overlay_frame = None
        self.popup_card = None
        self.title_label = None
        self.waveform_panel = None
        self.waveform_canvas = None
        self.time_label = None
        self.play_pause_button = None
        self.stop_button = None
        self.close_button = None
        self.popup_logo_image = _get_popup_logo_image()
        self.popup_width = 0
        self._closing = False
        self._on_play_pause = None
        self._on_stop = None
        self._on_close = None
        self._state = {
            "phase": "idle",
            "progress": 0.0,
            "elapsed": 0.0,
            "duration": 0.0,
            "levels": [],
            "title": "Play Audio",
            "last_update": None,
        }

    def is_open(self):
        return self.overlay_frame is not None

    def show(self, title: str, levels=None, duration: float = 0.0, on_play_pause=None, on_stop=None, on_close=None):
        self._closing = False
        self._on_play_pause = on_play_pause
        self._on_stop = on_stop
        self._on_close = on_close

        if self.is_open():
            self._state.update(
                {
                    "duration": max(float(duration or 0.0), 0.0),
                    "levels": list(levels or []),
                    "title": title,
                    "last_update": time.time(),
                }
            )
            self._refresh_display()
            return

        self._state.update(
            {
                "phase": "idle",
                "progress": 0.0,
                "elapsed": 0.0,
                "duration": max(float(duration or 0.0), 0.0),
                "levels": list(levels or []),
                "title": title,
                "last_update": time.time(),
            }
        )

        _, _, popup_width, _ = _get_popup_dimensions(self.parent)
        self.popup_width = popup_width

        from tkinter import Frame

        self.overlay_frame = Frame(self.parent, bg="#2d2d2d")

        logo_label = ctk.CTkLabel(self.overlay_frame, text="", image=self.popup_logo_image)
        logo_label.place(relx=0.02, rely=0.02, anchor="nw")

        self.popup_card = ctk.CTkFrame(self.overlay_frame, corner_radius=25, border_width=0, fg_color="#3a3a3a")
        self.popup_card.place(relx=0.5, rely=0.5, anchor="center")

        self.title_label = ctk.CTkLabel(self.popup_card, text=title, font=ctk.CTkFont(size=22, weight="bold"))
        self.title_label.pack(pady=(20, 10), padx=30, anchor="w")

        separator = ctk.CTkFrame(self.popup_card, height=2, fg_color=("#555555", "#444444"))
        separator.pack(fill="x", padx=30, pady=(0, 15))

        self.waveform_panel = ctk.CTkFrame(self.popup_card, fg_color="#303030")
        self.waveform_panel.pack(fill="x", padx=30, pady=(0, 12))

        self.waveform_canvas = Canvas(
            self.waveform_panel,
            height=128,
            bg="#151515",
            highlightthickness=1,
            highlightbackground="#404040",
            relief="flat",
        )
        self.waveform_canvas.pack(fill="x", padx=12, pady=(10, 8))

        self.time_label = ctk.CTkLabel(
            self.waveform_panel,
            text="00.0s / 00.0s",
            font=ctk.CTkFont(size=13),
            justify="left",
            anchor="w",
        )
        self.time_label.pack(fill="x", padx=12, pady=(0, 10))

        buttons_frame = ctk.CTkFrame(self.popup_card, fg_color="transparent")
        buttons_frame.pack(fill="x", padx=30, pady=(0, 20))
        buttons_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self.play_pause_button = ctk.CTkButton(
            buttons_frame,
            text="Play",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("primary")["fg_color"],
            hover_color=get_button_style("primary")["hover_color"],
            text_color=get_button_style("primary")["text_color"],
            command=self._handle_play_pause,
        )
        self.play_pause_button.grid(row=0, column=0, padx=POPUP_BUTTON_GAP, sticky="ew")

        self.stop_button = ctk.CTkButton(
            buttons_frame,
            text="Stop",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("danger")["fg_color"],
            hover_color=get_button_style("danger")["hover_color"],
            text_color=get_button_style("danger")["text_color"],
            command=self._handle_stop,
        )
        self.stop_button.grid(row=0, column=1, padx=POPUP_BUTTON_GAP, sticky="ew")

        self.close_button = ctk.CTkButton(
            buttons_frame,
            text="Close",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=POPUP_BUTTON_HEIGHT,
            fg_color=get_button_style("close")["fg_color"],
            hover_color=get_button_style("close")["hover_color"],
            text_color=get_button_style("close")["text_color"],
            command=self._handle_close,
        )
        self.close_button.grid(row=0, column=2, padx=POPUP_BUTTON_GAP, sticky="ew")

        self.overlay_frame.update_idletasks()
        self.overlay_frame.place(relx=0, rely=0, relwidth=1.0, relheight=1.0)
        self._activate_overlay(self.overlay_frame)
        self._refresh_display()
        self.parent.update_idletasks()

    def update_waveform(self, levels=None, duration: float = None):
        if levels is not None:
            self._state["levels"] = list(levels)
        if duration is not None:
            self._state["duration"] = max(float(duration or 0.0), 0.0)
        self._refresh_display()

    def update_playback(self, phase: str = None, progress: float = None, elapsed: float = None):
        if phase is not None:
            self._state["phase"] = phase
        if progress is not None:
            self._state["progress"] = max(0.0, min(float(progress), 1.0))
        if elapsed is not None:
            self._state["elapsed"] = max(float(elapsed), 0.0)
        self._state["last_update"] = time.time()
        self._refresh_display()

    def close(self):
        self._closing = True
        self._deactivate_overlay()

        if self.overlay_frame:
            try:
                self.overlay_frame.destroy()
            except Exception:
                pass

        self.overlay_frame = None
        self.popup_card = None
        self.title_label = None
        self.waveform_panel = None
        self.waveform_canvas = None
        self.time_label = None
        self.play_pause_button = None
        self.stop_button = None
        self.close_button = None

    def _refresh_display(self):
        if self._closing:
            return

        if self.title_label is not None:
            self.title_label.configure(text=self._state["title"])
        if self.time_label is not None:
            self.time_label.configure(text=self._format_time_text())
        if self.waveform_canvas is not None:
            draw_waveform(
                self.waveform_canvas,
                self._state["levels"],
                progress=self._state["progress"],
                line_color="#4CAF50",
                playhead_color="#FF9800",
            )
        self._refresh_buttons()
        if self.popup_card is not None:
            _place_popup_card(self.popup_card, self.popup_width)

    def _refresh_buttons(self):
        if self.play_pause_button is None or self.stop_button is None:
            return

        phase = self._state["phase"]
        if phase == "playing":
            apply_button_style(self.play_pause_button, "playback", text="Pause")
            apply_button_style(self.stop_button, "danger", disabled=False)
        elif phase == "paused":
            apply_button_style(self.play_pause_button, "primary", text="Resume")
            apply_button_style(self.stop_button, "danger", disabled=False)
        else:
            apply_button_style(self.play_pause_button, "primary", text="Play")
            stop_state = "disabled" if self._state["progress"] <= 0.0 else "normal"
            apply_button_style(self.stop_button, "danger", disabled=(stop_state == "disabled"))

    def _format_time_text(self):
        elapsed = min(self._state["elapsed"], self._state["duration"] or self._state["elapsed"])
        duration = self._state["duration"]
        return f"{elapsed:04.1f}s / {duration:04.1f}s"

    def _handle_play_pause(self):
        if self._on_play_pause is not None:
            self._on_play_pause()

    def _handle_stop(self):
        if self._on_stop is not None:
            self._on_stop()

    def _handle_close(self):
        if self._on_close is not None:
            self._on_close()
        else:
            self.close()