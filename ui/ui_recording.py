import os
import threading
import time
from tkinter import Canvas

import customtkinter as ctk
import numpy as np

from config.app_config import DEFAULT_TEXTS
from engines.mlx_chatterbox_engine import MLXChatterboxGenerator as ChatterboxGenerator
from ui.ui_button_theme import POPUP_BUTTON_GAP, POPUP_BUTTON_HEIGHT, apply_button_style, get_button_style
from ui.ui_dialogs import draw_waveform, extract_waveform_levels
from audio.voice_recorder import VoiceRecorder


class RecordingMixin:
    def _record_voice(self):
        self._cleanup_recording_popup_state(close_popup=False)

        recording_languages = [(name, code) for name, code in ChatterboxGenerator.LANGUAGES if code in DEFAULT_TEXTS]
        display_to_code = {name: code for name, code in recording_languages}
        code_to_display = {code: name for name, code in recording_languages}
        current_display = self.language_var.get() if hasattr(self, "language_var") else "English"
        current_code = self._display_to_language.get(current_display, "en") if hasattr(self, "_display_to_language") else "en"
        popup_display = code_to_display.get(current_code, recording_languages[0][0])

        self._recording_popup_state = {
            "phase": "idle",
            "languages": recording_languages,
            "display_to_code": display_to_code,
            "language_var": ctk.StringVar(value=popup_display),
            "voice_name_var": ctk.StringVar(),
            "sample_rate": VoiceRecorder.TARGET_SAMPLE_RATE,
            "audio_data": None,
            "analysis": None,
            "elapsed_seconds": 0.0,
            "recording_started_at": None,
            "stop_event": None,
            "thread": None,
            "levels": [],
            "review_levels": [],
        }
        self._recording_popup_widgets = {}

        self.popup_dialog.show(
            title="Record Voice",
            message="Name the voice, choose the language, and record up to 10 seconds.",
            content_builder=self._build_record_voice_content,
        )

    def _build_record_voice_content(self, parent, popup_width, popup_height):
        state = self._recording_popup_state
        if state is None:
            return

        widgets = self._recording_popup_widgets

        header_frame = ctk.CTkFrame(parent, fg_color="transparent")
        header_frame.pack(fill="x", pady=(0, 12))
        header_frame.grid_columnconfigure((0, 1), weight=1)

        name_frame = ctk.CTkFrame(header_frame)
        name_frame.grid(row=0, column=0, padx=(0, 10), sticky="nsew")
        name_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(name_frame, text="Voice Name", font=ctk.CTkFont(size=13, weight="bold")).grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        name_entry = ctk.CTkEntry(
            name_frame,
            textvariable=state["voice_name_var"],
            placeholder_text="e.g. Warm Narrator",
            height=36,
        )
        name_entry.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="ew")
        widgets["name_entry"] = name_entry

        language_frame = ctk.CTkFrame(header_frame)
        language_frame.grid(row=0, column=1, sticky="nsew")
        language_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(language_frame, text="Reading Language", font=ctk.CTkFont(size=13, weight="bold")).grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        language_dropdown = ctk.CTkOptionMenu(
            language_frame,
            variable=state["language_var"],
            values=[name for name, _code in state["languages"]],
            command=self._on_recording_language_change,
            height=36,
        )
        language_dropdown.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="ew")
        widgets["language_dropdown"] = language_dropdown

        script_frame = ctk.CTkFrame(parent)
        script_frame.pack(fill="both", expand=True, pady=(0, 12))
        script_frame.grid_columnconfigure(0, weight=1)
        widgets["script_frame"] = script_frame

        ctk.CTkLabel(script_frame, text="Read-Aloud Script", font=ctk.CTkFont(size=13, weight="bold")).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        script_text = ctk.CTkTextbox(script_frame, height=max(int(popup_height * 0.18), 120))
        script_text.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="nsew")
        widgets["script_text"] = script_text

        report_frame = ctk.CTkFrame(parent)
        report_frame.pack(fill="x", pady=(0, 12))
        report_frame.grid_columnconfigure((0, 1, 2), weight=1)
        widgets["report_frame"] = report_frame

        ctk.CTkLabel(report_frame, text="Recording Report", font=ctk.CTkFont(size=13, weight="bold")).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        metric_labels = {}
        for idx, (label_text, key) in enumerate((("Duration", "duration"), ("Loudness", "loudness"), ("Peak", "peak"))):
            metric_card = ctk.CTkFrame(report_frame, fg_color="#303030")
            metric_card.grid(row=1, column=idx, padx=12, pady=(0, 10), sticky="ew")

            ctk.CTkLabel(metric_card, text=label_text, font=ctk.CTkFont(size=11, weight="bold"), text_color="#B0B0B0").pack(anchor="w", padx=10, pady=(8, 0))
            value_label = ctk.CTkLabel(metric_card, text="--", font=ctk.CTkFont(size=15, weight="bold"))
            value_label.pack(anchor="w", padx=10, pady=(2, 8))
            metric_labels[key] = value_label
        widgets["metric_labels"] = metric_labels

        monitor_frame = ctk.CTkFrame(parent)
        monitor_frame.pack(fill="x", pady=(0, 12))
        monitor_frame.grid_columnconfigure(0, weight=1)
        monitor_frame.grid_columnconfigure(1, weight=0)

        waveform_title_label = ctk.CTkLabel(monitor_frame, text="Microphone Activity", font=ctk.CTkFont(size=13, weight="bold"))
        waveform_title_label.grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")
        widgets["waveform_title_label"] = waveform_title_label

        timer_label = ctk.CTkLabel(monitor_frame, text="00.0s / 10.0s", font=ctk.CTkFont(size=13, weight="bold"), text_color="#C7D2FE")
        timer_label.grid(row=0, column=1, padx=12, pady=(10, 6), sticky="e")
        widgets["timer_label"] = timer_label

        waveform_canvas = Canvas(monitor_frame, height=128, bg="#151515", highlightthickness=1, highlightbackground="#404040", relief="flat")
        waveform_canvas.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="ew")
        widgets["waveform_canvas"] = waveform_canvas

        actions_frame = ctk.CTkFrame(parent, fg_color="transparent")
        actions_frame.pack(fill="x")
        actions_frame.grid_columnconfigure((0, 1, 2, 3, 4), weight=1)

        start_button = ctk.CTkButton(
            actions_frame,
            text="Start Recording",
            fg_color=get_button_style("primary")["fg_color"],
            hover_color=get_button_style("primary")["hover_color"],
            text_color=get_button_style("primary")["text_color"],
            height=POPUP_BUTTON_HEIGHT,
            command=self._start_recording_from_popup,
        )
        start_button.grid(row=0, column=0, padx=POPUP_BUTTON_GAP, sticky="ew")
        widgets["start_button"] = start_button

        stop_button = ctk.CTkButton(
            actions_frame,
            text="Stop",
            fg_color=get_button_style("danger")["fg_color"],
            hover_color=get_button_style("danger")["hover_color"],
            text_color=get_button_style("danger")["text_color"],
            height=POPUP_BUTTON_HEIGHT,
            command=self._stop_recording_from_popup,
        )
        stop_button.grid(row=0, column=1, padx=POPUP_BUTTON_GAP, sticky="ew")
        widgets["stop_button"] = stop_button

        retry_button = ctk.CTkButton(
            actions_frame,
            text="Retry",
            fg_color=get_button_style("accent")["fg_color"],
            hover_color=get_button_style("accent")["hover_color"],
            text_color=get_button_style("accent")["text_color"],
            height=POPUP_BUTTON_HEIGHT,
            command=self._retry_recording_popup,
        )
        retry_button.grid(row=0, column=2, padx=POPUP_BUTTON_GAP, sticky="ew")
        widgets["retry_button"] = retry_button

        save_button = ctk.CTkButton(
            actions_frame,
            text="Save Voice",
            fg_color=get_button_style("success")["fg_color"],
            hover_color=get_button_style("success")["hover_color"],
            text_color=get_button_style("success")["text_color"],
            height=POPUP_BUTTON_HEIGHT,
            command=self._save_recording_from_popup,
        )
        save_button.grid(row=0, column=3, padx=POPUP_BUTTON_GAP, sticky="ew")
        widgets["save_button"] = save_button

        cancel_button = ctk.CTkButton(
            actions_frame,
            text="Close",
            fg_color=get_button_style("close")["fg_color"],
            hover_color=get_button_style("close")["hover_color"],
            text_color=get_button_style("close")["text_color"],
            height=POPUP_BUTTON_HEIGHT,
            command=self._cancel_record_voice_popup,
        )
        cancel_button.grid(row=0, column=4, padx=POPUP_BUTTON_GAP, sticky="ew")
        widgets["cancel_button"] = cancel_button

        self._set_recording_script_text(state["display_to_code"][state["language_var"].get()])
        self._set_recording_popup_phase("idle")
        self._update_recording_report(None)
        self.after(0, self._schedule_recording_visual_update)

    def _on_recording_language_change(self, selection):
        state = self._recording_popup_state
        if state is None:
            return

        lang_code = state["display_to_code"].get(selection, "en")
        self._set_recording_script_text(lang_code)

    def _set_recording_script_text(self, lang_code: str):
        script_text = self._recording_popup_widgets.get("script_text")
        if script_text is None:
            return

        script_text.configure(state="normal")
        script_text.delete("1.0", "end")
        script_text.insert("1.0", DEFAULT_TEXTS.get(lang_code, DEFAULT_TEXTS["en"]))
        script_text.configure(state="disabled")

    def _set_recording_popup_phase(self, phase: str, status_message: str = None):
        state = self._recording_popup_state
        if state is None:
            return

        state["phase"] = phase
        widgets = self._recording_popup_widgets
        analysis = state.get("analysis") or {}
        has_valid_audio = bool(analysis.get("is_valid"))

        start_button = widgets.get("start_button")
        stop_button = widgets.get("stop_button")
        retry_button = widgets.get("retry_button")
        save_button = widgets.get("save_button")
        name_entry = widgets.get("name_entry")
        language_dropdown = widgets.get("language_dropdown")
        script_frame = widgets.get("script_frame")
        report_frame = widgets.get("report_frame")
        waveform_title_label = widgets.get("waveform_title_label")
        timer_label = widgets.get("timer_label")

        if start_button:
            apply_button_style(start_button, "primary", disabled=(phase != "idle"))
        if stop_button:
            apply_button_style(stop_button, "danger", disabled=(phase != "recording"))
        if retry_button:
            apply_button_style(retry_button, "accent", disabled=(phase != "review"))
        if save_button:
            apply_button_style(save_button, "success", disabled=not (phase == "review" and state.get("audio_data") is not None))
        if name_entry:
            name_entry.configure(state="disabled" if phase == "recording" else "normal")
        if language_dropdown:
            language_dropdown.configure(state="disabled" if phase == "recording" else "normal")

        if waveform_title_label:
            waveform_title_label.configure(text="Recorded waveform" if phase == "review" else "Microphone Activity")
        if timer_label and phase == "review":
            timer_label.configure(text=f"{state.get('elapsed_seconds', 0.0):04.1f}s")

        if script_frame and report_frame:
            if phase == "review":
                if script_frame.winfo_manager():
                    script_frame.pack_forget()
                if not report_frame.winfo_manager():
                    report_frame.pack(fill="x", pady=(0, 12), before=self._recording_popup_widgets.get("waveform_canvas").master)
            else:
                if report_frame.winfo_manager():
                    report_frame.pack_forget()
                if not script_frame.winfo_manager():
                    script_frame.pack(fill="both", expand=True, pady=(0, 12), before=self._recording_popup_widgets.get("waveform_canvas").master)

        if status_message:
            self._update_status(status_message)

    def _start_recording_from_popup(self):
        state = self._recording_popup_state
        if state is None or state.get("phase") == "recording":
            return

        state["audio_data"] = None
        state["analysis"] = None
        state["elapsed_seconds"] = 0.0
        state["recording_started_at"] = time.time()
        state["stop_event"] = threading.Event()
        state["review_levels"] = []

        with self._recording_audio_lock:
            state["levels"] = []

        self._update_recording_report(None)
        self._set_recording_popup_phase("recording", "Recording... Speak naturally and press Stop when you are done, or wait for the 10 second limit.")
        self._update_status("Recording voice sample...")

        thread = threading.Thread(target=self._record_voice_thread, args=(state["stop_event"],), daemon=True)
        state["thread"] = thread
        thread.start()

    def _stop_recording_from_popup(self):
        state = self._recording_popup_state
        if state is None or state.get("phase") != "recording":
            return

        stop_event = state.get("stop_event")
        if stop_event is not None:
            stop_event.set()

        self._set_recording_popup_phase("recording", "Stopping recording and preparing the quality report...")

    def _record_voice_thread(self, stop_event):
        try:
            import pyaudio

            chunk_size = 1024
            audio_format = pyaudio.paInt16
            channels = 1
            rate = VoiceRecorder.TARGET_SAMPLE_RATE
            record_seconds = 10

            pyaudio_instance = pyaudio.PyAudio()
            stream = pyaudio_instance.open(format=audio_format, channels=channels, rate=rate, input=True, frames_per_buffer=chunk_size)

            frames = []
            max_chunks = int(rate / chunk_size * record_seconds)

            for _idx in range(max_chunks):
                if stop_event.is_set():
                    break

                data = stream.read(chunk_size, exception_on_overflow=False)
                frames.append(data)

                chunk_audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32767.0
                level = float(np.sqrt(np.mean(chunk_audio ** 2)))
                level = max(0.0, min(level * 4.5, 1.0))

                with self._recording_audio_lock:
                    state = self._recording_popup_state
                    if state is None:
                        break
                    state["levels"].append(level)
                    state["levels"] = state["levels"][-180:]

            stream.stop_stream()
            stream.close()
            pyaudio_instance.terminate()

            audio_buffer = b"".join(frames)
            audio_int16 = np.frombuffer(audio_buffer, dtype=np.int16)
            audio_float = audio_int16.astype(np.float32) / 32767.0
            self.after(0, lambda audio_float=audio_float, rate=rate: self._finish_recording_popup(audio_float, rate))

        except ImportError:
            self.after(0, lambda: self._handle_recording_popup_error("PyAudio is not installed."))
        except Exception as exc:
            self.after(0, lambda exc=exc: self._handle_recording_popup_error(f"Error recording voice: {str(exc)}"))

    def _finish_recording_popup(self, audio_data, sample_rate):
        state = self._recording_popup_state
        if state is None:
            return

        state["thread"] = None
        state["stop_event"] = None
        state["recording_started_at"] = None
        state["audio_data"] = audio_data
        state["sample_rate"] = sample_rate
        state["analysis"] = self.voice_recorder.analyze_audio(audio_data, sample_rate)
        state["elapsed_seconds"] = state["analysis"]["duration_seconds"]
        state["review_levels"] = extract_waveform_levels(audio_data, 180)

        if state["analysis"]["is_valid"]:
            self._update_status("Recording complete. Review and save your voice sample.")
        else:
            popup_status = state["analysis"]["validation_message"]
            self._update_status(f"Recording needs another take: {popup_status}")

        self._set_recording_popup_phase("review", None)
        self._update_recording_report(state["analysis"])

    def _handle_recording_popup_error(self, message: str):
        state = self._recording_popup_state
        if state is None:
            return

        state["thread"] = None
        state["stop_event"] = None
        state["recording_started_at"] = None
        self._set_recording_popup_phase("idle", message)
        self._update_status(message)

    def _retry_recording_popup(self):
        state = self._recording_popup_state
        if state is None or state.get("phase") == "recording":
            return

        state["audio_data"] = None
        state["analysis"] = None
        state["elapsed_seconds"] = 0.0
        state["review_levels"] = []
        with self._recording_audio_lock:
            state["levels"] = []

        self._update_recording_report(None)
        self._update_status("Starting another recording...")
        self._start_recording_from_popup()

    def _save_recording_from_popup(self):
        state = self._recording_popup_state
        if state is None:
            return

        voice_name = state["voice_name_var"].get().strip()
        if not voice_name:
            return

        analysis = state.get("analysis")
        audio_data = state.get("audio_data")
        sample_rate = state.get("sample_rate", VoiceRecorder.TARGET_SAMPLE_RATE)

        if audio_data is None:
            return

        # Determine selected language code for this custom voice (if any)
        selected_lang = None
        try:
            selected_lang = state["display_to_code"].get(state["language_var"].get())
        except Exception:
            selected_lang = None

        if selected_lang and not voice_name.startswith(selected_lang + "_"):
            voice_name = selected_lang + "_" + voice_name

        saved_path = self.voice_recorder.save_voice(audio_data, sample_rate, voice_name, language=selected_lang)
        if saved_path:
            # Reload custom voices and update UI so metadata is picked up
            try:
                self._load_custom_voices()
            except Exception:
                # Fallback: update simple mapping for backward compatibility
                saved_name = os.path.splitext(os.path.basename(saved_path))[0]
                self._custom_voices[saved_name] = saved_path
                self._update_voice_list_with_custom()

            saved_name = os.path.splitext(os.path.basename(saved_path))[0]
            self._update_status(f"Voice saved: {saved_name}")
            self._cleanup_recording_popup_state(close_popup=True)
        else:
            self._update_status("Error: Failed to save voice")

    def _cancel_record_voice_popup(self):
        state = self._recording_popup_state
        if state is not None and state.get("stop_event") is not None:
            state["stop_event"].set()

        self._cleanup_recording_popup_state(close_popup=True)
        self._update_status("Recording cancelled")

    def _cleanup_recording_popup_state(self, close_popup: bool):
        state = self._recording_popup_state
        if state is not None and state.get("stop_event") is not None:
            state["stop_event"].set()

        self._recording_popup_state = None
        self._recording_popup_widgets = {}

        if self._recording_visual_job is not None:
            try:
                self.after_cancel(self._recording_visual_job)
            except Exception:
                pass
            self._recording_visual_job = None

        if close_popup and self.popup_dialog.overlay is not None:
            self.popup_dialog.close()

    def _schedule_recording_visual_update(self):
        state = self._recording_popup_state
        if state is None:
            self._recording_visual_job = None
            return

        timer_label = self._recording_popup_widgets.get("timer_label")
        if timer_label is not None:
            if state.get("phase") == "recording" and state.get("recording_started_at") is not None:
                elapsed = min(time.time() - state["recording_started_at"], 10.0)
                state["elapsed_seconds"] = elapsed
            else:
                elapsed = state.get("elapsed_seconds", 0.0)
            timer_label.configure(text=f"{elapsed:04.1f}s / 10.0s")

        self._draw_recording_waveform()
        self._recording_visual_job = self.after(60, self._schedule_recording_visual_update)

    def _draw_recording_waveform(self):
        canvas = self._recording_popup_widgets.get("waveform_canvas")
        state = self._recording_popup_state
        if canvas is None or state is None:
            return

        if state.get("phase") == "review" and state.get("review_levels"):
            levels = state["review_levels"]
            line_color = "#4CAF50"
        else:
            with self._recording_audio_lock:
                levels = list(state.get("levels", []))
            line_color = "#FF7043" if state.get("phase") == "recording" else "#5C6BC0"

        empty_text = "Listening for microphone activity" if state.get("phase") == "recording" else "Waveform preview will appear here"
        draw_waveform(
            canvas,
            levels,
            progress=0.0,
            line_color=line_color,
            playhead_color="",
            empty_text=empty_text,
        )

    def _extract_waveform_levels(self, audio_data: np.ndarray, target_points: int):
        return extract_waveform_levels(audio_data, target_points)

    def _update_recording_report(self, analysis):
        widgets = self._recording_popup_widgets
        if not widgets:
            return

        metric_labels = widgets.get("metric_labels", {})
        if analysis is None:
            for label in metric_labels.values():
                label.configure(text="--")
            return

        duration_label = metric_labels.get("duration")
        if duration_label:
            duration_label.configure(text=f"{analysis['duration_seconds']:.1f}s")

        loudness_label = metric_labels.get("loudness")
        if loudness_label:
            rms_dbfs = analysis.get("rms_dbfs")
            rms_suffix = f" ({rms_dbfs:.1f} dBFS)" if rms_dbfs is not None else ""
            loudness_label.configure(text=f"{analysis['loudness_label']}{rms_suffix}")

        peak_label = metric_labels.get("peak")
        if peak_label:
            peak_dbfs = analysis.get("peak_dbfs")
            peak_suffix = f" / {peak_dbfs:.1f} dBFS" if peak_dbfs is not None else ""
            peak_label.configure(text=f"{analysis['peak']:.2f}{peak_suffix}")