import os
import threading
from datetime import datetime
from tkinter import filedialog

import numpy as np

from utils.generation_stats import normalize_generation_stats
from engines.mlx_chatterbox_engine import MLXChatterboxGenerator as ChatterboxGenerator
from text.text_processing import prepare_tts_chunks, validate_input_text
from ui.ui_button_theme import apply_button_style
from ui.ui_dialogs import extract_waveform_levels
from ui.ui_playback_state import apply_playback_finish, apply_playback_progress, is_active_session, reset_playback_position, start_playback_session


class GenerationMixin:
    def _set_generate_button_generating(self):
        apply_button_style(self.generate_btn, "primary", disabled=True, text="Generating...")

    def _set_generate_button_ready(self):
        apply_button_style(self.generate_btn, "primary", text="Generate")

    def _generate_audio(self):
        if self.is_generating:
            return

        text = self.text_input.get("1.0", "end-1c").strip()
        
        # Validate input text before processing
        is_valid, error_message = validate_input_text(text)
        if not is_valid:
            self._update_status(f"Text validation error: {error_message}")
            return
        
        if not text:
            self._update_status("Please enter text to synthesize")
            return

        display_name = self.language_var.get()
        language = self._display_to_language.get(display_name, "en")

        voice_display = self.voice_var.get()
        if voice_display in self._voice_display_to_info:
            voice_gender, voice_id = self._voice_display_to_info[voice_display]
        else:
            voice_gender = "male"
            voice_id = "Adrian"

        # _current_custom_voice may be a path string or a metadata dict {path, language}
        if isinstance(self._current_custom_voice, dict):
            custom_audio_path = self._current_custom_voice.get('path')
        else:
            custom_audio_path = self._current_custom_voice
        exaggeration = self.exag_var.get()
        cfg_weight = self.cfg_var.get()
        temperature = self.temp_var.get()

        try:
            seed = int(self.seed_var.get())
        except ValueError:
            seed = 42

        use_long_text = self._auto_long_text
        silence_duration = self.silence_var.get()
        instruct = self.instruct_var.get().strip() or None

        word_count = len(text.split())
        chunk_count = 1
        if use_long_text:
            chunk_count = max(len(prepare_tts_chunks(text)), 1)

        self.generation_popup.show(
            model_name=self._selected_model,
            voice_name=voice_display,
            word_count=word_count,
            chunk_count=chunk_count,
        )

        self.is_generating = True
        self._set_generate_button_generating()

        thread = threading.Thread(
            target=self._generate_thread_only,
            args=(
                text,
                language,
                voice_gender,
                voice_id,
                exaggeration,
                cfg_weight,
                temperature,
                seed,
                use_long_text,
                silence_duration,
                custom_audio_path,
                instruct,
            ),
        )
        thread.daemon = True
        thread.start()

    def _generate_thread_only(self, text: str, language: str, voice_gender: str, voice_id: str, exaggeration: float, cfg_weight: float, temperature: float, seed: int, use_long_text: bool, silence_duration: float, custom_audio_path: str = None, instruct: str = None):
        result_stats = None

        try:
            self.after(0, lambda: self._update_progress(0.1))
            self.after(0, lambda: self.generation_popup.update_progress(0.1, "Starting generation..."))

            def progress_callback(stage: str):
                self.after(0, lambda s=stage: self._update_status(s))

                if "Loading" in stage:
                    self.after(0, lambda s=stage: self.generation_popup.update_progress(0.2, s))
                elif "Splitting" in stage:
                    self.after(0, lambda s=stage: self.generation_popup.update_progress(0.25, s))
                elif "Processing" in stage:
                    self.after(0, lambda s=stage: self.generation_popup.update_progress(0.3, s))
                elif "Generating" in stage and "chunk" in stage.lower():
                    try:
                        parts = stage.split()
                        for index, part in enumerate(parts):
                            if part == "chunk" and index + 1 < len(parts):
                                current = int(parts[index + 1].split('/')[0])
                                total = int(parts[index + 1].split('/')[1])
                                prog = 0.3 + (current / total) * 0.6
                                self.after(0, lambda p=prog, s=stage: self.generation_popup.update_progress(p, s))
                    except Exception:
                        self.after(0, lambda s=stage: self.generation_popup.update_progress(0.4, s))
                elif "Combining" in stage:
                    self.after(0, lambda s=stage: self.generation_popup.update_progress(0.9, s))
                elif "complete" in stage.lower():
                    self.after(0, lambda s=stage: self.generation_popup.update_progress(1.0, s))
                else:
                    self.after(0, lambda s=stage: self.generation_popup.update_progress(0.5, s))

            active_generator = self._get_active_generator()
            audio_prompt_path = custom_audio_path

            gen_kwargs = dict(
                text=text,
                language=language,
                voice_gender=voice_gender,
                voice_id=voice_id,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                seed=seed,
                progress_callback=progress_callback,
                audio_prompt_path=audio_prompt_path,
                instruct=instruct,
            )

            if use_long_text:
                self.after(0, lambda: self._update_status("Processing long text..."))
                self.after(0, lambda: self.generation_popup.update_progress(0.15, "Processing long text..."))
                try:
                    long_gen_kwargs = dict(gen_kwargs)
                    long_gen_kwargs["silence_duration"] = silence_duration
                    audio_result = active_generator.generate_long_audio(**long_gen_kwargs)
                except TypeError as error:
                    if "unexpected keyword argument" in str(error):
                        self.after(0, lambda: self._update_status("Chunked long-text mode unavailable for this engine, using single-pass generation..."))
                        self.after(0, lambda: self.generation_popup.update_progress(0.3, "Chunking unavailable, using single-pass..."))
                        audio_result = active_generator.generate_audio(**gen_kwargs)
                    else:
                        raise
            else:
                self.after(0, lambda: self._update_status("Generating audio..."))
                self.after(0, lambda: self.generation_popup.update_progress(0.2, "Generating audio..."))
                audio_result = active_generator.generate_audio(**gen_kwargs)

            audio = None
            if audio_result is not None:
                if isinstance(audio_result, tuple) and len(audio_result) == 2:
                    audio, result_stats = audio_result
                else:
                    audio = audio_result
                    result_stats = {
                        "filename": "generated_audio.wav",
                        "audio_duration": len(audio) / 24000 if audio is not None else 0,
                        "duration_seconds": len(audio) / 24000 if audio is not None else 0,
                        "audio_duration_display": None,
                        "sample_rate": 24000,
                        "audio_samples": len(audio) if audio is not None else 0,
                        "num_chunks": 1,
                        "processing_time": None,
                        "processing_time_seconds": None,
                        "real_time_factor": None,
                        "peak_memory_gb": None,
                        "prompt_tokens": None,
                        "prompt_tokens_per_sec": None,
                        "generation_samples_per_sec": None,
                        "has_generation_metrics": False,
                    }

            if audio is not None:
                normalized_stats = normalize_generation_stats(result_stats or {})
                waveform_levels = extract_waveform_levels(audio, target_points=180)

                self.current_audio = audio
                self._prepare_playback_popup_state(audio, normalized_stats)
                mode_text = " (long text)" if use_long_text else ""
                self.after(0, lambda: self._update_status(f"Generation complete!{mode_text} Click Play to listen."))
                self.after(
                    0,
                    lambda stats=normalized_stats, generated_text=text, levels=waveform_levels: self.generation_popup.show_stats(
                        stats,
                        generated_text,
                        waveform_levels=levels,
                    ),
                )
                self.after(0, lambda: apply_button_style(self.play_stop_btn, "playback", text="Play"))
                self.after(0, lambda: apply_button_style(self.save_btn, "export", text="Export"))
            else:
                error_message = "Generation failed"
                self.after(0, lambda msg=error_message: self._update_status(msg))
                self.after(0, lambda msg=error_message: self.generation_popup.show_error(msg))

        except Exception as error:
            error_message = f"Error: {str(error)}"
            self.after(0, lambda msg=error_message: self._update_status(msg))
            self.after(0, lambda msg=error_message: self.generation_popup.show_error(msg))
        finally:
            self.is_generating = False
            self.after(0, self._set_generate_button_ready)

    def _play_stop(self):
        if self.current_audio is None:
            self._update_status("Generate audio first")
            return

        if self.is_playing:
            self._do_stop_playback()
            return

        self._show_playback_popup()

    def _do_play_audio(self):
        if self.current_audio is None:
            return

        self._get_active_generator()
        state = self._playback_popup_state
        if state["phase"] == "playing":
            return

        if state["phase"] == "paused":
            self._resume_playback()
            return

        session_id = start_playback_session(state)
        state["closing"] = False
        self.is_playing = True
        apply_button_style(self.play_stop_btn, "danger", text="Stop")
        self._update_status("Playing audio...")
        self._update_playback_popup_ui()

        thread = threading.Thread(target=self._play_thread, args=(session_id, int(state.get("current_frame") or 0)))
        thread.daemon = True
        thread.start()

    def _toggle_play_pause(self):
        state = self._playback_popup_state
        if state["phase"] == "playing":
            self._pause_playback()
        else:
            self._do_play_audio()

    def _pause_playback(self):
        state = self._playback_popup_state
        if state["phase"] != "playing":
            return

        active_generator = self._get_active_generator()
        if hasattr(active_generator, "pause_audio"):
            active_generator.pause_audio()
        self.is_playing = False
        state["phase"] = "paused"
        apply_button_style(self.play_stop_btn, "playback", text="Play")
        self._update_status("Playback paused")
        self._update_playback_popup_ui()

    def _resume_playback(self):
        state = self._playback_popup_state
        if state["phase"] != "paused":
            return

        active_generator = self._get_active_generator()
        if hasattr(active_generator, "resume_audio"):
            active_generator.resume_audio()
        self.is_playing = True
        state["phase"] = "playing"
        apply_button_style(self.play_stop_btn, "danger", text="Stop")
        self._update_status("Playing audio...")
        self._update_playback_popup_ui()

    def _do_stop_playback(self):
        if self.current_audio is None:
            return

        active_generator = self._get_active_generator()
        self.is_playing = False
        active_generator.stop_audio()
        apply_button_style(self.play_stop_btn, "playback", text="Play")
        state = self._playback_popup_state
        state["phase"] = "stopped"
        reset_playback_position(state)
        self._update_status("Stopped")
        self._update_playback_popup_ui()

    def _play_thread(self, session_id: int, start_frame: int):
        try:
            active_generator = self._get_active_generator()

            def progress_callback(played_frames, total_frames):
                self.after(0, lambda pf=played_frames, tf=total_frames, sid=session_id: self._handle_playback_progress(sid, pf, tf))

            play_result = active_generator.play_audio(
                self.current_audio,
                start_frame=start_frame,
                progress_callback=progress_callback,
            )
            self.after(0, lambda result=play_result, sid=session_id: self._handle_playback_finished(sid, result))
        except Exception as error:
            self.after(0, lambda error=error: self._update_status(f"Error: {str(error)}"))
            self.after(0, lambda sid=session_id, error=error: self._handle_playback_error(sid, error))

    def _prepare_playback_popup_state(self, audio, result_stats=None):
        state = self._playback_popup_state
        sample_rate = int((result_stats or {}).get("sample_rate", 24000) or 24000)
        duration = 0.0
        if result_stats is not None:
            duration = float(result_stats.get("duration_seconds", result_stats.get("audio_duration", 0.0)) or 0.0)
        if duration <= 0 and audio is not None:
            duration = len(audio) / sample_rate

        state.update(
            {
                "phase": "idle",
                "progress": 0.0,
                "elapsed_seconds": 0.0,
                "duration_seconds": duration,
                "sample_rate": sample_rate,
                "waveform_levels": extract_waveform_levels(np.asarray(audio, dtype=np.float32), 180),
                "current_frame": 0,
                "closing": False,
            }
        )

        if self.playback_popup.is_open():
            self.playback_popup.update_waveform(levels=state["waveform_levels"], duration=duration)
            self.playback_popup.update_playback(phase="idle", progress=0.0, elapsed=0.0)

    def _show_playback_popup(self):
        state = self._playback_popup_state
        if not state["waveform_levels"] and self.current_audio is not None:
            self._prepare_playback_popup_state(self.current_audio)

        self.playback_popup.show(
            title="Play Audio",
            levels=state["waveform_levels"],
            duration=state["duration_seconds"],
            on_play_pause=self._toggle_play_pause,
            on_stop=self._do_stop_playback,
            on_close=self._close_playback_popup,
        )
        self._update_playback_popup_ui()

    def _close_playback_popup(self):
        state = self._playback_popup_state
        state["closing"] = True
        if state["phase"] in {"playing", "paused"}:
            self._do_stop_playback()
        self.playback_popup.close()

    def _update_playback_popup_ui(self):
        state = self._playback_popup_state
        self.playback_popup.update_waveform(levels=state["waveform_levels"], duration=state["duration_seconds"])
        self.playback_popup.update_playback(
            phase=state["phase"],
            progress=state["progress"],
            elapsed=state["elapsed_seconds"],
        )

    def _handle_playback_progress(self, session_id: int, played_frames: int, total_frames: int):
        state = self._playback_popup_state
        if not is_active_session(state, session_id, required_phase="playing"):
            return

        apply_playback_progress(state, played_frames, total_frames)

        if state["phase"] == "playing":
            self._update_playback_popup_ui()

    def _handle_playback_finished(self, session_id: int, play_result):
        state = self._playback_popup_state
        if not is_active_session(state, session_id):
            return

        total_frames_fallback = len(self.current_audio) if self.current_audio is not None else 0
        stopped = bool(play_result and play_result.get("stopped"))

        if stopped and state["phase"] == "stopped":
            self.is_playing = False
            reset_playback_position(state)
            apply_button_style(self.play_stop_btn, "playback", text="Play")
            self._update_playback_popup_ui()
            return

        if state["phase"] == "paused":
            return

        success, stopped = apply_playback_finish(state, play_result, total_frames_fallback=total_frames_fallback)

        self.is_playing = False
        apply_button_style(self.play_stop_btn, "playback", text="Play")

        if success and not stopped:
            if not state.get("duration_seconds"):
                state["elapsed_seconds"] = float(state.get("current_frame", 0)) / max(int(state.get("sample_rate") or 24000), 1)
            self._update_status("Playback complete!")
            self._update_playback_popup_ui()
        else:
            self._update_status("Playback failed")
            self._update_playback_popup_ui()

    def _handle_playback_error(self, session_id: int, error: Exception):
        state = self._playback_popup_state
        if not is_active_session(state, session_id):
            return

        self.is_playing = False
        state["phase"] = "idle"
        apply_button_style(self.play_stop_btn, "playback", text="Play")
        self._update_status(f"Error: {str(error)}")
        self._update_playback_popup_ui()

    def _save_as_wav(self):
        if self.current_audio is None:
            self._update_status("Generate audio first before saving")
            return

        self.popup_dialog.show(
            title="Export",
            message="Export the generated audio as a WAV file?",
            buttons=[("Export", self._do_save_as_wav), ("Close", None)],
            fit_height_to_content=True,
        )

    def _do_save_as_wav(self):
        default_filename = f"chatterbox_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        filepath = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")],
            initialfile=default_filename,
        )

        if filepath:
            active_generator = self._get_active_generator()
            success = active_generator.save_audio(self.current_audio, filepath)
            if success:
                self._update_status(f"Saved: {os.path.basename(filepath)}")
            else:
                self._update_status("Failed to save audio")