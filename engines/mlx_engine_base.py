import os
import threading
from typing import Callable, Dict, List, Optional

import numpy as np

from config.app_paths import get_app_base_dir, get_default_voice_path
from audio.audio_utils import (
    apply_fade,
    create_silence,
    ensure_temp_audio_dir,
    normalize_audio,
    play_audio_file,
    save_audio_file,
    stitch_audio_segments,
)
from utils.generation_stats import build_combined_generation_stats
from text.text_processing import (
    DEFAULT_TTS_MAX_SENTENCE_CHARS,
    ensure_nltk_data,
    prepare_tts_chunks,
    sanitize_text,
    simple_sentence_split,
    split_into_sentences,
    split_long_sentence,
)
from config.voice_catalog import (
    ALL_VOICES,
    BRITISH_VOICE_DISPLAY_NAMES,
    BRITISH_VOICES,
    POLISH_VOICE_DISPLAY_NAMES,
    POLISH_VOICES,
    VOICES,
    VOICE_DISPLAY_NAMES,
    get_voice_audio_path,
    get_voice_display_name,
)


class MLXTTSGeneratorBase:
    ALL_VOICES = ALL_VOICES
    VOICES = VOICES
    POLISH_VOICES = POLISH_VOICES
    BRITISH_VOICES = BRITISH_VOICES
    POLISH_VOICE_DISPLAY_NAMES = POLISH_VOICE_DISPLAY_NAMES
    BRITISH_VOICE_DISPLAY_NAMES = BRITISH_VOICE_DISPLAY_NAMES
    VOICE_DISPLAY_NAMES = VOICE_DISPLAY_NAMES

    def __init__(self, cache_dir: str, model_type: str, sample_rate: int = 24000):
        self.cache_dir = os.path.expanduser(cache_dir)
        self.model_type = model_type
        self.model = None
        self.is_loaded = False
        self._load_lock = threading.Lock()
        self.sample_rate = sample_rate
        self._last_voice_key = None
        self._playback_paused = False
        self._playback_stopped = False
        self._ensure_nltk_data()

    def _ensure_nltk_data(self):
        ensure_nltk_data()

    def split_into_sentences(self, text: str) -> List[str]:
        return split_into_sentences(text)

    def _simple_sentence_split(self, text: str) -> List[str]:
        return simple_sentence_split(text)

    def _split_long_sentence(self, sentence: str, max_length: int = 2000) -> List[str]:
        return split_long_sentence(sentence, max_length)

    def prepare_text_chunks(self, text: str, max_chars_per_sentence: int = DEFAULT_TTS_MAX_SENTENCE_CHARS) -> List[str]:
        return prepare_tts_chunks(text, max_chars_per_sentence=max_chars_per_sentence)

    def _create_silence(self, duration: float = 0.25) -> np.ndarray:
        return create_silence(self.sample_rate, duration)

    def _apply_fade(self, audio: np.ndarray, sample_rate: int = 24000, fade_duration: float = 0.01) -> np.ndarray:
        return apply_fade(audio, sample_rate, fade_duration)

    def _normalize_audio(self, audio: np.ndarray, target_level: float = 0.2) -> np.ndarray:
        return normalize_audio(audio, target_level)

    def _sanitize_text(self, text: str, language: str = "en") -> str:
        return sanitize_text(text)

    def check_model_exists(self) -> bool:
        return True

    def get_available_voices(self) -> Dict[str, List[str]]:
        return {
            "male": list(self.VOICE_DISPLAY_NAMES["male"].keys()),
            "female": list(self.VOICE_DISPLAY_NAMES["female"].keys()),
        }

    def get_voice_display_name(self, gender: str, voice_id: str) -> str:
        return get_voice_display_name(gender, voice_id)

    def get_voice_path(self, gender: str, voice_id: str) -> str:
        return self.VOICES.get(gender, {}).get(voice_id, "")

    def _get_voice_audio_path(self, voice_gender: str, voice_id: str) -> Optional[str]:
        base_dir = get_app_base_dir()
        return get_voice_audio_path(base_dir, voice_gender, voice_id)

    def _report_progress(self, progress_callback: Optional[Callable], message: str) -> None:
        if progress_callback:
            progress_callback(message)

    def _resolve_voice_reference_path(
        self,
        base_dir: str,
        voice_gender: str,
        voice_id: str,
        audio_prompt_path: Optional[str] = None,
        default_voice_name: str = "Adrian",
    ) -> Optional[str]:
        if audio_prompt_path and os.path.exists(audio_prompt_path):
            return audio_prompt_path

        selected_voice = self._get_voice_audio_path(voice_gender, voice_id)
        if selected_voice and os.path.exists(selected_voice):
            return selected_voice

        default_voice = get_default_voice_path(default_voice_name, base_dir)
        if os.path.exists(default_voice):
            return default_voice

        return None

    def _generate_with_language_fallback(
        self,
        generate_func: Callable[[str], dict],
        language: str,
        progress_callback: Optional[Callable] = None,
    ) -> dict:
        try:
            return generate_func(language)
        except ValueError as error:
            error_message = str(error)
            if "Invalid language code" in error_message or "multilingual" in error_message.lower():
                self._report_progress(
                    progress_callback,
                    f"Warning: model does not support '{language}', using English tokenizer",
                )
                return generate_func("en")
            raise

    def _load_wav_as_float32(self, wav_path: str) -> tuple:
        from scipy.io.wavfile import read as wav_read

        sample_rate, audio_array = wav_read(wav_path)
        if np.issubdtype(audio_array.dtype, np.integer):
            max_value = max(float(np.iinfo(audio_array.dtype).max), 1.0)
            audio_array = audio_array.astype(np.float32) / max_value
        else:
            audio_array = audio_array.astype(np.float32)

        return sample_rate, audio_array

    def generate_long_audio(
        self,
        text: str,
        language: str = "en",
        voice_gender: str = "male",
        voice_id: str = "Adrian",
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        seed: int = 42,
        silence_duration: float = 0,
        max_chars_per_sentence: int = 1000,
        progress_callback: Optional[Callable] = None,
        audio_prompt_path: Optional[str] = None,
        instruct: Optional[str] = None,
    ) -> Optional[tuple]:
        import time

        start_time = time.perf_counter()
        if not text or not text.strip():
            return None

        try:
            chunks = self.prepare_text_chunks(text, max_chars_per_sentence=max_chars_per_sentence)
            if not chunks:
                if progress_callback:
                    progress_callback("Error: No valid text chunks to generate")
                return None

            total_chunks = len(chunks)
            if progress_callback:
                progress_callback(f"Splitting text into {total_chunks} chunks...")

            chunk_audios = []
            chunk_stats = []
            for chunk_index, chunk_text in enumerate(chunks, start=1):
                if progress_callback:
                    progress_callback(f"Generating chunk {chunk_index}/{total_chunks}")

                chunk_result = self.generate_audio(
                    text=chunk_text,
                    language=language,
                    voice_gender=voice_gender,
                    voice_id=voice_id,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    temperature=temperature,
                    seed=seed,
                    progress_callback=None,
                    audio_prompt_path=audio_prompt_path,
                    instruct=instruct,
                )

                if not chunk_result or not isinstance(chunk_result, tuple) or len(chunk_result) != 2:
                    if progress_callback:
                        progress_callback(f"Error: Failed to generate chunk {chunk_index}/{total_chunks}")
                    return None

                chunk_audio, chunk_stat = chunk_result
                if chunk_audio is None or len(chunk_audio) == 0:
                    if progress_callback:
                        progress_callback(f"Error: Chunk {chunk_index}/{total_chunks} returned no audio")
                    return None

                chunk_audios.append(np.asarray(chunk_audio, dtype=np.float32))
                chunk_stats.append(chunk_stat or {})

            if progress_callback:
                progress_callback("Combining audio chunks...")

            sample_rate = int((chunk_stats[0] or {}).get("sample_rate", self.sample_rate) or self.sample_rate)
            combined_audio = stitch_audio_segments(
                chunk_audios,
                sample_rate=sample_rate,
                silence_duration=silence_duration,
            )
            if len(combined_audio) == 0:
                if progress_callback:
                    progress_callback("Error: Failed to combine audio chunks")
                return None

            processing_time = time.perf_counter() - start_time
            stats = build_combined_generation_stats(
                filename=f"{self.model_type}_chunked.wav",
                sample_rate=sample_rate,
                audio_samples=len(combined_audio),
                duration_seconds=(len(combined_audio) / sample_rate if sample_rate > 0 else 0),
                num_chunks=total_chunks,
                use_long_text=True,
                chunk_stats=chunk_stats,
                processing_time_seconds=processing_time,
            )

            if progress_callback:
                progress_callback("Audio generation complete!")

            return (combined_audio, stats)

        except Exception as error:
            print(f"Error generating long audio: {error}")
            import traceback

            traceback.print_exc()
            if progress_callback:
                progress_callback(f"Error: {str(error)}")
            return None

    def save_audio(self, audio: np.ndarray, filepath: str, sample_rate: int = None) -> bool:
        if sample_rate is None:
            sample_rate = self.sample_rate
        return save_audio_file(audio, filepath, sample_rate)

    def play_audio(self, audio: np.ndarray, sample_rate: int = None, start_frame: int = 0, progress_callback=None):
        if sample_rate is None:
            sample_rate = self.sample_rate
        self._playback_paused = False
        return play_audio_file(
            audio,
            sample_rate,
            stop_flag_owner=self,
            start_frame=start_frame,
            progress_callback=progress_callback,
        )

    def pause_audio(self):
        self._playback_paused = True

    def resume_audio(self):
        self._playback_paused = False

    def stop_audio(self):
        self._playback_stopped = True
        self._playback_paused = False
