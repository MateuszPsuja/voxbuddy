"""
MLX Chatterbox Engine - Backend for MLX-powered Chatterbox TTS generation.
Uses mlx-audio-plus for Apple Silicon GPU acceleration.
Supports: Chatterbox, Chatterbox Turbo, and provides interface for all MLX models.
"""

import os
import warnings
import numpy as np
from uuid import uuid4
from typing import Optional, Callable

from config.app_paths import get_app_base_dir, get_temp_dir
from audio.audio_utils import ensure_temp_audio_dir, resolve_generated_audio_path
from utils.generation_stats import build_generation_stats
from engines.mlx_engine_base import MLXTTSGeneratorBase
from engines.mlx_patches import apply_chatterbox_patches, capture_generation_report
from text.text_processing import estimate_token_count

# Suppress deprecation warnings from diffusers (LoRACompatibleLinear)
warnings.filterwarnings("ignore", category=FutureWarning, module="diffusers.models.lora")

apply_chatterbox_patches()


class MLXChatterboxGenerator(MLXTTSGeneratorBase):
    """
    Backend class to handle MLX-powered Chatterbox model loading and audio generation.
    Uses mlx-audio-plus package for Apple Silicon GPU acceleration.
    Supports: Chatterbox (standard), Chatterbox Turbo (faster)
    """
    
    # Supported models
    MODELS = ["chatterbox", "chatterbox_turbo"]
    
    # Supported languages (subset of Chatterbox Multilingual)
    LANGUAGES = [
        ("English", "en"),
        ("Polish", "pl"),
        ("German", "de"),
        ("French", "fr"),
        ("Spanish", "es"),
        ("Italian", "it"),
        ("Portuguese", "pt"),
        ("Dutch", "nl"),
        ("Russian", "ru"),
        ("Chinese", "zh"),
        ("Japanese", "ja"),
        ("Korean", "ko"),
    ]
    
    # Language display names for dropdown
    LANGUAGE_DISPLAY = {code: name for name, code in LANGUAGES}
    
    def __init__(self, cache_dir: str = "~/.cache/huggingface", model_type: str = "chatterbox"):
        """
        Initialize the MLX Chatterbox Generator.
        
        Args:
            cache_dir: Directory for caching model weights
            model_type: Either "chatterbox" or "chatterbox_turbo"
        """
        super().__init__(cache_dir=cache_dir, model_type=model_type, sample_rate=24000)

    def load_model(self, progress_callback: Optional[Callable] = None) -> bool:
        """Load the MLX Chatterbox model."""
        with self._load_lock:
            if self.is_loaded:
                return True
            
            try:
                if progress_callback:
                    progress_callback(f"Loading MLX Chatterbox {self.model_type} model...")
                
                # The actual generation uses the high-level mlx_audio generate_audio()
                # API with a model name string, which handles its own model caching
                # internally. Pre-loading via from_pretrained() here is not needed and
                # triggers a spurious transformers AutoTokenizer warning due to the
                # unregistered "chatterbox_turbo" model_type. Skip it and just mark ready.
                self.is_loaded = True
                
                if progress_callback:
                    progress_callback(f"MLX Chatterbox {self.model_type} model ready!")
                    
                return True
                
            except Exception as e:
                print(f"Error loading model: {e}")
                import traceback
                traceback.print_exc()
                return False
    
    def generate_audio(
        self, 
        text: str, 
        language: str = "en",
        voice_gender: str = "male",
        voice_id: str = "Adrian",
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        seed: int = 42,
        progress_callback: Optional[Callable] = None,
        audio_prompt_path: Optional[str] = None,
        instruct: Optional[str] = None
    ) -> Optional[tuple]:
        """
        Generate audio from text using MLX Chatterbox.
        
        Args:
            text: Input text to synthesize
            language: Language code (en, pl, de, fr, etc.)
            voice_gender: Gender of voice ("male" or "female")
            voice_id: Specific voice identifier
            exaggeration: Voice expressiveness (0.0-1.0, default 0.5)
            cfg_weight: CFG strength (0.0-1.0, default 0.5)
            temperature: Sampling temperature (0.0-2.0, default 0.8)
            seed: Random seed for reproducibility
            progress_callback: Optional callback for progress updates
            audio_prompt_path: Path to reference audio for voice cloning
            
        Returns:
            Tuple of (audio, stats_dict) or None if generation failed
            stats_dict contains: audio_duration, sample_rate, audio_samples, 
                                token_count, num_chunks, filename, processing_time
        """
        import time
        start_time = time.perf_counter()
        
        try:
            self._report_progress(progress_callback, f"Generating audio with {voice_gender} voice...")
            
            # Estimate token count with a shared heuristic.
            token_count = estimate_token_count(text)
            
            # Sanitize text
            text = self._sanitize_text(text, language)
            
            # Try to find voice reference audio for cloning
            voice_audio_path = audio_prompt_path
            if not voice_audio_path:
                voice_audio_path = self._get_voice_audio_path(voice_gender, voice_id)
            
            # Import the high-level generate function
            from mlx_audio.tts.generate import generate_audio as mlx_generate
            
            # Select the correct fp16 model repo based on model type
            if self.model_type == "chatterbox_turbo":
                model_name = "mlx-community/chatterbox-turbo-fp16"
            else:
                model_name = "mlx-community/chatterbox-fp16"
            
            base_dir = get_app_base_dir()
            temp_dir = get_temp_dir(base_dir)

            voice_audio_path = self._resolve_voice_reference_path(
                base_dir=base_dir,
                voice_gender=voice_gender,
                voice_id=voice_id,
                audio_prompt_path=audio_prompt_path,
            )
            if not voice_audio_path:
                self._report_progress(progress_callback, "Error: No voice reference audio found")
                return None

            if audio_prompt_path and os.path.exists(audio_prompt_path):
                self._report_progress(progress_callback, f"Using voice reference: {os.path.basename(audio_prompt_path)}")
            elif self._get_voice_audio_path(voice_gender, voice_id) == voice_audio_path:
                self._report_progress(progress_callback, f"Using voice reference: {voice_id}")
            else:
                self._report_progress(progress_callback, "Generating with default voice")

            # Generate audio using MLX Chatterbox
            output_file = None
            generation_key = uuid4().hex
            file_prefix = os.path.join("temp", f"temp_mlx_{generation_key}")
            generation_report = self._generate_with_language_fallback(
                lambda lang_code: capture_generation_report(
                    lambda: mlx_generate(
                        text=text,
                        model=model_name,
                        ref_audio=voice_audio_path,
                        file_prefix=file_prefix,
                        audio_format="wav",
                        lang_code=lang_code,
                    )
                ),
                language=language,
                progress_callback=progress_callback,
            )
            
            # Find the generated file (mlx_audio adds _000, _001, etc. to filename)
            output_file = resolve_generated_audio_path(
                base_dir,
                temp_dir,
                generation_report,
                f"temp_mlx_{generation_key}*.wav",
            )
            
            # Load the generated audio file
            if output_file and os.path.exists(output_file):
                sr, audio_array = self._load_wav_as_float32(output_file)
                
                # Get actual audio stats
                actual_sample_rate = sr
                actual_audio_samples = len(audio_array)
                actual_duration = actual_audio_samples / actual_sample_rate if actual_sample_rate > 0 else 0
                
                # Get actual filename
                actual_filename = os.path.basename(output_file) if output_file else "temp_mlx.wav"
                
                # Normalize and apply fade
                audio_array = self._normalize_audio(audio_array, target_level=0.2)
                audio_array = self._apply_fade(audio_array, sample_rate=self.sample_rate)
                
                # Calculate processing time
                processing_time = time.perf_counter() - start_time
                
                # Clean up temp file
                try:
                    os.remove(output_file)
                except:
                    pass
                
                self._report_progress(progress_callback, "Audio generation complete!")
                
                # Return audio with stats
                stats = build_generation_stats(
                    filename=actual_filename,
                    sample_rate=actual_sample_rate,
                    audio_samples=actual_audio_samples,
                    duration_seconds=actual_duration,
                    num_chunks=1,
                    use_long_text=False,
                    report=generation_report,
                    token_count=token_count,
                    processing_time_seconds=processing_time,
                )
                return (audio_array, stats)
            else:
                self._report_progress(progress_callback, "Error: Failed to generate audio")
                return None
            
        except Exception as e:
            print(f"Error generating audio: {e}")
            import traceback
            traceback.print_exc()
            self._report_progress(progress_callback, f"Error: {str(e)}")
            return None
    

# Singleton instances for different model types
_mlx_chatterbox_generator = None
_mlx_turbo_generator = None


def get_mlx_generator(model_type: str = "chatterbox") -> MLXChatterboxGenerator:
    """Get the singleton MLXChatterboxGenerator instance."""
    global _mlx_chatterbox_generator, _mlx_turbo_generator
    
    if model_type == "chatterbox_turbo":
        if _mlx_turbo_generator is None:
            _mlx_turbo_generator = MLXChatterboxGenerator(model_type="chatterbox_turbo")
        return _mlx_turbo_generator
    else:
        if _mlx_chatterbox_generator is None:
            _mlx_chatterbox_generator = MLXChatterboxGenerator(model_type="chatterbox")
        return _mlx_chatterbox_generator
