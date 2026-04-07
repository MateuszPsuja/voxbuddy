"""
MLX Qwen3-TTS Engine - Backend for MLX-powered Qwen3-TTS generation.
Uses mlx-audio for Apple Silicon GPU acceleration.
Supports: Qwen3-TTS-12Hz-1.7B-Base with voice cloning and instruction control.
"""

import os
import inspect
import warnings
import numpy as np
import tempfile
from uuid import uuid4
from typing import Optional, Callable

from config.app_paths import get_app_base_dir, get_temp_dir
from audio.audio_utils import ensure_temp_audio_dir, resolve_generated_audio_path
from utils.generation_stats import build_generation_stats
from engines.mlx_engine_base import MLXTTSGeneratorBase
from engines.mlx_patches import apply_qwen_patches, capture_generation_report
from text.text_processing import estimate_token_count

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)


apply_qwen_patches()


class MLXQwenGenerator(MLXTTSGeneratorBase):
    """
    Backend class to handle MLX-powered Qwen3-TTS model loading and audio generation.
    Uses mlx-audio package for Apple Silicon GPU acceleration.
    Supports: Qwen3-TTS-12Hz-1.7B-Base (voice cloning + instruction control)
    """
    
    # Supported models
    MODELS = ["qwen3_tts"]
    
    # Supported languages (10 from Qwen3-TTS)
    LANGUAGES = [
        ("English", "en"),
        ("Chinese", "zh"),
        ("Japanese", "ja"),
        ("Korean", "ko"),
        ("German", "de"),
        ("French", "fr"),
        ("Russian", "ru"),
        ("Portuguese", "pt"),
        ("Spanish", "es"),
        ("Italian", "it"),
    ]
    
    # Language display names for dropdown
    LANGUAGE_DISPLAY = {code: name for name, code in LANGUAGES}
    
    # Qwen3-TTS instruction examples for UI
    INSTRUCTION_EXAMPLES = [
        "Speak in a happy tone",
        "Use an angry expression",
        "Talk slowly and softly",
        "Make it sound excited",
        "Use a sad emotional tone",
        "Speak with confidence",
        "Use a gentle voice",
        "Talk in a formal manner",
    ]
    
    # Model constants - use MLX-community 8-bit quantized model
    # Try the 0.6B model which may have simpler config format
    # Fallback to 1.7B if 0.6B doesn't work either
    HF_MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
    
    # Whisper STT model for transcribing reference audio
    # Using mlx-community version which is properly converted for mlx-audio
    STT_MODEL_ID = "mlx-community/whisper-large-v3-turbo-asr-fp16"
    
    def __init__(self, cache_dir: str = "~/.cache/huggingface", model_type: str = "qwen3_tts"):
        """
        Initialize the MLX Qwen3-TTS Generator.
        
        Args:
            cache_dir: Directory for caching model weights
            model_type: Either "qwen3_tts" (Base model with voice cloning)
        """
        super().__init__(cache_dir=cache_dir, model_type=model_type, sample_rate=24000)
        
        # Pre-loaded STT model (Whisper) for transcribing reference audio
        # This is loaded with the modern API to ensure processor is properly initialized
        self._stt_model = None
        self._stt_model_loaded = False
        
        # IMPORTANT: Use HuggingFace 8-bit model ID
        # The bf16 model has incompatible config format. Use 8-bit model which is
        # properly converted for mlx-audio
        self._model_dir = self.HF_MODEL_ID

        # Ensure model is downloaded
        self._ensure_model_downloaded()
        
        # NLTK setup is handled by MLXTTSGeneratorBase.
    
    def _load_stt_model(self, progress_callback: Optional[Callable] = None) -> bool:
        """
        Load the Whisper STT model using the modern mlx_audio.stt.load() API.
        This properly initializes the HuggingFace processor which is required
        for language detection and tokenization.
        
        Args:
            progress_callback: Optional callback for progress updates
            
        Returns:
            True if STT model loaded successfully, False otherwise
        """
        if self._stt_model_loaded and self._stt_model is not None:
            return True
            
        try:
            if progress_callback:
                progress_callback("Loading Whisper STT model...")
            
            # Use the modern mlx_audio.stt.load() function which properly
            # initializes the processor via post_load_hook
            from mlx_audio.stt import load as stt_load
            
            self._stt_model = stt_load(self.STT_MODEL_ID)
            self._stt_model_loaded = True
            
            if progress_callback:
                progress_callback("Whisper STT model ready!")
            
            print(f"Loaded Whisper STT model: {self.STT_MODEL_ID}")
            return True
            
        except Exception as e:
            print(f"Error loading STT model: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    @property
    def MODEL_DIR(self):
        """Get the model directory path."""
        return self._model_dir
    
    def _ensure_model_downloaded(self):
        """Ensure the Qwen3-TTS model is available.
        
        When using HuggingFace model ID, the model is automatically cached
        by HuggingFace Hub. No explicit download needed.
        """
        # Check if model directory exists (for local path fallback)
        if os.path.exists(self._model_dir):
            # Check if essential files exist
            required_files = ["config.json", "model.safetensors"]
            if all(os.path.exists(os.path.join(self._model_dir, f)) for f in required_files):
                return  # Model already downloaded locally
        
        # When using HuggingFace model ID, the model will be automatically
        # cached by HuggingFace Hub when first loaded. No explicit download needed.
        # mlx-audio's load_model will handle fetching from HF if not cached.
        print(f"Using Qwen3-TTS model: {self._model_dir}")
        print("Model will be cached by HuggingFace Hub on first use.")
    

    def load_model(self, progress_callback: Optional[Callable] = None) -> bool:
        """Load the MLX Qwen3-TTS model."""
        with self._load_lock:
            if self.is_loaded:
                return True
            
            try:
                if progress_callback:
                    progress_callback("Loading MLX Qwen3-TTS model...")
                
                # Import Qwen3-TTS from mlx-audio
                from mlx_audio.tts.utils import load_model as mlx_load_model
                from mlx_audio.tts import utils as mlx_utils
                
                # CRITICAL FIX: Add qwen3_tts to MODEL_REMAPPING before loading
                # The model's config.json has "model_type": "qwen3_tts" but mlx-audio
                # only has the module named "qwen3", not "qwen3_tts"
                if "qwen3_tts" not in mlx_utils.MODEL_REMAPPING:
                    mlx_utils.MODEL_REMAPPING["qwen3_tts"] = "qwen3"
                    print("Added qwen3_tts -> qwen3 remapping to MODEL_REMAPPING")
                
                # Now load the model - it should work with the remapping
                self.model = mlx_load_model(self.MODEL_DIR)
                
                self.is_loaded = True
                
                if progress_callback:
                    progress_callback("MLX Qwen3-TTS model ready!")
                    
                return True
                
            except Exception as e:
                print(f"Error loading model: {e}")
                import traceback
                traceback.print_exc()
                return False

    def _generate_with_direct_model_fallback(
        self,
        model_path: str,
        text: str,
        voice_audio_path: str,
        effective_language: str,
        progress_callback: Optional[Callable],
    ) -> str:
        from mlx_audio.tts.utils import load_model
        from scipy.io.wavfile import write

        model = load_model(model_path)
        _, ref_audio = self._load_wav_as_float32(voice_audio_path)

        generate_kwargs = {
            "text": text,
            "ref_audio": ref_audio,
        }
        try:
            model_generate_sig = inspect.signature(model.generate)
            if "lang_code" in model_generate_sig.parameters:
                generate_kwargs["lang_code"] = effective_language
            elif "language" in model_generate_sig.parameters:
                generate_kwargs["language"] = effective_language
            else:
                self._report_progress(progress_callback, "Warning: Direct Qwen fallback does not expose language parameter")
        except (TypeError, ValueError):
            self._report_progress(progress_callback, "Warning: Could not inspect direct Qwen fallback signature")

        wav = model.generate(**generate_kwargs)
        temp_dir = get_temp_dir(get_app_base_dir())
        fd, output_file = tempfile.mkstemp(prefix="temp_qwen_", suffix=".wav", dir=temp_dir)
        os.close(fd)
        write(output_file, self.sample_rate, (wav * 32767).astype(np.int16))
        return output_file
    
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
        Generate audio from text using MLX Qwen3-TTS.
        
        Args:
            text: Input text to synthesize
            language: Language code (en, zh, ja, ko, de, fr, ru, pt, es, it)
            voice_gender: Gender of voice ("male" or "female")
            voice_id: Specific voice identifier
            exaggeration: Voice expressiveness (0.0-1.0, default 0.5)
            cfg_weight: CFG strength (0.0-1.0, default 0.5)
            temperature: Sampling temperature (0.0-2.0, default 0.8)
            seed: Random seed for reproducibility
            progress_callback: Optional callback for progress updates
            audio_prompt_path: Path to reference audio for voice cloning
            instruct: Optional instruction for voice control (e.g., "Speak in a happy tone")
            
        Returns:
            Tuple of (audio, stats_dict) or None if generation failed
            stats_dict contains: audio_duration, sample_rate, audio_samples, 
                                token_count, num_chunks, filename, processing_time
        """
        import time
        start_time = time.perf_counter()
        
        try:
            self._report_progress(progress_callback, f"Generating audio with {voice_gender} voice...")
            
            # Sanitize text
            text = self._sanitize_text(text, language)

            # Validate language before routing to mlx-audio APIs.
            supported_codes = {code for _, code in self.LANGUAGES}
            effective_language = language if language in supported_codes else "en"
            if effective_language != language:
                warning = f"Warning: Unsupported language '{language}', using 'en' instead"
                print(warning)
                if progress_callback:
                    progress_callback(warning)
            
            # Estimate token count with a shared heuristic.
            token_count = estimate_token_count(text)
            
            # Get base directory
            base_dir = get_app_base_dir()
            temp_dir = get_temp_dir(base_dir)
            
            # Try to find voice reference audio for cloning
            voice_audio_path = self._resolve_voice_reference_path(
                base_dir=base_dir,
                voice_gender=voice_gender,
                voice_id=voice_id,
                audio_prompt_path=audio_prompt_path,
            )
            
            if not voice_audio_path:
                self._report_progress(progress_callback, "Error: No voice reference audio found")
                return None
            
            # Import required modules
            from mlx_audio.tts.generate import generate_audio as mlx_generate
            
            model_path = self.MODEL_DIR
            output_file = None
            generation_report = None
            
            # Load STT model using modern API to ensure processor is initialized
            # This prevents "Processor not found" error
            stt_loaded = self._load_stt_model(progress_callback)
            
            if not stt_loaded:
                if progress_callback:
                    progress_callback("Warning: STT model failed to load, trying fallback...")
            
            try:
                self._report_progress(progress_callback, f"Using voice reference: {voice_id}")
                
                # Pass the pre-loaded STT model to bypass the broken loading in generate()
                # When stt_model is not None, generate() will use our pre-loaded model
                # which has the processor properly initialized
                generation_key = uuid4().hex
                file_prefix = os.path.join("temp", f"temp_qwen_{generation_key}")
                generation_report = capture_generation_report(
                    lambda: mlx_generate(
                        model=model_path,
                        text=text,
                        ref_audio=voice_audio_path,
                        file_prefix=file_prefix,
                        audio_format="wav",
                        lang_code=effective_language,
                        stt_model=self._stt_model,  # Pass pre-loaded STT model
                        instruct=instruct or None,
                    )
                )
                
            except ValueError as e:
                if "Processor not found" in str(e):
                    # STT processor error - try workaround
                    self._report_progress(progress_callback, "STT processor error - trying workaround...")
                    output_file = self._generate_with_direct_model_fallback(
                        model_path=model_path,
                        text=text,
                        voice_audio_path=voice_audio_path,
                        effective_language=effective_language,
                        progress_callback=progress_callback,
                    )
                else:
                    raise
            except Exception as e:
                # If generation still fails, try the fallback approach
                print(f"Generation failed: {e}, trying direct model approach...")
                self._report_progress(progress_callback, "Trying fallback generation method...")
                
                try:
                    output_file = self._generate_with_direct_model_fallback(
                        model_path=model_path,
                        text=text,
                        voice_audio_path=voice_audio_path,
                        effective_language=effective_language,
                        progress_callback=progress_callback,
                    )
                except Exception as fallback_error:
                    print(f"Fallback also failed: {fallback_error}")
                    raise
            
            # Find the generated file
            if not (output_file and os.path.exists(output_file)):
                file_pattern = f"temp_qwen_{generation_key}*.wav" if generation_report else "temp_qwen*.wav"
                output_file = resolve_generated_audio_path(
                    base_dir,
                    temp_dir,
                    generation_report,
                    file_pattern,
                )
            
            # Load the generated audio file
            if output_file and os.path.exists(output_file):
                sr, audio_array = self._load_wav_as_float32(output_file)
                
                # Get actual audio stats
                actual_sample_rate = sr
                actual_audio_samples = len(audio_array)
                actual_duration = actual_audio_samples / actual_sample_rate if actual_sample_rate > 0 else 0
                
                # Get actual filename
                actual_filename = os.path.basename(output_file) if output_file else "temp_qwen.wav"
                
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
    

# Singleton instance
_mlx_qwen_generator = None


def get_mlx_qwen_generator(model_type: str = "qwen3_tts") -> MLXQwenGenerator:
    """Get the singleton MLXQwenGenerator instance."""
    global _mlx_qwen_generator
    
    if _mlx_qwen_generator is None:
        _mlx_qwen_generator = MLXQwenGenerator(model_type=model_type)
    return _mlx_qwen_generator
