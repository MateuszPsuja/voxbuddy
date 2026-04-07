"""
Voice Recorder Module - Handles microphone recording and voice file management.
Used for cloning voices from user's own recordings.
"""

import os
import numpy as np
import wave
from typing import Dict, Optional, Tuple

from config.app_paths import get_app_base_dir
import json


class VoiceRecorder:
    """
    Handles voice recording from microphone and voice file management.
    """
    
    # Target sample rate for Chatterbox/CosyVoice
    TARGET_SAMPLE_RATE = 24000
    
    # Minimum recording duration (seconds)
    MIN_DURATION = 3
    
    # Maximum recording duration (seconds)
    MAX_DURATION = 30
    
    def __init__(self, custom_voices_dir: str = None):
        """Initialize the voice recorder.
        
        Args:
            custom_voices_dir: Directory to store custom voice files
        """
        if custom_voices_dir is None:
            base_dir = get_app_base_dir()
            self.custom_voices_dir = os.path.join(base_dir, "asset", "custom_voices")
        else:
            self.custom_voices_dir = custom_voices_dir
        
        # Ensure directory exists
        os.makedirs(self.custom_voices_dir, exist_ok=True)
    
    def get_custom_voices(self) -> dict:
        """Get all custom voice files.
        
        Returns:
            Dictionary mapping voice names to file paths
        """
        voices = {}
        
        if not os.path.exists(self.custom_voices_dir):
            return voices
        
        for filename in os.listdir(self.custom_voices_dir):
            if filename.endswith('.wav'):
                voice_name = os.path.splitext(filename)[0]
                voice_path = os.path.join(self.custom_voices_dir, filename)
                voices[voice_name] = voice_path
        
        return voices

    def get_custom_voices_meta(self) -> dict:
        """Return custom voices with metadata if available.

        Returns:
            Mapping of voice_name -> {"path": <wav_path>, "language": <lang_code or None>}.
        """
        voices = {}

        if not os.path.exists(self.custom_voices_dir):
            return voices

        for filename in os.listdir(self.custom_voices_dir):
            if filename.endswith('.wav'):
                voice_name = os.path.splitext(filename)[0]
                voice_path = os.path.join(self.custom_voices_dir, filename)
                # Infer language from filename prefix (e.g. en_name.wav)
                lang = None
                if "_" in voice_name:
                    prefix = voice_name.split("_", 1)[0]
                    if 1 < len(prefix) <= 3:
                        lang = prefix

                voices[voice_name] = {"path": voice_path, "language": lang}

        return voices
    
    def save_voice(self, audio_data: np.ndarray, sample_rate: int, voice_name: str, language: str = None) -> Optional[str]:
        """Save recorded audio as a WAV file.
        
        Args:
            audio_data: Audio data as numpy array
            sample_rate: Sample rate of the audio
            voice_name: Name for the voice
            
        Returns:
            Path to saved file, or None if failed
        """
        # Sanitize voice name
        voice_name = self._sanitize_filename(voice_name)
        
        if not voice_name:
            return None
        
        # Convert sample rate if needed
        if sample_rate != self.TARGET_SAMPLE_RATE:
            audio_data = self._resample_audio(audio_data, sample_rate, self.TARGET_SAMPLE_RATE)
            sample_rate = self.TARGET_SAMPLE_RATE
        
        # Save as WAV
        filepath = os.path.join(self.custom_voices_dir, f"{voice_name}.wav")
        
        try:
            # Convert to 16-bit PCM
            audio_int16 = (audio_data * 32767).astype(np.int16)
            
            with wave.open(filepath, 'wb') as wf:
                wf.setnchannels(1)  # Mono
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(sample_rate)
                wf.writeframes(audio_int16.tobytes())
            
            return filepath

        except Exception as e:
            print(f"Error saving voice: {e}")
            return None
    
    # Maximum file size for voice files (50 MB)
    MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
    
    def load_voice_file(self, filepath: str) -> Tuple[Optional[np.ndarray], Optional[int], Optional[str]]:
        """Load a voice file (WAV or MP3).
        
        Args:
            filepath: Path to the audio file
            
        Returns:
            Tuple of (audio_data, sample_rate, error_message) or (None, None, None) if failed
        """
        if not os.path.exists(filepath):
            return None, None, f"File not found: {filepath}"
        
        # Check file size to prevent memory exhaustion
        try:
            file_size = os.path.getsize(filepath)
            if file_size > self.MAX_FILE_SIZE_BYTES:
                return None, None, f"File too large ({file_size / 1024 / 1024:.1f} MB). Maximum: {self.MAX_FILE_SIZE_BYTES / 1024 / 1024:.0f} MB"
            if file_size == 0:
                return None, None, "File is empty"
        except OSError as e:
            return None, None, f"Cannot access file: {str(e)}"
        
        # Check file extension
        if not filepath.endswith('.wav') and not filepath.endswith('.mp3'):
            supported_formats = "WAV, MP3"
            ext = os.path.splitext(filepath)[1].lower() if filepath else "unknown"
            return None, None, f"Unsupported file format: '{ext}'. Supported formats: {supported_formats}"
        
        # Validate file magic bytes to ensure actual audio format
        if not self._validate_audio_magic_bytes(filepath):
            return None, None, "Invalid audio file content. File may be corrupted or not a valid audio file."
        
        try:
            if filepath.endswith('.wav'):
                audio_data, sample_rate = self._load_wav(filepath)
                return audio_data, sample_rate, None
            elif filepath.endswith('.mp3'):
                audio_data, sample_rate = self._load_mp3(filepath)
                return audio_data, sample_rate, None
            else:
                return None, None, "Unknown file format error"
        except Exception as e:
            return None, None, f"Error loading file: {str(e)}"
    
    def _validate_audio_magic_bytes(self, filepath: str) -> bool:
        """Validate file content by checking magic bytes (file signature).
        
        Args:
            filepath: Path to the file
            
        Returns:
            True if valid, False otherwise
        """
        try:
            with open(filepath, 'rb') as f:
                header = f.read(12)
            
            if len(header) < 4:
                return False
            
            # WAV file signature: "RIFF" followed by file size, then "WAVE"
            if header[:4] == b'RIFF' and header[8:12] == b'WAVE':
                return True
            
            # MP3 files start with ID3 tag or sync word
            # ID3v2 starts with "ID3"
            if header[:3] == b'ID3':
                return True
            
            # MP3 sync word: 0xFF followed by 0xE? or 0xF?
            if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
                return True
            
            # Not a recognized audio format
            return False
            
        except Exception:
            # If we can't read/validate, be conservative and reject
            return False
    
    def _load_wav(self, filepath: str) -> Tuple[np.ndarray, int]:
        """Load a WAV file."""
        with wave.open(filepath, 'rb') as wf:
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            audio_data = np.frombuffer(frames, dtype=np.int16)
            audio_float = audio_data.astype(np.float32) / 32767.0
        
        return audio_float, sample_rate
    
    def _load_mp3(self, filepath: str) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Load an MP3 file."""
        try:
            # Try using soundfile first (better for mp3)
            import soundfile as sf
            audio_data, sample_rate = sf.read(filepath)
            
            # Convert to mono if stereo
            if len(audio_data.shape) > 1:
                audio_data = audio_data.mean(axis=1)
            
            # Convert to float32 if needed
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            return audio_data, sample_rate
            
        except ImportError:
            # Fallback: convert mp3 to wav using pydub
            try:
                from pydub import AudioSegment
                audio = AudioSegment.from_mp3(filepath)
                audio = audio.set_frame_rate(self.TARGET_SAMPLE_RATE)
                audio_array = np.array(audio.get_array_of_samples(), dtype=np.float32)
                audio_array = audio_array / (2**15)  # Convert to float
                return audio_array, self.TARGET_SAMPLE_RATE
            except Exception as e:
                print(f"Error loading MP3: {e}")
                return None, None
    
    def _resample_audio(self, audio_data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to target sample rate.
        
        Args:
            audio_data: Original audio data
            orig_sr: Original sample rate
            target_sr: Target sample rate
            
        Returns:
            Resampled audio data
        """
        if orig_sr == target_sr:
            return audio_data
        
        try:
            from scipy import signal
            
            # Calculate the number of samples after resampling
            num_samples = int(len(audio_data) * target_sr / orig_sr)
            
            # Resample using scipy
            resampled = signal.resample(audio_data, num_samples)
            
            return resampled
            
        except Exception as e:
            print(f"Error resampling audio: {e}")
            # Return original if resampling fails
            return audio_data
    
    def _sanitize_filename(self, name: str) -> str:
        """Sanitize a string for use as a filename.
        
        Args:
            name: Original name
            
        Returns:
            Sanitized name
        """
        # Remove invalid characters
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            name = name.replace(char, '_')
        
        # Remove leading/trailing spaces and dots
        name = name.strip(' .')
        
        # Prevent path traversal - remove any path components
        name = os.path.basename(name)
        
        # Reject empty names after sanitization
        if not name:
            return None
        
        # Limit length
        if len(name) > 50:
            name = name[:50]
        
        # Only allow alphanumeric, underscore, and hyphen
        import re
        name = re.sub(r'[^a-zA-Z0-9_\-]', '', name)
        
        return name if name else None
    
    def delete_voice(self, voice_name: str) -> bool:
        """Delete a custom voice file.
        
        Args:
            voice_name: Name of the voice to delete
            
        Returns:
            True if deleted, False if failed
        """
        sanitized_name = self._sanitize_filename(voice_name)
        if not sanitized_name:
            return False

        base_dir = os.path.realpath(self.custom_voices_dir)
        filepath = os.path.realpath(os.path.join(self.custom_voices_dir, f"{sanitized_name}.wav"))
        if not filepath.startswith(base_dir + os.sep):
            return False
        
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
                # remove metadata file if present
                meta_path = os.path.realpath(os.path.join(self.custom_voices_dir, f"{sanitized_name}.json"))
                try:
                    if meta_path.startswith(base_dir + os.sep) and os.path.exists(meta_path):
                        os.remove(meta_path)
                except Exception:
                    pass
                return True
            except Exception as e:
                print(f"Error deleting voice: {e}")
                return False
        
        return False
    
    def validate_audio(self, audio_data: np.ndarray, sample_rate: int) -> Tuple[bool, str, list, dict]:
        """Validate that audio is suitable for voice cloning.

        Args:
            audio_data: Audio data to validate
            sample_rate: Sample rate

        Returns:
            Tuple of (is_valid, validation_message, warnings, metadata)
        """
        analysis = self.analyze_audio(audio_data, sample_rate)
        # Return expanded tuple so callers can display warnings/metadata without
        # treating non-fatal warnings (like clipping) as errors.
        return (
            bool(analysis.get("is_valid", False)),
            analysis.get("validation_message", ""),
            analysis.get("warnings", []),
            analysis.get("metadata", {}),
        )

    def analyze_audio(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, object]:
        """Analyze audio quality and return a reusable metrics payload."""
        if audio_data is None or len(audio_data) == 0:
            return {
                "is_valid": False,
                "validation_message": "Audio is empty",
                "duration_seconds": 0.0,
                "rms": 0.0,
                "peak": 0.0,
                "peak_dbfs": None,
                "rms_dbfs": None,
                "loudness_label": "Silent",
                "quality_summary": "No audio captured",
                "recommendation": "Retry and speak clearly into the microphone.",
                "warnings": ["No audio captured"],
                "sample_count": 0,
            }

        audio_float = np.asarray(audio_data, dtype=np.float32)
        duration = len(audio_float) / sample_rate
        rms = float(np.sqrt(np.mean(audio_float ** 2)))
        peak = float(np.max(np.abs(audio_float)))
        rms_dbfs = self._to_dbfs(rms)
        peak_dbfs = self._to_dbfs(peak)

        warnings = []
        is_valid = True
        validation_message = "OK"
        metadata = {"is_clipped": False}

        if duration < self.MIN_DURATION:
            is_valid = False
            validation_message = f"Audio too short ({duration:.1f}s). Minimum: {self.MIN_DURATION}s"
            warnings.append("Recording is too short for cloning")
        elif duration > self.MAX_DURATION:
            is_valid = False
            validation_message = f"Audio too long ({duration:.1f}s). Maximum: {self.MAX_DURATION}s"
            warnings.append("Recording is longer than the supported limit")

        if rms < 0.01:
            is_valid = False
            validation_message = "Recording needs another take"
            warnings.append("Signal level is too low")

        if peak > 0.99:
            # Do not treat clipping as a hard validation failure. Keep it as a
            # warning and surface it to the caller via `warnings` and
            # `metadata` so the UI can show a non-blocking notice.
            warnings.append("Peak level indicates clipping")
            metadata["is_clipped"] = True

        loudness_label = self._classify_loudness(rms)
        quality_summary, recommendation = self._build_quality_feedback(is_valid, warnings, loudness_label)

        result = {
            "is_valid": is_valid,
            "validation_message": validation_message,
            "duration_seconds": duration,
            "rms": rms,
            "peak": peak,
            "peak_dbfs": peak_dbfs,
            "rms_dbfs": rms_dbfs,
            "loudness_label": loudness_label,
            "quality_summary": quality_summary,
            "recommendation": recommendation,
            "warnings": warnings,
            "sample_count": int(len(audio_float)),
            "metadata": metadata,
        }

        return result

    def _to_dbfs(self, value: float) -> Optional[float]:
        """Convert a normalized amplitude value to dBFS."""
        if value <= 0:
            return None
        return float(20 * np.log10(value))

    def _classify_loudness(self, rms: float) -> str:
        """Return a simple descriptive loudness label for the UI report."""
        if rms < 0.01:
            return "Silent"
        if rms < 0.03:
            return "Very quiet"
        if rms < 0.08:
            return "Quiet"
        if rms < 0.18:
            return "Balanced"
        if rms < 0.3:
            return "Strong"
        return "Very loud"

    def _build_quality_feedback(self, is_valid: bool, warnings: list, loudness_label: str) -> Tuple[str, str]:
        """Build a short summary and next-step recommendation for recording review."""
        if is_valid:
            if loudness_label in {"Balanced", "Strong"}:
                return (
                    "Recording looks healthy for voice cloning.",
                    "You can save this take, or retry if you want a cleaner performance.",
                )
            return (
                "Recording passes validation, but the level could be improved.",
                "You can save this take, but moving closer to the microphone may help.",
            )

        if warnings:
            return (
                "Recording needs another take before saving.",
                "Retry and keep the mic level steady while reading the sample text clearly.",
            )

        return (
            "Recording needs another take before saving.",
            "Retry and speak clearly into the microphone.",
        )


# Singleton instance
_recorder = None

def get_recorder() -> VoiceRecorder:
    """Get the singleton VoiceRecorder instance."""
    global _recorder
    if _recorder is None:
        _recorder = VoiceRecorder()
    return _recorder
