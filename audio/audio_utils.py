import glob
import os
import time
from typing import List, Optional

import numpy as np

from config.app_paths import get_app_base_dir


TEMP_AUDIO_DIRNAME = "temp"


def ensure_temp_audio_dir(base_dir: Optional[str] = None) -> str:
    if base_dir is None:
        base_dir = get_app_base_dir()

    temp_dir = os.path.join(base_dir, TEMP_AUDIO_DIRNAME)
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def resolve_generated_audio_path(
    base_dir: str,
    temp_dir: str,
    generation_report: Optional[dict],
    file_pattern: str,
) -> Optional[str]:
    if generation_report and generation_report.get("filename"):
        generated_name = generation_report["filename"]
        candidate_paths = []

        if os.path.isabs(generated_name):
            candidate_paths.append(generated_name)
        else:
            candidate_paths.append(os.path.join(base_dir, generated_name))
            candidate_paths.append(os.path.join(temp_dir, generated_name))
            candidate_paths.append(os.path.join(temp_dir, os.path.basename(generated_name)))

        for candidate_path in candidate_paths:
            if os.path.exists(candidate_path):
                return candidate_path

    output_files = sorted(
        [path for path in glob.glob(os.path.join(temp_dir, file_pattern)) if os.path.exists(path)],
        key=os.path.getmtime,
        reverse=True,
    )
    if output_files:
        return output_files[0]

    return None


def create_silence(sample_rate: int, duration: float = 0.25) -> np.ndarray:
    samples = int(duration * sample_rate)
    return np.zeros(samples, dtype=np.float32)


def apply_fade(audio: np.ndarray, sample_rate: int = 24000, fade_duration: float = 0.01) -> np.ndarray:
    fade_samples = int(fade_duration * sample_rate)
    fade_samples = min(fade_samples, len(audio) // 4)
    if fade_samples < 10:
        return audio

    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)
    audio[:fade_samples] = audio[:fade_samples] * fade_in
    audio[-fade_samples:] = audio[-fade_samples:] * fade_out
    return audio


def normalize_audio(audio: np.ndarray, target_level: float = 0.2) -> np.ndarray:
    if audio is None or len(audio) == 0:
        return audio

    audio = np.clip(audio, -1.0, 1.0)
    rms = np.sqrt(np.mean(audio ** 2))
    if rms > 0:
        audio = audio * (target_level / rms)
    return np.clip(audio, -1.0, 1.0)


def stitch_audio_segments(
    segments: List[np.ndarray],
    sample_rate: int,
    silence_duration: float = 0.0,
    fade_duration: float = 0.01,
) -> np.ndarray:
    prepared_segments = [np.asarray(segment, dtype=np.float32) for segment in segments if segment is not None and len(segment) > 0]
    if not prepared_segments:
        return np.array([], dtype=np.float32)

    stitched_parts = []
    silence = create_silence(sample_rate, silence_duration) if silence_duration > 0 else None
    for index, segment in enumerate(prepared_segments):
        stitched_parts.append(segment)
        if silence is not None and index < len(prepared_segments) - 1:
            stitched_parts.append(silence.copy())

    stitched_audio = np.concatenate(stitched_parts).astype(np.float32)
    return apply_fade(stitched_audio, sample_rate=sample_rate, fade_duration=fade_duration)


def save_audio_file(audio: np.ndarray, filepath: str, sample_rate: int) -> bool:
    """Save audio data to a WAV file with path validation.
    
    Args:
        audio: Audio data as numpy array
        filepath: Destination file path
        sample_rate: Sample rate
        
    Returns:
        True if saved successfully, False otherwise
    """
    # Validate and sanitize the output filepath
    if not filepath:
        print("Error: No filepath provided")
        return False
    
    # Get absolute path and prevent directory traversal
    try:
        abs_filepath = os.path.abspath(filepath)
    except Exception as e:
        print(f"Error: Invalid filepath: {e}")
        return False
    
    # Check for path traversal attempts
    filepath_basename = os.path.basename(abs_filepath)
    if not filepath_basename or filepath_basename.startswith('.'):
        print("Error: Invalid filename")
        return False
    
    # Verify the directory exists and is writable
    directory = os.path.dirname(abs_filepath)
    if directory and not os.path.exists(directory):
        try:
            os.makedirs(directory, exist_ok=True)
        except Exception as e:
            print(f"Error: Cannot create directory: {e}")
            return False
    
    if directory and not os.access(directory, os.W_OK):
        print(f"Error: Directory is not writable: {directory}")
        return False
    
    try:
        from scipy.io.wavfile import write

        audio_int16 = (audio * 32767).astype(np.int16)
        write(abs_filepath, sample_rate, audio_int16)
        return True
    except Exception as error:
        print(f"Error saving audio: {error}")
        return False


def play_audio_file(
    audio: np.ndarray,
    sample_rate: int,
    stop_flag_owner: Optional[object] = None,
    start_frame: int = 0,
    progress_callback=None,
):
    if stop_flag_owner is not None:
        setattr(stop_flag_owner, "_playback_stopped", False)
        if not hasattr(stop_flag_owner, "_playback_paused"):
            setattr(stop_flag_owner, "_playback_paused", False)

    p = None
    stream = None
    try:
        import pyaudio

        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32767.0

        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)
        total_frames = len(audio_int16)
        start_frame = max(0, min(int(start_frame or 0), total_frames))

        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            output=True,
            frames_per_buffer=2048,
        )

        chunk_size = 2048
        last_reported_progress = -1.0
        played_frames = start_frame

        if progress_callback is not None:
            progress_callback(played_frames, total_frames)

        for i in range(start_frame, total_frames, chunk_size):
            if stop_flag_owner is not None and getattr(stop_flag_owner, "_playback_stopped", False):
                break

            while stop_flag_owner is not None and getattr(stop_flag_owner, "_playback_paused", False):
                if getattr(stop_flag_owner, "_playback_stopped", False):
                    break
                time.sleep(0.03)

            if stop_flag_owner is not None and getattr(stop_flag_owner, "_playback_stopped", False):
                break

            chunk = audio_int16[i:i + chunk_size]
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)), mode="constant")
            stream.write(chunk.tobytes())
            played_frames = min(i + chunk_size, total_frames)

            if progress_callback is not None:
                progress = 0.0 if total_frames == 0 else played_frames / total_frames
                if progress - last_reported_progress >= 0.01 or played_frames >= total_frames:
                    last_reported_progress = progress
                    progress_callback(played_frames, total_frames)

        if progress_callback is not None:
            progress_callback(played_frames, total_frames)

        return {
            "success": True,
            "stopped": bool(stop_flag_owner is not None and getattr(stop_flag_owner, "_playback_stopped", False)),
            "played_frames": played_frames,
            "total_frames": total_frames,
        }
    except Exception as error:
        print(f"Error playing audio: {error}")
        return {
            "success": False,
            "stopped": bool(stop_flag_owner is not None and getattr(stop_flag_owner, "_playback_stopped", False)),
            "played_frames": max(0, int(start_frame or 0)),
            "total_frames": len(audio) if audio is not None else 0,
        }
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if p is not None:
            try:
                p.terminate()
            except Exception:
                pass