import re
import os
from typing import List

from config.app_paths import get_app_base_dir
from audio.audio_utils import ensure_temp_audio_dir


try:
    import nltk
    NLTK_AVAILABLE = True
except ImportError:
    nltk = None
    NLTK_AVAILABLE = False


DEFAULT_TTS_CHUNK_LENGTH = 500
DEFAULT_TTS_MAX_SENTENCE_CHARS = 2000
NLTK_DATA_SUBDIR = "nltk_data"
ESTIMATED_CHARS_PER_TOKEN = 4

# Maximum text length limits to prevent DoS
MAX_INPUT_TEXT_LENGTH = 50000  # 50,000 characters
MAX_CHUNK_COUNT = 50  # Maximum number of chunks to process


def get_app_nltk_data_dir() -> str:
    base_dir = get_app_base_dir()
    temp_dir = ensure_temp_audio_dir(base_dir)
    nltk_data_dir = os.path.join(temp_dir, NLTK_DATA_SUBDIR)
    os.makedirs(nltk_data_dir, exist_ok=True)
    return nltk_data_dir


def ensure_nltk_data() -> None:
    if not NLTK_AVAILABLE:
        return

    nltk_data_dir = get_app_nltk_data_dir()
    if nltk_data_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_data_dir)

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", download_dir=nltk_data_dir, quiet=True)
        except Exception:
            pass


def sanitize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def estimate_token_count(text: str, chars_per_token: int = ESTIMATED_CHARS_PER_TOKEN) -> int:
    """Estimate token count using a lightweight chars-per-token heuristic."""
    sanitized = sanitize_text(text)
    if not sanitized:
        return 0
    divisor = max(int(chars_per_token), 1)
    return int(len(sanitized) / divisor)


def simple_sentence_split(text: str) -> List[str]:
    return re.split(r"(?<=[.!?])\s+", text)


def split_long_sentence(sentence: str, max_length: int = 2000) -> List[str]:
    if len(sentence) <= max_length:
        return [sentence]

    chunks = []
    search_slice = sentence[:max_length]
    split_pos = -1
    boundary_chars = {".", "!", "?"}
    search_start = max(0, len(search_slice) - 100)

    for i in range(len(search_slice) - 1, search_start - 1, -1):
        if search_slice[i] in boundary_chars:
            split_pos = i
            break

    if split_pos > 0:
        chunk = sentence[:split_pos].strip()
        remainder = sentence[split_pos:].strip()
        if chunk:
            chunks.append(chunk)
        if remainder:
            chunks.extend(split_long_sentence(remainder, max_length))
        return chunks

    words = sentence.split()
    current_chunk = []
    current_length = 0

    for word in words:
        if current_length + len(word) + 1 <= max_length:
            current_chunk.append(word)
            current_length += len(word) + 1
        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_length = len(word) + 1

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks if chunks else [sentence[:max_length]]


def split_into_sentences(text: str, chunk_length: int = 500) -> List[str]:
    if not text or not text.strip():
        return []

    text = sanitize_text(text)
    sentences = [sentence.strip() for sentence in simple_sentence_split(text) if sentence.strip()]
    if not sentences:
        return []

    chunks = []
    current_chunk = ""
    for sentence in sentences:
        test_chunk = f"{current_chunk} {sentence}" if current_chunk else sentence
        if len(test_chunk) <= chunk_length:
            current_chunk = test_chunk
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def prepare_tts_chunks(
    text: str,
    chunk_length: int = DEFAULT_TTS_CHUNK_LENGTH,
    max_chars_per_sentence: int = DEFAULT_TTS_MAX_SENTENCE_CHARS,
) -> List[str]:
    text = sanitize_text(text)
    if not text:
        return []

    chunks = []
    for sentence_chunk in split_into_sentences(text, chunk_length=chunk_length):
        if len(sentence_chunk) > max_chars_per_sentence:
            chunks.extend(split_long_sentence(sentence_chunk, max_length=max_chars_per_sentence))
        else:
            chunks.append(sentence_chunk)

    return [chunk for chunk in chunks if chunk and chunk.strip()]


def validate_input_text(text: str) -> tuple:
    """Validate input text for TTS generation.
    
    Args:
        text: Input text to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not text or not text.strip():
        return False, "Text is empty"
    
    text_length = len(text)
    if text_length > MAX_INPUT_TEXT_LENGTH:
        return False, f"Text too long ({text_length} chars). Maximum: {MAX_INPUT_TEXT_LENGTH} chars"
    
    # Check estimated chunk count
    chunks = prepare_tts_chunks(text)
    if len(chunks) > MAX_CHUNK_COUNT:
        return False, f"Text would generate too many chunks ({len(chunks)}). Maximum: {MAX_CHUNK_COUNT} chunks"
    
    return True, ""
