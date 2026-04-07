import os
from typing import Optional

from config.app_paths import get_voices_dir, get_custom_voices_dir


# Default hardcoded voices kept as a fallback / baseline for gender assignments.
DEFAULT_ALL_VOICES = {
    "Abigail": {"gender": "female", "filename": "Abigail.wav"},
    "Alice": {"gender": "female", "filename": "Alice.wav"},
    "Cora": {"gender": "female", "filename": "Cora.wav"},
    "Elena": {"gender": "female", "filename": "Elena.wav"},
    "Emily": {"gender": "female", "filename": "Emily.wav"},
    "Gianna": {"gender": "female", "filename": "Gianna.wav"},
    "Jade": {"gender": "female", "filename": "Jade.wav"},
    "Layla": {"gender": "female", "filename": "Layla.wav"},
    "Olivia": {"gender": "female", "filename": "Olivia.wav"},
    "Taylor": {"gender": "female", "filename": "Taylor.wav"},
    "Adrian": {"gender": "male", "filename": "Adrian.wav"},
    "Alexander": {"gender": "male", "filename": "Alexander.wav"},
    "Austin": {"gender": "male", "filename": "Austin.wav"},
    "Axel": {"gender": "male", "filename": "Axel.wav"},
    "Connor": {"gender": "male", "filename": "Connor.wav"},
    "Eli": {"gender": "male", "filename": "Eli.wav"},
    "Everett": {"gender": "male", "filename": "Everett.wav"},
    "Gabriel": {"gender": "male", "filename": "Gabriel.wav"},
    "Henry": {"gender": "male", "filename": "Henry.wav"},
    "Ian": {"gender": "male", "filename": "Ian.wav"},
    "Jeremiah": {"gender": "male", "filename": "Jeremiah.wav"},
    "Jordan": {"gender": "male", "filename": "Jordan.wav"},
    "Julian": {"gender": "male", "filename": "Julian.wav"},
    "Leonardo": {"gender": "male", "filename": "Leonardo.wav"},
    "Michael": {"gender": "male", "filename": "Michael.wav"},
    "Miles": {"gender": "male", "filename": "Miles.wav"},
    "Ryan": {"gender": "male", "filename": "Ryan.wav"},
    "Thomas": {"gender": "male", "filename": "Thomas.wav"},
}


def _scan_voice_files(base_dir: str = None, extensions=('.wav', '.mp3')):
    """Return a mapping of voice_id -> (filename, source) for files on disk.

    Searches both built-in and custom voice directories.
    """
    voices = {}
    try:
        voices_dir = get_voices_dir(base_dir)
    except Exception:
        voices_dir = os.path.join(base_dir or os.getcwd(), "asset", "voices")

    custom_dir = None
    try:
        custom_dir = get_custom_voices_dir(base_dir)
    except Exception:
        custom_dir = os.path.join(base_dir or os.getcwd(), "asset", "custom_voices")

    for folder, source in ((voices_dir, "builtin"),):
        if not folder or not os.path.isdir(folder):
            continue
        for filename in os.listdir(folder):
            if not any(filename.lower().endswith(ext) for ext in extensions):
                continue
            voice_id = os.path.splitext(filename)[0]
            # If a duplicate basename exists, prefer custom over builtin (overwrite)
            voices[voice_id] = {"filename": filename, "source": source}
    return voices


def load_voices(base_dir: str = None):
    """Load voices from disk, preserving genders from DEFAULT_ALL_VOICES where possible.

    Returns an ALL_VOICES mapping compatible with the rest of the codebase.
    """
    scanned = _scan_voice_files(base_dir)
    all_voices = {}
    # Preserve gender for known voice ids; default to 'female' for new ones.
    for voice_id, info in scanned.items():
        filename = info.get("filename")
        if voice_id in DEFAULT_ALL_VOICES:
            gender = DEFAULT_ALL_VOICES[voice_id].get("gender", "female")
        else:
            gender = "female"
        all_voices[voice_id] = {"gender": gender, "filename": filename}

    # If nothing found on disk, fallback to defaults so older behavior remains.
    if not all_voices:
        return dict(DEFAULT_ALL_VOICES)

    return all_voices


# Build the runtime voice mapping from disk (or fallback)
ALL_VOICES = load_voices()

# Group by gender into VOICES mapping (voice_id -> filename)
VOICES = {
    "male": {
        voice_id: voice_info["filename"]
        for voice_id, voice_info in ALL_VOICES.items()
        if voice_info.get("gender") == "male"
    },
    "female": {
        voice_id: voice_info["filename"]
        for voice_id, voice_info in ALL_VOICES.items()
        if voice_info.get("gender") == "female"
    },
}


# Helper functions (defined before use)
def _group_voices_by_gender(voices_by_name):
    """Group voices by gender."""
    grouped = {"male": {}, "female": {}}
    for voice_id, voice_info in voices_by_name.items():
        gender = voice_info.get("gender")
        filename = voice_info.get("filename")
        if gender in grouped and filename:
            grouped[gender][voice_id] = filename
    return grouped


def _build_display_names(voices_by_gender, label_suffix: str = ""):
    """Build display names for voices."""
    suffix = f" ({label_suffix})" if label_suffix else ""
    return {
        gender: {voice_id: f"{gender.title()} - {voice_id}{suffix}" for voice_id in voices}
        for gender, voices in voices_by_gender.items()
    }


def _ordered_display_list(display_names_by_gender):
    """Create ordered list of voice display names."""
    ordered = []
    for gender in ("female", "male"):
        for voice_id in sorted(display_names_by_gender.get(gender, {}).keys()):
            ordered.append(display_names_by_gender[gender][voice_id])
    return ordered


POLISH_VOICES = {}

BRITISH_VOICES = {
    "James": {"gender": "male", "filename": "Adrian.wav"},
    "William": {"gender": "male", "filename": "Alexander.wav"},
    "George": {"gender": "male", "filename": "Austin.wav"},
    "Charles": {"gender": "male", "filename": "Axel.wav"},
    "Oliver": {"gender": "male", "filename": "Connor.wav"},
    "Harry": {"gender": "male", "filename": "Eli.wav"},
    "Henry": {"gender": "male", "filename": "Henry.wav"},
    "Thomas": {"gender": "male", "filename": "Thomas.wav"},
    "Edward": {"gender": "male", "filename": "Everett.wav"},
    "Jack": {"gender": "male", "filename": "Gabriel.wav"},
    "Daniel": {"gender": "male", "filename": "Ian.wav"},
    "Michael": {"gender": "male", "filename": "Michael.wav"},
    "Charlotte": {"gender": "female", "filename": "Abigail.wav"},
    "Amelia": {"gender": "female", "filename": "Alice.wav"},
    "Victoria": {"gender": "female", "filename": "Cora.wav"},
    "Elizabeth": {"gender": "female", "filename": "Elena.wav"},
    "Emily": {"gender": "female", "filename": "Emily.wav"},
    "Sophie": {"gender": "female", "filename": "Gianna.wav"},
    "Grace": {"gender": "female", "filename": "Jade.wav"},
    "Lily": {"gender": "female", "filename": "Layla.wav"},
    "Olivia": {"gender": "female", "filename": "Olivia.wav"},
    "Emma": {"gender": "female", "filename": "Taylor.wav"},
}

def _short_display_name_from_voice_id(voice_id: str) -> str:
    # If voice ids include a country/lang prefix like 'en_amy' or 'de_eva',
    # return only the part after the first underscore, title-cased.
    if "_" in voice_id:
        name = voice_id.split("_", 1)[1]
    else:
        name = voice_id
    # replace remaining underscores with spaces and title-case
    return name.replace("_", " ").title()


# Mapping from common two-letter language codes to human-friendly names.
# Used for labeling custom-recorded voices in the UI.
LANG_CODE_TO_NAME = {
    "en": "English",
    "pl": "Polish",
    "es": "Spanish",
    "de": "German",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "sv": "Swedish",
    "tr": "Turkish",
    # Some code variants (short/legacy) map to country names
    "jp": "Japan",
}


def get_language_name(code: str) -> str:
    """Return a human-friendly language name for a given code.

    If the code is unknown, return the code itself.
    """
    if not code:
        return ""
    return LANG_CODE_TO_NAME.get(code.lower(), code)


VOICE_DISPLAY_NAMES = {
    gender: {voice_id: _short_display_name_from_voice_id(voice_id) for voice_id in voices}
    for gender, voices in VOICES.items()
}

# Pre-computed voice groupings
POLISH_VOICES_BY_GENDER = _group_voices_by_gender(POLISH_VOICES)
BRITISH_VOICES_BY_GENDER = _group_voices_by_gender(BRITISH_VOICES)

POLISH_VOICE_DISPLAY_NAMES = _build_display_names(POLISH_VOICES_BY_GENDER, "Polish")
BRITISH_VOICE_DISPLAY_NAMES = _build_display_names(BRITISH_VOICES_BY_GENDER, "British")


def build_voice_dropdown_state(lang_code: str = None):
    """Return a flat, alphabetical list of available voices and a mapping to (gender, voice_id).

    This loader reads the runtime `VOICE_DISPLAY_NAMES` and returns a simple alphabetical
    list (no language/group separators) to reflect files present in `asset/voices`.
    """
    entries = []
    voice_display_to_info = {}

    # Support alternate/legacy language prefixes (e.g., 'jp' vs 'ja')
    LANG_CODE_ALIASES = {
        "ja": {"jp"},
        "jp": {"ja"},
        "zh": {"cn"},
        "cn": {"zh"},
    }

    for gender in ("female", "male"):
        for voice_id in VOICE_DISPLAY_NAMES.get(gender, {}).keys():
            if lang_code:
                # Expect voice_id like 'en_amy' where prefix before '_' is language code
                prefix = voice_id.split("_", 1)[0] if "_" in voice_id else ""
                allowed_prefixes = {lang_code}
                allowed_prefixes.update(LANG_CODE_ALIASES.get(lang_code, set()))
                if prefix not in allowed_prefixes:
                    continue
            entries.append((voice_id, gender))

    # Sort alphabetically by voice id
    entries.sort(key=lambda x: x[0].lower())

    all_voice_names = []
    for voice_id, gender in entries:
        display_name = VOICE_DISPLAY_NAMES[gender][voice_id]
        all_voice_names.append(display_name)
        voice_display_to_info[display_name] = (gender, voice_id)

    return all_voice_names, voice_display_to_info


def get_builtin_voice_sections():
    """Return built-in voice sections for the popup.

    Returns a single section without a visible title (empty string) where
    each voice entry is prefixed with its language code (e.g. "en — Amy").
    This keeps the popup compact while showing the source language for
    each voice file.
    """
    all_voice_names, display_to_info = build_voice_dropdown_state(None)

    prefixed = []
    for display in all_voice_names:
        info = display_to_info.get(display)
        if info:
            gender, voice_id = info
            prefix = voice_id.split("_", 1)[0] if "_" in voice_id else ""
            if prefix:
                # Show human-friendly language name (e.g., 'Japanese — Amy')
                lang_name = get_language_name(prefix) or prefix
                prefixed.append(f"{lang_name} — {display}")
            else:
                prefixed.append(display)
        else:
            prefixed.append(display)

    return [("", prefixed)]


def get_voice_audio_path(base_dir: str, voice_gender: str, voice_id: str) -> Optional[str]:
    polish_voice = POLISH_VOICES.get(voice_id)
    if polish_voice:
        voice_filename = polish_voice.get("filename", "")
        folder = polish_voice.get("folder", "polish_voices")
        polish_path = os.path.join(base_dir, "asset", folder, voice_filename)
        if os.path.exists(polish_path):
            return polish_path

    british_voice = BRITISH_VOICES.get(voice_id)
    if british_voice:
        voice_filename = british_voice.get("filename", "")
        british_path = os.path.join(base_dir, "asset", "voices", voice_filename)
        if os.path.exists(british_path):
            return british_path

    voice_filename = VOICES.get(voice_gender, {}).get(voice_id, "")
    if not voice_filename:
        return None

    possible_paths = [
        os.path.join(base_dir, "asset", "voices", voice_filename),
        os.path.join(base_dir, "asset", voice_filename),
        os.path.join(base_dir, "voices", voice_filename),
    ]
    for full_path in possible_paths:
        if os.path.exists(full_path):
            return full_path
    return None


def get_voice_display_name(gender: str, voice_id: str) -> str:
    return VOICE_DISPLAY_NAMES.get(gender, {}).get(voice_id, voice_id)
