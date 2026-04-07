#!/bin/bash
# Run Chatterbox TTS UI
cd "$(dirname "$0")"

# Use venv with Python 3.13 (required for mlx packages)
source venv/bin/activate

# Install required packages if not already installed
pip install nltk customtkinter scipy pyaudio soundfile sounddevice numpy pillow 2>/dev/null

# Run the UI
python3.13 -m ui.ui_main "$@"
