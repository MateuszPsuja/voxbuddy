"""
Chatterbox TTS - Main UI Application
A desktop application for Chatterbox-Multilingual TTS with 23+ language support.
Uses MLX (Apple Silicon) acceleration for all models.
"""

import customtkinter as ctk
from customtkinter import CTkImage

import multiprocessing
import warnings

# Configure multiprocessing to reduce semaphore leak warnings
# Set start method to 'spawn' for better cleanup on macOS
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set

from PIL import Image
import threading
import os
import signal
import atexit
import sys
from tkinter import Menu, TclError

from config.app_paths import get_asset_dir
from engines.mlx_chatterbox_engine import MLXChatterboxGenerator as ChatterboxGenerator, get_mlx_generator
from engines.mlx_qwen_engine import get_mlx_qwen_generator
from text.text_processing import prepare_tts_chunks
from audio.voice_recorder import get_recorder
from config.app_config import DEFAULT_TEXTS, MODEL_CONFIG, MODEL_LANGUAGES, MODEL_OPTIONS
from ui.ui_dialogs import GenerationPopup, PlaybackPopup, PopupDialog
from ui.ui_generation import GenerationMixin
from ui.ui_recording import RecordingMixin
from ui.ui_button_theme import apply_button_style, get_button_style
from ui.ui_voice_management import VoiceManagementMixin


class ChatterboxApp(VoiceManagementMixin, RecordingMixin, GenerationMixin, ctk.CTk):
    """
    Main application window for Chatterbox TTS.
    """
    
    # Appearance settings
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    LONG_TEXT_WORD_THRESHOLD = 40
    
    def __init__(self):
        super().__init__()
        
        # Configure window
        self.title("voxbuddy")
        self.resizable(False, False)
        # Center window on screen
        w, h = 1100, 900
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")
        
        # Initialize Chatterbox Generator
        self.generator = get_mlx_generator("chatterbox")
        
        # Initialize Voice Recorder
        self.voice_recorder = get_recorder()
        
        # State variables
        self.current_audio = None
        self.is_generating = False
        self.is_playing = False
        self._auto_long_text = False  # Auto mode for long text
        self._playback_popup_state = {
            "phase": "idle",
            "progress": 0.0,
            "elapsed_seconds": 0.0,
            "duration_seconds": 0.0,
            "sample_rate": 24000,
            "waveform_levels": [],
            "current_frame": 0,
            "session_id": 0,
            "closing": False,
        }
        
        # Custom voice state
        self._custom_voices = {}  # voice_name -> file_path
        self._current_custom_voice = None  # Currently selected custom voice path

        # Recording popup state
        self._recording_popup_state = None
        self._recording_popup_widgets = {}
        self._recording_visual_job = None
        self._recording_audio_lock = threading.Lock()
        self._text_context_menu = None
        
        # Initialize popup dialog
        self.popup_dialog = PopupDialog(self)
        
        # Initialize generation popup
        self.generation_popup = GenerationPopup(self)
        self.playback_popup = PlaybackPopup(self)
        
        # Create UI
        self._create_ui()
        
        # Load custom voices
        self._load_custom_voices()
        
        # Check model on startup
        self._check_model_on_startup()
    
    def _create_ui(self):
        """Create all UI components."""
        
        # Configure grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)  # Settings - fixed height
        self.grid_rowconfigure(2, weight=1)  # Chat - expandable
        self.grid_rowconfigure(3, weight=0)  # Buttons - fixed height
        
        # ===== Row 0: Header Section =====
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.header_frame.grid(row=0, column=0, padx=20, pady=(15, 10), sticky="ew")
        self.header_frame.grid_columnconfigure(0, weight=1)
        
        # Load VoxBuddy logo
        logo_path = os.path.join(get_asset_dir(), "png", "voxbuddy_logo.png")
        from PIL import Image
        self.logo_image = CTkImage(Image.open(logo_path), size=(280, 64))
        
        self.title_label = ctk.CTkLabel(
            self.header_frame,
            text="",
            image=self.logo_image
        )
        self.title_label.grid(row=0, column=0, padx=0, pady=10, sticky="w")
        
        # Model Selection
        self._selected_model = "Chatterbox MLX"
        self._model_generators = {}
        
        # Model Selection Label
        self.model_select_label = ctk.CTkLabel(
            self.header_frame,
            text="Model:",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.model_select_label.grid(row=0, column=1, padx=(10, 5), pady=10, sticky="e")
        
        # Model Selection Dropdown
        self.model_var = ctk.StringVar(value="Chatterbox MLX")
        self.model_dropdown = ctk.CTkOptionMenu(
            self.header_frame,
            variable=self.model_var,
            values=MODEL_OPTIONS,
            font=ctk.CTkFont(size=12),
            width=180,
            height=32,
            command=self._on_model_change
        )
        self.model_dropdown.grid(row=0, column=2, padx=5, pady=10, sticky="e")
        
        self.header_frame.grid_columnconfigure(2, weight=0)
        
        # ===== Row 1: Settings Section (Row 0) =====
        self.settings_frame = ctk.CTkFrame(self)
        self.settings_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.settings_frame.grid_columnconfigure(0, weight=1)
        self.settings_frame.grid_columnconfigure(1, weight=2)
        self.settings_frame.grid_columnconfigure(2, weight=2)
        self.settings_frame.grid_columnconfigure(3, weight=1)
        
        # --- Column 0: Language ---
        self.language_frame = ctk.CTkFrame(self.settings_frame)
        self.language_frame.grid(row=0, column=0, padx=(10, 5), pady=(10, 8), sticky="nsew")
        self.language_frame.grid_columnconfigure(0, weight=1)
        
        self.language_label = ctk.CTkLabel(
            self.language_frame,
            text="Language:",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.language_label.grid(row=0, column=0, padx=5, pady=(5, 2), sticky="w")
        
        # Get language display names for dropdown
        language_names = [name for name, code in ChatterboxGenerator.LANGUAGES]
        self.language_var = ctk.StringVar(value="English")  # Default: English
        self.language_dropdown = ctk.CTkOptionMenu(
            self.language_frame,
            variable=self.language_var,
            values=language_names,
            font=ctk.CTkFont(size=12),
            width=150,
            command=self._on_language_change
        )
        
        # Map display names to language codes
        self._display_to_language = {name: code for name, code in ChatterboxGenerator.LANGUAGES}
        self.language_dropdown.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        
        # --- Column 1-3: Voice Selection (spans columns 1-3 to fill width) ---
        self.voice_frame = ctk.CTkFrame(self.settings_frame)
        self.voice_frame.grid(row=0, column=1, padx=(5, 10), pady=(10, 8), sticky="nsew", columnspan=3)
        self.voice_frame.grid_columnconfigure(0, weight=1)
        
        self.voice_label = ctk.CTkLabel(
            self.voice_frame,
            text="Voice:",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.voice_label.grid(row=0, column=0, padx=5, pady=(5, 2), sticky="w")
        
        # Create single dropdown with all voices (Male and Female)
        self._init_voice_dropdown()
        self.voice_dropdown.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        
        # Voice cloning buttons (Load File / Record)
        self._create_voice_clone_buttons()
        
        # ===== Row 2: Settings Section (Row 1) =====
        # Use columns 0-3 for second row
        
        # --- Column 0-2: Voice Controls ---
        self.advanced_frame = ctk.CTkFrame(self.settings_frame)
        self.advanced_frame.grid(row=1, column=0, padx=(10, 5), pady=(5, 10), sticky="nsew", columnspan=3)
        
        self.advanced_label = ctk.CTkLabel(
            self.advanced_frame,
            text="Voice Controls:",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.advanced_label.grid(row=0, column=0, padx=5, pady=(5, 2), sticky="w")
        
        # Seed input
        self.seed_label = ctk.CTkLabel(self.advanced_frame, text="Seed:", font=ctk.CTkFont(size=12))
        self.seed_label.grid(row=1, column=0, padx=10, pady=(10, 0), sticky="w")
        self.seed_var = ctk.StringVar(value="42")
        self.seed_entry = ctk.CTkEntry(
            self.advanced_frame,
            textvariable=self.seed_var,
            width=70,
            height=28
        )
        self.seed_entry.grid(row=2, column=0, padx=10, pady=5, sticky="w")
        
        # Exaggeration slider (voice expressiveness)
        self.exag_label = ctk.CTkLabel(self.advanced_frame, text="Exaggeration:", font=ctk.CTkFont(size=12))
        self.exag_label.grid(row=1, column=1, padx=10, pady=(10, 0), sticky="w")
        self.exag_var = ctk.DoubleVar(value=0.5)
        self.exag_slider = ctk.CTkSlider(
            self.advanced_frame,
            from_=0.0,
            to=1.0,
            number_of_steps=10,
            variable=self.exag_var,
            width=80
        )
        self.exag_slider.grid(row=2, column=1, padx=10, pady=5, sticky="w")
        self.exag_value_label = ctk.CTkLabel(
            self.advanced_frame,
            text="0.5",
            font=ctk.CTkFont(size=12)
        )
        self.exag_value_label.grid(row=3, column=1, padx=10, pady=0, sticky="w")
        self.exag_slider.configure(command=self._on_exag_change)
        
        # CFG Weight slider
        self.cfg_label = ctk.CTkLabel(self.advanced_frame, text="CFG Weight:", font=ctk.CTkFont(size=12))
        self.cfg_label.grid(row=1, column=2, padx=10, pady=(10, 0), sticky="w")
        self.cfg_var = ctk.DoubleVar(value=0.5)
        self.cfg_slider = ctk.CTkSlider(
            self.advanced_frame,
            from_=0.0,
            to=1.0,
            number_of_steps=10,
            variable=self.cfg_var,
            width=80
        )
        self.cfg_slider.grid(row=2, column=2, padx=10, pady=5, sticky="w")
        self.cfg_value_label = ctk.CTkLabel(
            self.advanced_frame,
            text="0.5",
            font=ctk.CTkFont(size=12)
        )
        self.cfg_value_label.grid(row=3, column=2, padx=10, pady=0, sticky="w")
        self.cfg_slider.configure(command=self._on_cfg_change)
        
        # Temperature slider (affects creativity/consistency)
        self.temp_label = ctk.CTkLabel(self.advanced_frame, text="Temperature:", font=ctk.CTkFont(size=12))
        self.temp_label.grid(row=1, column=3, padx=10, pady=(10, 0), sticky="w")
        self.temp_var = ctk.DoubleVar(value=0.8)
        self.temp_slider = ctk.CTkSlider(
            self.advanced_frame,
            from_=0.05,
            to=2.0,
            number_of_steps=39,
            variable=self.temp_var,
            width=80
        )
        self.temp_slider.grid(row=2, column=3, padx=10, pady=5, sticky="w")
        self.temp_value_label = ctk.CTkLabel(
            self.advanced_frame,
            text="0.8",
            font=ctk.CTkFont(size=12)
        )
        self.temp_value_label.grid(row=3, column=3, padx=10, pady=0, sticky="w")
        self.temp_slider.configure(command=self._on_temp_change)
        
        # --- Text Processing (in column 3, row 1) ---
        self.long_text_frame = ctk.CTkFrame(self.settings_frame)
        self.long_text_frame.grid(row=1, column=3, padx=(5, 10), pady=(5, 10), sticky="nsew")
        
        self.long_text_label = ctk.CTkLabel(
            self.long_text_frame,
            text="Text Processing:",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.long_text_label.grid(row=0, column=0, padx=5, pady=(5, 2), sticky="w")
        
        # Word count and chunks label (combined)
        self.word_count_label = ctk.CTkLabel(
            self.long_text_frame,
            text="Words: 0 | Chunks: 0",
            font=ctk.CTkFont(size=12)
        )
        self.word_count_label.grid(row=1, column=0, padx=10, pady=5, sticky="w")
        
        # Silence duration slider
        self.silence_label = ctk.CTkLabel(self.long_text_frame, text="Silence (s):", font=ctk.CTkFont(size=12))
        self.silence_label.grid(row=3, column=0, padx=10, pady=(10, 0), sticky="w")
        self.silence_var = ctk.DoubleVar(value=0.25)
        self.silence_slider = ctk.CTkSlider(
            self.long_text_frame,
            from_=0.1,
            to=1.0,
            number_of_steps=9,
            variable=self.silence_var,
            width=80
        )
        self.silence_slider.grid(row=4, column=0, padx=10, pady=5, sticky="w")
        self.silence_value_label = ctk.CTkLabel(
            self.long_text_frame,
            text="0.25s",
            font=ctk.CTkFont(size=12)
        )
        self.silence_value_label.grid(row=5, column=0, padx=10, pady=0, sticky="w")
        self.silence_slider.configure(command=self._on_silence_change)
        
        # ===== Instruction Prompt Frame (for Qwen3-TTS) =====
        self.instruct_frame = ctk.CTkFrame(self.settings_frame)
        # Note: This frame is hidden by default and shown only when Qwen3-TTS is selected
        self.instruct_frame.grid(row=1, column=0, padx=(10, 10), pady=(5, 10), sticky="nsew", columnspan=3)
        
        self.instruct_label = ctk.CTkLabel(
            self.instruct_frame,
            text="Voice Instruction (Qwen3):",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.instruct_label.grid(row=0, column=0, padx=5, pady=(5, 2), sticky="w")
        
        # Instruction input field
        self.instruct_var = ctk.StringVar(value="")
        self.instruct_entry = ctk.CTkEntry(
            self.instruct_frame,
            textvariable=self.instruct_var,
            width=400,
            height=32,
            placeholder_text="e.g., 'Speak in a happy tone', 'Use angry expression', 'Talk slowly'"
        )
        self.instruct_entry.grid(row=1, column=0, padx=10, pady=5, sticky="w")
        
        # Instruction examples label
        self.instruct_examples_label = ctk.CTkLabel(
            self.instruct_frame,
            text="Examples: Happy, Sad, Angry, Slow, Fast, Confident, Gentle",
            font=ctk.CTkFont(size=12)
        )
        self.instruct_examples_label.grid(row=2, column=0, padx=10, pady=(0, 5), sticky="w")
        
        # Hide instruction frame by default
        self.instruct_frame.grid_remove()
        
        # ===== Row 2: Chat Window Section =====
        self.chat_frame = ctk.CTkFrame(self)
        self.chat_frame.grid(row=2, column=0, padx=20, pady=10, sticky="nsew")
        self.chat_frame.grid_rowconfigure(1, weight=1)
        self.chat_frame.grid_columnconfigure(0, weight=1)
        
        # Title and Clear button in same row, same column as text field
        self.text_label = ctk.CTkLabel(
            self.chat_frame,
            text="Text to generate:",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.text_label.grid(row=0, column=0, padx=10, pady=(10, 5), sticky="nw")
        
        # Clear button to clear the text input - same column (0), aligned right
        self.clear_btn = ctk.CTkButton(
            self.chat_frame,
            text="Clear",
            font=ctk.CTkFont(size=12),
            width=60,
            height=28,
            fg_color=get_button_style("danger")["fg_color"],
            hover_color=get_button_style("danger")["hover_color"],
            text_color=get_button_style("danger")["text_color"],
            command=self._clear_text
        )
        self.clear_btn.grid(row=0, column=0, padx=(0, 10), pady=(10, 5), sticky="ne")
        
        self.text_input = ctk.CTkTextbox(
            self.chat_frame,
            width=450,
            height=200,
            font=ctk.CTkFont(size=14)
        )
        self.text_input.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")
        self._bind_textbox_context_menu(self.text_input)
        
        # Bind text change to update word count
        self.text_input.bind("<<Modified>>", self._on_text_change)
        
        # Default text - longer sample for testing long text mode
        default_text = """There was once a hare who was friends with a tortoise. One day, he challenged the tortoise to a race. Seeing how slow the tortoise was going, the hare thought he'll win this easily. So he took a nap while the tortoise kept on going. When the hare woke up, he saw that the tortoise was already at the finish line. Much to his chagrin, the tortoise won the race while he was busy sleeping. This story teaches us that slow and steady wins the race. Never underestimate your opponents, and always stay focused on your goals. """
        self.text_input.insert("1.0", default_text)
        
        # Update initial word count (after text_input is created)
        self._update_word_count()
        
        # ===== Row 3: Bottom Action Buttons =====
        self.buttons_frame = ctk.CTkFrame(self)
        self.buttons_frame.grid(row=3, column=0, padx=20, pady=(10, 20), sticky="ew")
        self.buttons_frame.grid_columnconfigure((0, 1, 2), weight=1)
        
        # Generate button - generates audio only
        self.generate_btn = ctk.CTkButton(
            self.buttons_frame,
            text="Generate",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=50,
            fg_color=get_button_style("primary")["fg_color"],
            hover_color=get_button_style("primary")["hover_color"],
            text_color=get_button_style("primary")["text_color"],
            command=self._generate_audio
        )
        self.generate_btn.grid(row=0, column=0, padx=10, pady=15, sticky="ew")
        
        # Play/Stop button - plays or stops audio
        self.play_stop_btn = ctk.CTkButton(
            self.buttons_frame,
            text="Play",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=50,
            fg_color=get_button_style("playback")["fg_color"],
            hover_color=get_button_style("playback")["hover_color"],
            text_color=get_button_style("playback")["text_color"],
            command=self._play_stop,
        )
        self.play_stop_btn.grid(row=0, column=1, padx=10, pady=15, sticky="ew")
        # Initially show as disabled (grayed out appearance)
        apply_button_style(self.play_stop_btn, "playback", disabled=True)
        
        # Export button - exports generated audio as WAV
        self.save_btn = ctk.CTkButton(
            self.buttons_frame,
            text="Export",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=50,
            fg_color=get_button_style("export")["fg_color"],
            hover_color=get_button_style("export")["hover_color"],
            text_color=get_button_style("export")["text_color"],
            command=self._save_as_wav
        )
        self.save_btn.grid(row=0, column=2, padx=10, pady=15, sticky="ew")
        # Disabled until audio has been generated.
        apply_button_style(self.save_btn, "export", disabled=True)

    def _bind_textbox_context_menu(self, textbox):
        target_widget = getattr(textbox, "_textbox", textbox)
        menu = Menu(target_widget, tearoff=0)
        menu.add_command(label="Cut", command=lambda: self._dispatch_textbox_action(target_widget, "<<Cut>>"))
        menu.add_command(label="Copy", command=lambda: self._dispatch_textbox_action(target_widget, "<<Copy>>"))
        menu.add_command(label="Paste", command=lambda: self._dispatch_textbox_action(target_widget, "<<Paste>>"))
        menu.add_separator()
        menu.add_command(label="Select All", command=lambda: self._select_all_textbox_text(target_widget))
        self._text_context_menu = menu

        for sequence in ("<Button-2>", "<Button-3>", "<Control-Button-1>"):
            target_widget.bind(sequence, self._show_textbox_context_menu, add="+")

    def _show_textbox_context_menu(self, event):
        widget = event.widget
        try:
            widget.focus_set()
        except Exception:
            pass

        try:
            self._text_context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            try:
                self._text_context_menu.grab_release()
            except TclError:
                pass

        return "break"

    def _dispatch_textbox_action(self, target_widget, virtual_event):
        target_widget.event_generate(virtual_event)
        self.after_idle(self._update_word_count)

    def _select_all_textbox_text(self, target_widget):
        target_widget.tag_add("sel", "1.0", "end-1c")
        target_widget.mark_set("insert", "1.0")
        target_widget.see("insert")
        self.after_idle(self._update_word_count)
    
    def _update_language_dropdown(self, model_name: str):
        """Update language dropdown based on selected model."""
        # Get languages for the selected model
        model_langs = MODEL_LANGUAGES.get(model_name, ChatterboxGenerator.LANGUAGES)
        
        # Get language names from the model's supported languages
        lang_names = [name for name, code in model_langs]
        
        # Update dropdown values
        self.language_dropdown.configure(values=lang_names)
        
        # Update the mapping from display name to language code for this model
        self._display_to_language = {name: code for name, code in model_langs}
        
        # If current language is not in the new list, switch to English
        current_lang = self.language_var.get()
        if current_lang not in lang_names:
            # Default to English if available, otherwise first language
            if "English" in lang_names:
                self.language_var.set("English")
            elif lang_names:
                self.language_var.set(lang_names[0])
    
    def _on_model_change(self, selection):
        """Handle model selection change."""
        self._selected_model = selection
        config = MODEL_CONFIG.get(selection, {})
        
        # Update status
        if "Turbo" in selection:
            self._update_status(f"Ready - {selection} selected")
        elif "Qwen3" in selection:
            self._update_status(f"Ready - {selection} selected")
        else:
            self._update_status(f"Ready - {selection} selected (CPU for multilingual support)")
        
        # Filter language dropdown based on model
        self._update_language_dropdown(selection)

        # Force switch to English and refresh voices when model changes
        try:
            model_langs = MODEL_LANGUAGES.get(selection, ChatterboxGenerator.LANGUAGES)
            lang_names = [name for name, code in model_langs]
            if "English" in lang_names:
                self.language_var.set("English")
            elif lang_names:
                # Fallback to first available language
                self.language_var.set(lang_names[0])

            # Trigger language change handler to refresh voice list and defaults
            try:
                self._on_language_change(self.language_var.get())
            except Exception:
                try:
                    self._update_voice_list()
                except Exception:
                    pass
        except Exception:
            # If anything goes wrong, ensure UI still updates visibility
            pass
        
        # Show/hide settings based on model capabilities
        self._update_settings_visibility(selection)
    
    def _update_settings_visibility(self, model_name: str):
        """Show or hide settings based on model capabilities."""
        
        # Language dropdown - for Turbo, show but disable (English only)
        if "Turbo" in model_name:
            # Show language frame but disable it for Turbo
            self.language_frame.grid(row=0, column=0, padx=(10, 5), pady=(10, 8), sticky="nsew")
            self.language_dropdown.configure(state="disabled")
            self.language_label.configure(text="Language: English")
            # Voice frame spans the remaining columns in Turbo mode
            self.voice_frame.grid(row=0, column=1, padx=(5, 10), pady=(10, 8), sticky="nsew", columnspan=3)
        else:
            # Show language frame and restore original positions
            self.language_frame.grid(row=0, column=0, padx=(10, 5), pady=(10, 8), sticky="nsew")
            self.language_dropdown.configure(state="normal")
            self.language_label.configure(text="Language:")
            # Voice frame spans columns 1-3
            self.voice_frame.grid(row=0, column=1, padx=(5, 10), pady=(10, 8), sticky="nsew", columnspan=3)
        
        # Voice Controls (Exaggeration, CFG, Temperature) - hide for Turbo
        # Turbo uses reference audio for voice characteristics instead
        if "Turbo" in model_name:
            # Hide exaggeration, CFG, and Temperature sliders for Turbo
            self.exag_label.grid_remove()
            self.exag_slider.grid_remove()
            self.exag_value_label.grid_remove()
            self.cfg_label.grid_remove()
            self.cfg_slider.grid_remove()
            self.cfg_value_label.grid_remove()
            self.temp_label.grid_remove()
            self.temp_slider.grid_remove()
            self.temp_value_label.grid_remove()
            # Show info that Turbo uses reference audio
            self.seed_label.configure(text="Ref Audio:")
            self._update_status(f"Turbo selected - uses reference audio for voice (no exaggeration/CFG/temp)")
            # Adjust advanced frame to span all columns (only box in row 1 for Turbo)
            self.advanced_frame.grid(row=1, column=0, padx=(10, 10), pady=(5, 10), sticky="nsew", columnspan=4)
            # Hide long text frame for Turbo (not supported)
            self.long_text_frame.grid_remove()
        else:
            # Show exaggeration, CFG, and Temperature sliders for other models
            self.exag_label.grid()
            self.exag_slider.grid()
            self.exag_value_label.grid()
            self.cfg_label.grid()
            self.cfg_slider.grid()
            self.cfg_value_label.grid()
            self.temp_label.grid()
            self.temp_slider.grid()
            self.temp_value_label.grid()
            self.seed_label.configure(text="Seed:")
            # Restore columnspan
            self.advanced_frame.grid(row=1, column=0, padx=(10, 5), pady=(5, 10), sticky="nsew", columnspan=3)
            # Show and position text processing in column 3
            self.long_text_frame.grid(row=1, column=3, padx=(5, 10), pady=(5, 10), sticky="nsew")
            
            if "Qwen3" in model_name:
                self._update_status(f"Qwen3-TTS selected - supports instruction control & voice cloning")
            else:
                self._update_status(f"Chatterbox MLX selected - supports exaggeration, CFG & temperature")
        
        # Show/hide instruction prompt for Qwen3-TTS
        config = MODEL_CONFIG.get(model_name, {})
        if config.get("has_instruct", False):
            # Show instruction frame spanning all columns (only box in row 1 for Qwen3)
            self.instruct_frame.grid(row=1, column=0, padx=(10, 10), pady=(5, 10), sticky="nsew", columnspan=4)
            self.advanced_frame.grid_remove()
            self.long_text_frame.grid_remove()
        else:
            # Hide instruction frame
            self.instruct_frame.grid_remove()
    
    def _get_active_generator(self):
        """Get the active generator based on model selection."""
        model = self._selected_model
        config = MODEL_CONFIG.get(model, {})
        engine = config.get("engine", "chatterbox_cpu")
        
        # Check if we have this generator cached
        if model in self._model_generators:
            return self._model_generators[model]
        
        # Create the appropriate generator
        generator = None
        
        if engine == "chatterbox_mlx":
            generator = get_mlx_generator("chatterbox")
        elif engine == "chatterbox_turbo_mlx":
            generator = get_mlx_generator("chatterbox_turbo")
        elif engine == "qwen3_tts_mlx":
            generator = get_mlx_qwen_generator("qwen3_tts")
        
        # Cache the generator
        if generator:
            self._model_generators[model] = generator
        
        return generator
    
    def _check_model_on_startup(self):
        """Check if model exists and notify user."""
        if self.generator.check_model_exists():
            self._update_status("Ready - Chatterbox model will download on first use")
        else:
            self._update_status("Model will be downloaded on first use")
    
    def _update_progress(self, value: float):
        """Update progress bar."""
        progress_bar = getattr(self, "progress_bar", None)
        if progress_bar is not None and progress_bar.winfo_exists():
            progress_bar.set(value)
    
    def _update_status(self, message: str):
        """Update status label."""
        status_label = getattr(self, "status_label", None)
        if status_label is not None and status_label.winfo_exists():
            status_label.configure(text=message)
            self.update_idletasks()
    
    def _on_language_change(self, selection):
        """Handle language selection change."""
        lang_code = self._display_to_language.get(selection, "en")
        
        # Count all available voices
        total_american = len(ChatterboxGenerator.VOICE_DISPLAY_NAMES['female']) + len(ChatterboxGenerator.VOICE_DISPLAY_NAMES['male'])
        total_british = len(ChatterboxGenerator.BRITISH_VOICE_DISPLAY_NAMES['female']) + len(ChatterboxGenerator.BRITISH_VOICE_DISPLAY_NAMES['male'])
        total_polish = len(ChatterboxGenerator.POLISH_VOICE_DISPLAY_NAMES['female']) + len(ChatterboxGenerator.POLISH_VOICE_DISPLAY_NAMES['male'])

        available_groups = ["English", "British"]
        if total_polish > 0:
            available_groups.append("Polish")
        group_summary = ", ".join(available_groups)

        self._update_status(
            f"Language: {selection} | {total_american + total_british + total_polish} voices available ({group_summary})"
        )
        
        # Update default text for the selected language
        self._update_default_text(lang_code)
        # Refresh the voice dropdown to show voices for the newly selected language
        try:
            self._update_voice_list()
        except Exception:
            pass
    
    def _update_default_text(self, lang_code: str):
        """Update text area with default text for the selected language.
        
        Only replaces text if:
        - Text area is empty, OR
        - Current text matches another language's default text
        """
        # Get current text
        current_text = self.text_input.get("1.0", "end-1c").strip()
        
        # Check if we should replace the text
        should_replace = False
        
        # Replace if empty
        if not current_text:
            should_replace = True
        # Replace if it matches any existing default text (user switched languages)
        elif current_text in DEFAULT_TEXTS.values():
            should_replace = True
        # Also check if it's the old hardcoded default English text
        old_default_en = """There was once a hare who was friends with a tortoise. One day, he challenged the tortoise to a race. Seeing how slow the tortoise was going, the hare thought he'll win this easily. So he took a nap while the tortoise kept on going. When the hare woke up, he saw that the tortoise was already at the finish line. Much to his chagrin, the tortoise won the race while he was busy sleeping. This story teaches us that slow and steady wins the race. Never underestimate your opponents, and always stay focused on your goals. """
        if current_text == old_default_en.strip():
            should_replace = True
        
        if should_replace:
            # Get default text for this language
            default_text = DEFAULT_TEXTS.get(lang_code, DEFAULT_TEXTS["en"])
            # Clear and insert new text
            self.text_input.delete("1.0", "end")
            self.text_input.insert("1.0", default_text)
            self._update_word_count()
            self._update_status(f"Loaded default text for {ChatterboxGenerator.LANGUAGE_DISPLAY.get(lang_code, 'English')}")
    
    def _clear_text(self):
        """Clear the text input area completely."""
        self.text_input.delete("1.0", "end")
        self._update_word_count()
        self._update_status("Text cleared")
    
    def _on_exag_change(self, value):
        """Update exaggeration value label."""
        self.exag_value_label.configure(text=f"{value:.1f}")
    
    def _on_cfg_change(self, value):
        """Update cfg weight value label."""
        self.cfg_value_label.configure(text=f"{value:.1f}")
    
    def _on_temp_change(self, value):
        """Update temperature value label."""
        self.temp_value_label.configure(text=f"{value:.2f}")
    
    # Generic slider value change handler for consistency
    def _on_slider_change(self, value, label_widget, format_str="{:.2f}"):
        """Generic handler for slider value changes.
        
        Args:
            value: The slider value
            label_widget: The label widget to update
            format_str: Format string for the value (default: 2 decimal places)
        """
        label_widget.configure(text=format_str.format(value))
    
    def _on_text_change(self, event=None):
        """Handle text change to update word count."""
        self._update_word_count()
        # Reset the modified flag so we can detect next change
        self.text_input.edit_modified(False)
    
    def _update_word_count(self):
        """Update word count and determine if long text mode should be enabled."""
        text = self.text_input.get("1.0", "end-1c").strip()
        word_count = len(text.split()) if text else 0

        use_long_text = word_count > self.LONG_TEXT_WORD_THRESHOLD
        chunks = prepare_tts_chunks(text) if use_long_text and text else []

        total_chunks = len(chunks)
        if word_count > 0 and total_chunks == 0:
            total_chunks = 1

        mode_text = "Split sentences" if use_long_text else "Single"
        self.word_count_label.configure(text=f"Words: {word_count} | Chunks: {total_chunks} | {mode_text}")

        self._auto_long_text = use_long_text

        if use_long_text:
            self._update_status(f"Long text detected ({word_count} words) - will split into {total_chunks} chunks")
    
    def _on_silence_change(self, value):
        """Update silence duration value label."""
        self.silence_value_label.configure(text=f"{value:.2f}s")
        
# Global reference to app for signal handling
_app_instance = None

def _signal_handler(signum, frame):
    """Handle Ctrl+C gracefully to clean up resources."""
    import warnings
    # Suppress the semaphore warning during shutdown
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*leaked semaphore.*")
        
        if _app_instance is not None:
            try:
                # Stop any playing audio
                if hasattr(_app_instance, 'is_playing') and _app_instance.is_playing:
                    _app_instance.is_playing = False
                    active_gen = _app_instance._get_active_generator()
                    if active_gen:
                        active_gen.stop_audio()
            except Exception:
                pass
        
        # Force exit
        sys.exit(0)



def _cleanup_multiprocessing():
    """Clean up multiprocessing resources at exit to prevent semaphore warnings."""
    try:
        # Force garbage collection
        import gc
        gc.collect()
        
        # Clean up any remaining multiprocessing resources
        try:
            import multiprocessing.resource_tracker as resource_tracker
            if hasattr(resource_tracker, '_semaphore_tracker') and resource_tracker._semaphore_tracker is not None:
                try:
                    resource_tracker._semaphore_tracker.unregister()
                except Exception:
                    pass
        except Exception:
            pass
    except Exception:
        pass

# Register cleanup function
atexit.register(_cleanup_multiprocessing)

def main():
    """Main entry point."""
    global _app_instance
    
    # Register signal handler for clean shutdown
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    
    # Suppress multiprocessing semaphore warnings globally
    import warnings
    warnings.filterwarnings("ignore", message=".*leaked semaphore.*")
    
    app = ChatterboxApp()
    _app_instance = app
    app.mainloop()


if __name__ == "__main__":
    main()
