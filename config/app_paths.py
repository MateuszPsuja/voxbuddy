"""
Centralized path utilities for VoxBuddy application.

This module provides a single source of truth for computing paths
throughout the application, avoiding inconsistent base_dir computations.
"""

import os
from pathlib import Path


def get_app_base_dir() -> str:
    """
    Get the application base directory.
    
    Returns the directory containing the main voxBuddy package.
    Uses __file__ to determine the location reliably.
    
    Returns:
        Absolute path to the application base directory.
    """
    # config/app_paths.py lives one level below the app root.
    return str(Path(__file__).resolve().parent.parent)


def get_asset_dir(base_dir: str = None) -> str:
    """Get the asset directory path."""
    if base_dir is None:
        base_dir = get_app_base_dir()
    return os.path.join(base_dir, "asset")


def get_voices_dir(base_dir: str = None) -> str:
    """Get the built-in voices directory path."""
    return os.path.join(get_asset_dir(base_dir), "voices")


def get_custom_voices_dir(base_dir: str = None) -> str:
    """Get the custom voices directory path."""
    return os.path.join(get_asset_dir(base_dir), "custom_voices")


def get_temp_dir(base_dir: str = None) -> str:
    """Get the temp directory path."""
    if base_dir is None:
        base_dir = get_app_base_dir()
    return os.path.join(base_dir, "temp")


def get_default_voice_path(voice_name: str = "Adrian", base_dir: str = None) -> str:
    """
    Get the path to a default voice file.
    
    Args:
        voice_name: Name of the voice file (without extension)
        base_dir: Optional base directory override
        
    Returns:
        Absolute path to the voice file
    """
    voices_dir = get_voices_dir(base_dir)
    return os.path.join(voices_dir, f"{voice_name}.wav")
