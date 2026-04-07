"""Shared button color semantics and disabled styling for UI modules."""

BUTTON_VARIANTS = {
    "primary": ("#2FA04E", "#238A3D"),
    "danger": ("#E53935", "#C62828"),
    "close": ("#8B0000", "#660000"),
    "neutral": ("#666666", "#555555"),
    "accent": ("#5C6BC0", "#3F51B5"),
    "playback": ("#FF9800", "#F57C00"),
    "success": ("#43A047", "#2E7D32"),
    "record": ("#7E57C2", "#673AB7"),
    "export": ("#1E88E5", "#1565C0"),
}

DEFAULT_TEXT_COLOR = "#F4F4F4"
DISABLED_BG_COLOR = "#3F3F3F"
DISABLED_TEXT_COLOR = "#9A9A9A"
POPUP_BUTTON_HEIGHT = 44
POPUP_BUTTON_GAP = 8


def get_button_colors(variant: str):
    return BUTTON_VARIANTS.get(variant, BUTTON_VARIANTS["neutral"])


def get_button_style(variant: str, disabled: bool = False):
    if disabled:
        return {
            "fg_color": DISABLED_BG_COLOR,
            "hover_color": DISABLED_BG_COLOR,
            "text_color": DISABLED_TEXT_COLOR,
        }

    fg_color, hover_color = get_button_colors(variant)
    return {
        "fg_color": fg_color,
        "hover_color": hover_color,
        "text_color": DEFAULT_TEXT_COLOR,
    }


def apply_button_style(button, variant: str, disabled: bool = False, text: str = None):
    style_kwargs = get_button_style(variant, disabled=disabled)
    configure_kwargs = {
        **style_kwargs,
        "state": "disabled" if disabled else "normal",
    }
    if text is not None:
        configure_kwargs["text"] = text
    button.configure(**configure_kwargs)
