import io
import os
from contextlib import redirect_stdout
from typing import Callable, Dict, Optional

from utils.generation_stats import parse_generation_report


def patch_model_remapping(models_to_add: Dict[str, str], message: str = "Patched MODEL_REMAPPING") -> None:
    try:
        from mlx_audio.tts import utils as mlx_utils

        for model_key, model_name in models_to_add.items():
            if model_key not in mlx_utils.MODEL_REMAPPING:
                mlx_utils.MODEL_REMAPPING[model_key] = model_name
        print(message)
    except Exception as error:
        print(f"Warning: Could not patch MODEL_REMAPPING: {error}")


def patch_chatterbox_turbo_hf_download_auth() -> None:
    try:
        from pathlib import Path
        from mlx_audio.tts.models.chatterbox_turbo import chatterbox_turbo as chatterbox_module

        def _patched_from_pretrained(cls, device: str = "cpu", weights_path: str = None):
            try:
                from huggingface_hub import snapshot_download

                local_path = snapshot_download(
                    repo_id=chatterbox_module.REPO_ID,
                    token=os.getenv("HF_TOKEN") or None,
                    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.pt", "*.model"],
                )

                if weights_path:
                    import shutil

                    dest = Path(local_path) / "model.safetensors"
                    if not os.path.isfile(weights_path):
                        chatterbox_module.logger.warning(f"weights_path does not exist or is not a file: {weights_path}")
                    else:
                        shutil.copy(weights_path, dest)
                        chatterbox_module.logger.info(f"Copied converted weights to {dest}")

                return cls.from_local(local_path, device)
            except ImportError as error:
                raise ImportError(
                    "Please install huggingface_hub: pip install huggingface_hub"
                ) from error

        chatterbox_module.ChatterboxTurboTTS.from_pretrained = classmethod(_patched_from_pretrained)
        print("Patched ChatterboxTurboTTS.from_pretrained: public HF downloads stay anonymous")
    except Exception as error:
        print(f"Warning: Could not patch ChatterboxTurboTTS.from_pretrained: {error}")


def patch_chatterbox_turbo_tokenizer_load() -> None:
    try:
        import transformers
        from mlx_audio.tts.models.chatterbox_turbo import chatterbox_turbo as chatterbox_module

        original_hook = chatterbox_module.ChatterboxTurboTTS.post_load_hook

        def _patched_hook(model, model_path):
            prev_verbosity = transformers.logging.get_verbosity()
            transformers.logging.set_verbosity_error()
            try:
                return original_hook(model, model_path)
            finally:
                transformers.logging.set_verbosity(prev_verbosity)

        chatterbox_module.ChatterboxTurboTTS.post_load_hook = staticmethod(_patched_hook)
        print("Patched ChatterboxTurboTTS post_load_hook: tokenizer warnings suppressed")
    except Exception as error:
        print(f"Warning: Could not patch ChatterboxTurboTTS post_load_hook: {error}")


def patch_qwen_load_config() -> None:
    try:
        from functools import wraps
        from mlx_audio.tts import utils as mlx_utils

        original_load_config = mlx_utils.load_config

        @wraps(original_load_config)
        def patched_load_config(model_path, **kwargs):
            config = original_load_config(model_path, **kwargs)
            if "model_type" in config and config["model_type"] == "qwen3_tts" and "talker_config" in config:
                talker = config["talker_config"]
                config["hidden_size"] = talker.get("hidden_size")
                config["num_hidden_layers"] = talker.get("num_hidden_layers")
                config["intermediate_size"] = talker.get("intermediate_size")
                config["num_attention_heads"] = talker.get("num_attention_heads")
                config["rms_norm_eps"] = talker.get("rms_norm_eps")
                config["vocab_size"] = talker.get("vocab_size")
                config["num_key_value_heads"] = talker.get("num_key_value_heads")
                config["max_position_embeddings"] = talker.get("max_position_embeddings")
                config["rope_theta"] = talker.get("rope_theta")
                config["head_dim"] = talker.get("head_dim")
                config["tie_word_embeddings"] = False
                config["rope_scaling"] = talker.get("rope_scaling")
                print("Fixed nested Qwen3-TTS config")
            return config

        mlx_utils.load_config = patched_load_config
        print("Patched load_config for Qwen3-TTS")
    except Exception as error:
        print(f"Warning: Could not patch load_config: {error}")


def patch_qwen3_tts_tokenizer_load() -> None:
    try:
        import transformers
        from mlx_audio.tts.models.qwen3_tts import qwen3_tts as qwen_module

        original_hook = qwen_module.Model.post_load_hook.__func__

        def _patched_hook(cls, model, model_path):
            prev_verbosity = transformers.logging.get_verbosity()
            transformers.logging.set_verbosity_error()
            try:
                return original_hook(cls, model, model_path)
            finally:
                transformers.logging.set_verbosity(prev_verbosity)

        qwen_module.Model.post_load_hook = classmethod(_patched_hook)
        print("Patched qwen3_tts post_load_hook: tokenizer warnings suppressed")
    except Exception as error:
        print(f"Warning: Could not patch qwen3_tts post_load_hook: {error}")


def capture_generation_report(generate_call: Callable[[], None]) -> Optional[Dict[str, object]]:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        generate_call()

    output_text = buffer.getvalue()
    if output_text:
        print(output_text, end="" if output_text.endswith("\n") else "\n")
    return parse_generation_report(output_text)


def apply_chatterbox_patches() -> None:
    patch_model_remapping(
        {
            "chatterbox": "chatterbox",
            "chatterbox_turbo": "chatterbox_turbo",
            "cosyvoice2": "cosyvoice2",
            "cosyvoice3": "cosyvoice3",
            "qwen3": "qwen3",
            "qwen3_tts": "qwen3",
        },
        message="Patched MODEL_REMAPPING for all models",
    )
    patch_chatterbox_turbo_hf_download_auth()
    patch_chatterbox_turbo_tokenizer_load()


def apply_qwen_patches() -> None:
    patch_model_remapping({"qwen3_tts": "qwen3"}, message="Patched mlx-audio MODEL_REMAPPING: qwen3_tts -> qwen3")
    patch_qwen_load_config()
    patch_qwen3_tts_tokenizer_load()