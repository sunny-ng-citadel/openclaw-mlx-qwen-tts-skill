"""
Model registry, auto-download, and voice constants.
"""

import os
from pathlib import Path

MODEL_SIZES = ("1.7B", "0.6B")
MODEL_MODES = ("custom", "design", "base")

# Maps (size, mode) -> HuggingFace repo ID
MODEL_REGISTRY = {
    ("1.7B", "custom"): "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
    ("1.7B", "design"): "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
    ("1.7B", "base"):   "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
    ("0.6B", "custom"): "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
    ("0.6B", "design"): "mlx-community/Qwen3-TTS-12Hz-0.6B-VoiceDesign-8bit",
    ("0.6B", "base"):   "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
}

SPEAKER_MAP = {
    "English": ["Ryan", "Aiden", "Ethan", "Chelsie", "Serena", "Vivian"],
    "Chinese": ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric"],
    "Japanese": ["Ono_Anna"],
    "Korean":  ["Sohee"],
}

ALL_SPEAKERS = sorted(set(name for names in SPEAKER_MAP.values() for name in names))

EMOTION_EXAMPLES = [
    "Sad and crying, speaking slowly",
    "Excited and happy, speaking very fast",
    "Angry and shouting",
    "Whispering quietly",
    "Normal tone",
    "Calm and warm",
]

SAMPLE_RATE = 24000


def get_repo_id(model_size: str = "1.7B", mode: str = "custom") -> str:
    """Get the HuggingFace repo ID for a given model size and mode."""
    key = (model_size, mode)
    if key not in MODEL_REGISTRY:
        valid = ", ".join(f"({s}, {m})" for s, m in MODEL_REGISTRY)
        raise ValueError(f"Invalid (model_size, mode)={key}. Valid: {valid}")
    return MODEL_REGISTRY[key]


def download_model(model_size: str = "1.7B", mode: str = "custom") -> str:
    """
    Download model from HuggingFace Hub if not already cached.
    Returns the local path to the downloaded model snapshot.
    """
    from huggingface_hub import snapshot_download

    repo_id = get_repo_id(model_size, mode)
    print(f"Ensuring model is available: {repo_id}")
    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=None,  # use default HF cache
    )
    print(f"Model ready: {local_path}")
    return local_path


def get_model_path(model_size: str = "1.7B", mode: str = "custom") -> str:
    """
    Get the local path AFTER snapshot_download.
    snapshot_download returns a path into ~/.cache/huggingface/hub/ with a
    snapshots subdirectory. We resolve to the actual snapshot content dir.
    """
    local_path = download_model(model_size, mode)

    # snapshot_download returns the path directly
    # but if it contains a snapshots/ subfolder structure, resolve it
    snapshots_dir = os.path.join(local_path, "snapshots")
    if os.path.exists(snapshots_dir):
        subfolders = [f for f in os.listdir(snapshots_dir) if not f.startswith('.')]
        if subfolders:
            return os.path.join(snapshots_dir, subfolders[0])

    return local_path
