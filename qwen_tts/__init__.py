"""
Qwen-TTS: Standalone text-to-speech on Apple Silicon using MLX.

Usage:
    from qwen_tts import QwenTTS

    tts = QwenTTS()  # loads 1.7B custom-voice model by default
    tts.generate("Hello world", output="hello.wav")
"""

from qwen_tts.core import QwenTTS
from qwen_tts.models import SPEAKER_MAP, EMOTION_EXAMPLES, MODEL_SIZES, MODEL_MODES

__version__ = "0.1.0"

__all__ = [
    "QwenTTS",
    "SPEAKER_MAP",
    "EMOTION_EXAMPLES",
    "MODEL_SIZES",
    "MODEL_MODES",
    "__version__",
]
