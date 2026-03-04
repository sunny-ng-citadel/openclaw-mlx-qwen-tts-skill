"""
QwenTTS — main engine class for text-to-speech generation.

Wraps mlx_audio to provide a clean, standalone API.
Each call loads the model, generates audio, saves it, and cleans up.
"""

import gc
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
import warnings
from datetime import datetime
from pathlib import Path

# Suppress harmless library warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from qwen_tts.models import (
    get_model_path,
    ALL_SPEAKERS,
    SAMPLE_RATE,
)


class QwenTTS:
    """
    Standalone text-to-speech engine using Qwen3-TTS on Apple Silicon.

    Usage:
        tts = QwenTTS()                          # default: 1.7B, custom voice
        tts.generate("Hello", output="out.wav")  # custom voice synthesis

        tts = QwenTTS(mode="design")
        tts.design("Hello", output="out.wav", voice_description="Deep narrator")

        tts = QwenTTS(mode="base")
        tts.clone("Hello", output="out.wav", ref_audio="ref.wav")
    """

    def __init__(
        self,
        model_size: str = "1.7B",
        mode: str = "custom",
        model_path: str | None = None,
    ):
        """
        Initialize QwenTTS by loading the model.

        Args:
            model_size: "1.7B" (best quality) or "0.6B" (faster, less RAM).
            mode: "custom" (preset voices), "design" (describe a voice),
                  or "base" (voice cloning).
            model_path: Optional explicit path to a local model directory.
                        If None, auto-downloads from HuggingFace.
        """
        self.model_size = model_size
        self.mode = mode

        # Resolve model path
        if model_path:
            self._model_path = model_path
        else:
            self._model_path = get_model_path(model_size, mode)

        # Load model
        print(f"Loading model from {self._model_path} ...")
        try:
            from mlx_audio.tts.utils import load_model
            self._model = load_model(self._model_path)
        except ImportError:
            print(
                "Error: 'mlx_audio' library not found.\n"
                "Install with: pip install -e ."
            )
            raise
        print("Model loaded successfully.")

    def generate(
        self,
        text: str,
        output: str = "output.wav",
        voice: str = "Vivian",
        instruct: str = "Normal tone",
        speed: float = 1.0,
        auto_play: bool = True,
    ) -> str:
        """
        Generate speech using a preset voice (custom-voice model).

        Args:
            text: Text to synthesize.
            output: Output WAV file path.
            voice: Speaker name (e.g. Vivian, Ryan, Aiden, Ethan, Chelsie, Serena).
            instruct: Emotion/style instruction (e.g. "Calm and warm", "Excited").
            speed: Speech speed multiplier (0.5-2.0, default 1.0).
            auto_play: Play audio after generation (macOS afplay).

        Returns:
            Absolute path to the generated WAV file.
        """
        if self.mode != "custom":
            raise ValueError(
                f"generate() requires mode='custom', but this instance is mode='{self.mode}'. "
                f"Use QwenTTS(mode='custom') or the appropriate method for your mode."
            )
        return self._run_generation(
            text=text,
            output=output,
            voice=voice,
            instruct=instruct,
            speed=speed,
            auto_play=auto_play,
        )

    def design(
        self,
        text: str,
        output: str = "output.wav",
        voice_description: str = "A calm, warm narrator",
        speed: float = 1.0,
        auto_play: bool = True,
    ) -> str:
        """
        Generate speech by describing the desired voice (voice-design model).

        Args:
            text: Text to synthesize.
            output: Output WAV file path.
            voice_description: Natural language description of the voice
                               (e.g. "Deep British narrator", "Excited child").
            speed: Speech speed multiplier.
            auto_play: Play audio after generation.

        Returns:
            Absolute path to the generated WAV file.
        """
        if self.mode != "design":
            raise ValueError(
                f"design() requires mode='design', but this instance is mode='{self.mode}'."
            )
        return self._run_generation(
            text=text,
            output=output,
            instruct=voice_description,
            speed=speed,
            auto_play=auto_play,
        )

    def clone(
        self,
        text: str,
        output: str = "output.wav",
        ref_audio: str = "",
        ref_text: str = "",
        speed: float = 1.0,
        auto_play: bool = True,
    ) -> str:
        """
        Generate speech by cloning a reference voice (base model).

        Args:
            text: Text to synthesize.
            output: Output WAV file path.
            ref_audio: Path to reference audio WAV file (5-10 seconds).
            ref_text: Transcript of the reference audio (improves quality).
            speed: Speech speed multiplier.
            auto_play: Play audio after generation.

        Returns:
            Absolute path to the generated WAV file.
        """
        if self.mode != "base":
            raise ValueError(
                f"clone() requires mode='base', but this instance is mode='{self.mode}'."
            )
        if not ref_audio:
            raise ValueError("ref_audio is required for voice cloning.")

        ref_audio = self._ensure_wav(ref_audio)

        return self._run_generation(
            text=text,
            output=output,
            ref_audio=ref_audio,
            ref_text=ref_text or ".",
            speed=speed,
            auto_play=auto_play,
        )

    # ── Internal methods ────────────────────────────────────────────

    def _run_generation(
        self,
        text: str,
        output: str,
        voice: str | None = None,
        instruct: str | None = None,
        speed: float = 1.0,
        ref_audio: str | None = None,
        ref_text: str | None = None,
        auto_play: bool = True,
    ) -> str:
        """Core generation logic shared by generate/design/clone."""
        from mlx_audio.tts.generate import generate_audio

        output = os.path.expanduser(output)
        output = os.path.abspath(output)

        # Ensure parent directory exists
        os.makedirs(os.path.dirname(output), exist_ok=True)

        # Create temp directory for mlx_audio output
        temp_dir = tempfile.mkdtemp(prefix="qwen_tts_")

        try:
            # Build kwargs for generate_audio
            kwargs = {
                "model": self._model,
                "text": text,
                "output_path": temp_dir,
            }
            if voice:
                kwargs["voice"] = voice
            if instruct:
                kwargs["instruct"] = instruct
            if speed and speed != 1.0:
                kwargs["speed"] = speed
            if ref_audio:
                kwargs["ref_audio"] = ref_audio
            if ref_text:
                kwargs["ref_text"] = ref_text

            print(f"Generating speech...")
            generate_audio(**kwargs)

            # Move generated file to target output path
            source_file = os.path.join(temp_dir, "audio_000.wav")
            if not os.path.exists(source_file):
                # Try to find any wav in the temp dir
                wavs = [f for f in os.listdir(temp_dir) if f.endswith(".wav")]
                if wavs:
                    source_file = os.path.join(temp_dir, wavs[0])
                else:
                    raise RuntimeError(
                        f"No audio file generated. Check model and input text."
                    )

            shutil.move(source_file, output)
            print(f"Saved: {output}")

            if auto_play:
                self._play_audio(output)

            return output

        finally:
            # Clean up temp directory
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
            gc.collect()

    def _play_audio(self, path: str) -> None:
        """Play audio file using macOS afplay."""
        try:
            print("Playing...")
            subprocess.run(
                ["afplay", path],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            pass  # afplay not available (non-macOS)

    def _ensure_wav(self, audio_path: str) -> str:
        """Convert audio to WAV if needed, return path to WAV file."""
        audio_path = os.path.expanduser(audio_path)
        audio_path = os.path.abspath(audio_path)

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Reference audio not found: {audio_path}")

        # Check if already valid WAV
        if audio_path.lower().endswith(".wav"):
            try:
                with wave.open(audio_path, "rb") as f:
                    if f.getnchannels() > 0:
                        return audio_path
            except wave.Error:
                pass

        # Convert using ffmpeg
        temp_wav = os.path.join(
            tempfile.gettempdir(),
            f"qwen_tts_ref_{int(time.time())}.wav",
        )
        print(f"Converting reference audio to WAV...")
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", audio_path,
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-c:a", "pcm_s16le",
            temp_wav,
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return temp_wav
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError(
                "Could not convert audio. Is ffmpeg installed? (brew install ffmpeg)"
            )
