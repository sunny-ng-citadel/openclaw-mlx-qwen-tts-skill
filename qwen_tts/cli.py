"""
CLI entry points for qwen-tts.

Provides three commands:
  - qwen-tts-generate  (custom voice)
  - qwen-tts-design    (voice design)
  - qwen-tts-clone     (voice cloning)
"""

import argparse
import os
import sys


def _read_text(args) -> str:
    """Resolve text from --text or --text-file."""
    if args.text_file:
        path = os.path.expanduser(args.text_file)
        if not os.path.exists(path):
            print(f"Error: text file not found: {path}")
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return args.text


def _common_args(parser: argparse.ArgumentParser) -> None:
    """Add arguments shared across all commands."""
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument(
        "--text", type=str,
        help="Text to synthesize.",
    )
    text_group.add_argument(
        "--text-file", type=str,
        help="Path to a .txt file containing text to synthesize.",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="output.wav",
        help="Output WAV file path (default: output.wav).",
    )
    parser.add_argument(
        "--model-size", type=str, default="1.7B",
        choices=["1.7B", "0.6B"],
        help="Model size: 1.7B (best quality) or 0.6B (faster). Default: 1.7B.",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="Speech speed multiplier, e.g. 0.8 (slow), 1.0 (normal), 1.3 (fast). Default: 1.0.",
    )
    parser.add_argument(
        "--no-play", action="store_true",
        help="Skip auto-playing the generated audio.",
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Explicit local path to model directory (skips auto-download).",
    )


# ── qwen-tts-generate ──────────────────────────────────────────────

def generate_main() -> None:
    """CLI: Generate speech with a preset voice."""
    parser = argparse.ArgumentParser(
        prog="qwen-tts-generate",
        description="Generate speech using a preset voice (Qwen3-TTS CustomVoice model).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  qwen-tts-generate --text "Hello world" --output hello.wav
  qwen-tts-generate --text "Good morning" --voice Ryan --instruct "Excited and happy"
  qwen-tts-generate --text-file speech.txt --output speech.wav --speed 0.8
  qwen-tts-generate --text "Test" --model-size 0.6B --no-play

Available voices: Vivian, Ryan, Aiden, Ethan, Chelsie, Serena, Uncle_Fu, Dylan, Eric, Ono_Anna, Sohee
        """,
    )
    _common_args(parser)
    parser.add_argument(
        "--voice", type=str, default="Vivian",
        help="Speaker name (default: Vivian). Options: Vivian, Ryan, Aiden, Ethan, Chelsie, Serena, etc.",
    )
    parser.add_argument(
        "--instruct", type=str, default="Normal tone",
        help='Emotion/style instruction, e.g. "Calm and warm", "Excited and happy". Default: "Normal tone".',
    )

    args = parser.parse_args()
    text = _read_text(args)

    from qwen_tts.core import QwenTTS

    tts = QwenTTS(
        model_size=args.model_size,
        mode="custom",
        model_path=args.model_path,
    )
    tts.generate(
        text=text,
        output=args.output,
        voice=args.voice,
        instruct=args.instruct,
        speed=args.speed,
        auto_play=not args.no_play,
    )


# ── qwen-tts-design ────────────────────────────────────────────────

def design_main() -> None:
    """CLI: Generate speech by describing the desired voice."""
    parser = argparse.ArgumentParser(
        prog="qwen-tts-design",
        description="Generate speech by describing a voice (Qwen3-TTS VoiceDesign model).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  qwen-tts-design --text "Hello world" --voice-description "Deep British narrator"
  qwen-tts-design --text "Breaking news" --voice-description "Excited sports commentator" --speed 1.3
  qwen-tts-design --text-file story.txt --voice-description "Calm bedtime storyteller" -o story.wav
        """,
    )
    _common_args(parser)
    parser.add_argument(
        "--voice-description", type=str, required=True,
        help='Natural language description of the voice, e.g. "Deep British narrator", "Excited child".',
    )

    args = parser.parse_args()
    text = _read_text(args)

    from qwen_tts.core import QwenTTS

    tts = QwenTTS(
        model_size=args.model_size,
        mode="design",
        model_path=args.model_path,
    )
    tts.design(
        text=text,
        output=args.output,
        voice_description=args.voice_description,
        speed=args.speed,
        auto_play=not args.no_play,
    )


# ── qwen-tts-clone ─────────────────────────────────────────────────

def clone_main() -> None:
    """CLI: Generate speech by cloning a reference voice."""
    parser = argparse.ArgumentParser(
        prog="qwen-tts-clone",
        description="Generate speech by cloning a reference voice (Qwen3-TTS Base model).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  qwen-tts-clone --text "Hello world" --ref-audio ~/voices/sample.wav --ref-text "sample transcript"
  qwen-tts-clone --text-file script.txt --ref-audio ref.wav -o cloned.wav --model-size 0.6B
        """,
    )
    _common_args(parser)
    parser.add_argument(
        "--ref-audio", type=str, required=True,
        help="Path to reference audio file (WAV recommended, 5-10 seconds).",
    )
    parser.add_argument(
        "--ref-text", type=str, default="",
        help="Transcript of the reference audio (improves cloning quality).",
    )

    args = parser.parse_args()
    text = _read_text(args)

    from qwen_tts.core import QwenTTS

    tts = QwenTTS(
        model_size=args.model_size,
        mode="base",
        model_path=args.model_path,
    )
    tts.clone(
        text=text,
        output=args.output,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        speed=args.speed,
        auto_play=not args.no_play,
    )


if __name__ == "__main__":
    generate_main()
