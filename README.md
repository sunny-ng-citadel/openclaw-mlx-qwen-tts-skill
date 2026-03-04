# Qwen-TTS for Mac — Standalone CLI

Run Qwen3-TTS text-to-speech locally on Apple Silicon (M1/M2/M3/M4). No server, no API keys, completely offline.

Built on [mlx-audio](https://github.com/Blaizzy/mlx-audio) and the [MLX community](https://huggingface.co/mlx-community) models.

## Features

- **Custom Voice** — choose from 9+ preset speakers with emotion/speed control
- **Voice Design** — create voices by describing them ("deep British narrator")
- **Voice Cloning** — clone any voice from a 5-second audio sample
- **100% Local** — runs entirely on your Mac, no internet after model download
- **Standalone CLI** — no server needed, just `qwen-tts-generate`

## Quick Start

```bash
# Clone and install
git clone <repo-url> qwen-tts && cd qwen-tts
pip install -e .

# Generate speech (model downloads automatically on first run)
qwen-tts-generate --text "Hello world" --output hello.wav
```

## Installation

**Requirements:**
- Apple Silicon Mac (M1+)
- Python 3.10+
- macOS 13.5+
- RAM: ~3GB (Lite) / ~6GB (Pro)

```bash
pip install -e .

# For voice cloning with non-WAV files:
brew install ffmpeg
```

## Usage

### CLI

```bash
# Custom voice
qwen-tts-generate --text "Hello" --voice Ryan --instruct "Excited" --output hello.wav

# Voice design
qwen-tts-design --text "Hello" --voice-description "Deep narrator" --output hello.wav

# Voice cloning
qwen-tts-clone --text "Hello" --ref-audio sample.wav --ref-text "sample words" --output hello.wav

# Common options
--model-size 0.6B    # faster, less RAM
--speed 0.8          # slower speech
--no-play            # don't auto-play
--text-file in.txt   # read from file
```

### Python API

```python
from qwen_tts import QwenTTS

# Custom voice
tts = QwenTTS()
tts.generate("Hello world", output="hello.wav", voice="Vivian")

# Voice design
tts = QwenTTS(mode="design")
tts.design("Hello", output="out.wav", voice_description="Calm narrator")

# Voice cloning
tts = QwenTTS(mode="base")
tts.clone("Hello", output="out.wav", ref_audio="ref.wav", ref_text="...")
```

## Available Voices

| Language | Speakers |
|----------|----------|
| English  | Ryan, Aiden, Ethan, Chelsie, Serena, Vivian |
| Chinese  | Vivian, Serena, Uncle_Fu, Dylan, Eric |
| Japanese | Ono_Anna |
| Korean   | Sohee |

## Models

| Size | RAM | Speed | Quality |
|------|-----|-------|---------|
| **1.7B** (Pro) | ~6GB | Standard | ⭐⭐⭐⭐⭐ |
| **0.6B** (Lite) | ~3GB | Faster | ⭐⭐⭐⭐ |

Models auto-download from HuggingFace on first use. Cached at `~/.cache/huggingface/hub/`.

## Credits

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by Alibaba
- [MLX Audio](https://github.com/Blaizzy/mlx-audio)
- [MLX Community Models](https://huggingface.co/mlx-community)
- Original Mac adaptation: [kapi2800/qwen3-tts-apple-silicon](https://github.com/kapi2800/qwen3-tts-apple-silicon)

## License

MIT
