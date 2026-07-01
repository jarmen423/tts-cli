# TTS CLI

Unified command-line interface for **Mistral Voxtral** (API), **ElevenLabs** (API), **Google Gemini** (API), **Fish Audio** (API), **NeuTTS Air** (local on-device), and **Hugging Face Gradio Spaces** (OmniVoice, VoxCPM, or any Space you can call with `gradio_client`).

---

## Install

```bash
pip install -r requirements.txt
```

**As a library** (for use from other projects like `presentation-backend`):

```bash
pip install -e "D:/code/image_video_scripts/tts"
```

```python
from ivs_tts import synthesize_to_file, TTSProvider

synthesize_to_file(
    text="Hello world",
    output=Path("out.mp3"),
    provider=TTSProvider.elevenlabs,
    voice_id="YOUR_VOICE_ID",
)
```

From the repo root:

```bash
pip install -r tts/requirements.txt
```

---

## Environment


| Variable             | Purpose                                                                                |
| -------------------- | -------------------------------------------------------------------------------------- |
| `MISTRAL_API_KEY`    | [Mistral speech / TTS API](https://docs.mistral.ai/capabilities/audio/text_to_speech)  |
| `ELEVENLABS_API_KEY` | [ElevenLabs API](https://elevenlabs.io/docs/api-reference)                             |
| `FISH_API_KEY`       | [Fish Audio API](https://docs.fish.audio) (`s2.1-pro-free` is free under Fair Use)     |
| `HF_TOKEN`           | Hugging Face token (recommended for Spaces; required for some private or gated Spaces) |
| `TAGS_LLM_MODEL`     | Override LLM for `--generate-tags` (default: `mistral-small-latest`)                   |


Optional: create a `.env` file next to `tts_cli.py`. `python-dotenv` loads it automatically.

---

## Commands overview


| Command                   | What it does                                                                                                      |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `mistral`                 | Official Mistral Voxtral API (`ref_audio` or `voice_id`)                                                          |
| `voices`                  | List [saved Mistral voices](https://docs.mistral.ai/capabilities/audio/text_to_speech/voices) (`voice_id` values) |
| `voice-create`            | Create a saved Mistral voice from a sample clip (same API)                                                        |
| `elevenlabs`              | Official ElevenLabs API TTS (`voice_id`)                                                                          |
| `elevenlabs-models`       | List ElevenLabs TTS models                                                                                        |
| `elevenlabs-voices`       | List ElevenLabs voices (`voice_id` values)                                                                        |
| `elevenlabs-voice-create` | Create an ElevenLabs voice from sample audio(s)                                                                   |
| `fish`                     | [Fish Audio API](https://fish.audio) TTS (`s2.1-pro-free`, 83 languages; voice optional)                          |
| `neutts`                   | [NeuTTS Air](https://github.com/neuphonic/neutts) local on-device TTS (Q4 GGUF; voice clone from `--ref`)         |
| `voice-sample`            | Preview / audition a voice from Mistral or ElevenLabs before using it for TTS                                     |
| `omnivoice`               | OmniVoice Gradio Space (`/_clone_fn`)                                                                             |
| `voxcpm`                  | [openbmb/VoxCPM-Demo](https://huggingface.co/spaces/openbmb/VoxCPM-Demo) (`/generate`)                            |
| `space`                   | Generic Gradio Space: `--api-name` + JSON args                                                                    |
| `inspect`                 | List API routes and argument order for a Space                                                                    |


Global help:

```bash
python tts_cli.py --help
python tts_cli.py mistral --help
python tts_cli.py voices --help
python tts_cli.py voice-create --help
python tts_cli.py elevenlabs --help
python tts_cli.py elevenlabs-models --help
python tts_cli.py elevenlabs-voices --help
python tts_cli.py elevenlabs-voice-create --help
python tts_cli.py voice-sample --help
```

---

## Text input

You can provide text in several ways:

| Flag | What it does |
|------|-------------|
| `-t "text"` | Inline text (use `-t -` for stdin) |
| `-T file.md` | Read text from file |
| `-i file.md` / `--input file.md` | Alias for `-T` |
| `--file file.md` | Alias for `-T` |
| `-f file.md` | Alias for `-T` on `omnivoice`, `voxcpm`, `space` only (`-f` is `--format` on `elevenlabs`/`mistral`) |

```bash
# Inline
python tts_cli.py elevenlabs -t "Hello world" -o out.mp3 --voice-id ID

# From file
python tts_cli.py elevenlabs -i script.md -o out.mp3 --voice-id ID

# Stdin
cat script.md | python tts_cli.py elevenlabs -t - -o out.mp3 --voice-id ID
```

Omitting `-t`/`-T` (and not piping stdin) opens a **text dialog** where you can type or load a file, unless `--no-gui` is set.

---

## 1. Mistral Voxtral API

Cloning uses `ref_audio`; saved voices use `voice_id`. See the [speech generation docs](https://docs.mistral.ai/capabilities/audio/text_to_speech/speech).

```bash
python tts_cli.py mistral -t "Hello from Voxtral." -o out.wav --ref sample.wav

python tts_cli.py mistral -t "Using a saved voice." -o out.mp3 --voice-id YOUR_VOICE_ID

python tts_cli.py mistral -t "Pick a ref file in a GUI." -o out.wav --pick-ref
```

### List saved Mistral voices

Lists voices stored in your Mistral account (same IDs you pass to `--voice-id`). Uses the [Voices API](https://docs.mistral.ai/capabilities/audio/text_to_speech/voices).

```bash
python tts_cli.py voices

python tts_cli.py voices --json
```

### Create a saved Mistral voice

Uploads a sample clip and registers a reusable `voice_id`. See the [Voices API](https://docs.mistral.ai/capabilities/audio/text_to_speech/voices) (`create`).

```bash
python tts_cli.py voice-create --name "My narrator" --sample path/to/sample.wav --languages en,fr

python tts_cli.py voice-create -n "My narrator" -s sample.mp3 --gender female

# Interactive: name prompt + file picker (omit --no-gui)
python tts_cli.py voice-create

python tts_cli.py voice-create --json -n "Demo" --sample clip.wav
```

Use `**--no-gui**` in scripts so `--name` and `--sample` are required.

---

## 2. ElevenLabs API

ElevenLabs requires a two-step cloning workflow: first create a voice from sample audio, then use the returned `voice_id` for TTS.

### TTS with a saved voice

```bash
python tts_cli.py elevenlabs -t "Hello from ElevenLabs." -o out.mp3 --voice-id YOUR_VOICE_ID
```

### List models

```bash
python tts_cli.py elevenlabs-models

python tts_cli.py elevenlabs-models --json
```

### Pick a model interactively

```bash
python tts_cli.py elevenlabs -t "Hello" -o out.mp3 --voice-id ID --pick-model
```

### Generate audio tags with an LLM

If `AUDIO_TAGS_LLM_PROMPT.md` exists in the working directory, you can ask an LLM to enhance the text with expressive audio tags before TTS.

```bash
python tts_cli.py elevenlabs -t "Are you serious? I can't believe you did that!" -o out.mp3 --voice-id ID --generate-tags
```

#### Providers

| Provider | What it uses | Requirements |
|----------|-------------|--------------|
| `mistral` | Mistral chat API (default) | `MISTRAL_API_KEY` |
| `kimi` | Kimi CLI headless mode | `kimi` installed |
| `kilocode` | Kilocode CLI JSON mode | `kilo` installed |
| `openclaw` | OpenClaw infer model run | `openclaw` configured |
| `custom` | Any command you specify | `TAGS_LLM_CMD` |

```bash
# Use Kimi CLI
python tts_cli.py elevenlabs -t "Hello" -o out.mp3 --voice-id ID --generate-tags --tags-llm-provider kimi

# Use Kilocode CLI
python tts_cli.py elevenlabs -t "Hello" -o out.mp3 --voice-id ID --generate-tags --tags-llm-provider kilocode

# Use OpenClaw
python tts_cli.py elevenlabs -t "Hello" -o out.mp3 --voice-id ID --generate-tags --tags-llm-provider openclaw

# Use a custom command
TAGS_LLM_CMD="kimi --quiet -p {prompt}" python tts_cli.py elevenlabs -t "Hello" -o out.mp3 --voice-id ID --generate-tags --tags-llm-provider custom
```

Set `TAGS_LLM_PROVIDER` in your environment to change the default. For the `mistral` provider, `TAGS_LLM_MODEL` overrides the model (default: `mistral-small-latest`).

### List voices

```bash
python tts_cli.py elevenlabs-voices

python tts_cli.py elevenlabs-voices --json
```

### Create a voice from sample audio(s)

```bash
# One sample
python tts_cli.py elevenlabs-voice-create --name "My narrator" --sample path/to/sample.wav

# Multiple samples
python tts_cli.py elevenlabs-voice-create -n "My narrator" -s sample1.wav sample2.wav --description "A warm narrator voice"

# Interactive: name prompt + file picker (omit --no-gui)
python tts_cli.py elevenlabs-voice-create
```

### Voice settings

```bash
python tts_cli.py elevenlabs -t "Hello" -o out.mp3 --voice-id ID --stability 0.5 --similarity-boost 0.75 --style 0.3 --speaker-boost
```

### `eleven_v3` model

v3 is ElevenLabs' most expressive model. It handles audio tags, emotional delivery, and accent shifts far better than v2/v2.5.

**Important differences from v2:**
- **No SSML `<break>` tags** — use ellipses (`...`), audio tags like `[short pause]`, or paragraph structure instead.
- **Voice selection matters more** — choose a voice with broad emotional range. IVC (Instant Voice Clone) or designed voices work best; PVC (Professional Voice Clone) is not fully optimized for v3 yet.
- **Stability slider is the main control:**

| Mode | `--stability` | Behavior | Best for |
|------|---------------|----------|----------|
| **Creative** | ~0.0–0.3 | Most emotional/expressive, prone to hallucinations | Dramatic reads, heavy tag usage |
| **Natural** | ~0.3–0.6 | Closest to original voice—balanced | General purpose |
| **Robust** | ~0.7–1.0 | Highly stable, less responsive to prompts | Production scripts, consistency |

> For maximum expressiveness with audio tags, use **Creative** or **Natural**. **Robust** dulls the effect of directional prompts.

**v3 audio tags** (place in square brackets inside the text):

- **Voice/delivery:** `[laughs]`, `[laughs harder]`, `[whispers]`, `[sighs]`, `[exhales]`, `[sarcastic]`, `[curious]`, `[excited]`, `[crying]`, `[snorts]`, `[mischievously]`
- **Sound effects:** `[gunshot]`, `[applause]`, `[clapping]`, `[explosion]`, `[swallows]`, `[gulps]`
- **Experimental:** `[strong French accent]`, `[sings]`, `[woo]`

**Punctuation has more impact in v3:**
- **CAPS** = louder/emphasized
- **Ellipses (`...`)** = pause + weight
- **Standard punctuation** drives natural rhythm

Example:
```bash
python tts_cli.py elevenlabs \
  --model eleven_v3 \
  -i script_tts_enhanced.md \
  --voice-id jkEc5MS24D4CCIhx92nw \
  --stability 0.35 \
  --similarity-boost 0.75 \
  -o out.mp3
```

Use `**--no-gui**` in scripts so `--voice-id` is required.

---

## 3. Voice Sampling (`voice-sample`)

Audition voices from Mistral or ElevenLabs **before** committing to one for a TTS run. The `voice-sample` command either plays a sample for a specific voice or opens the provider's interactive voice picker with a built-in **Play Sample** button.

### Provider-specific sample sources

| Provider     | How the sample is obtained                                                                      |
| ------------ | ----------------------------------------------------------------------------------------------- |
| `elevenlabs` | Downloads the voice's built-in `preview_url` mp3 (no API call needed for playback)              |
| `mistral`    | Generates a short TTS clip on-the-fly via the Voxtral API using a standard preview sentence     |

### Quick examples

```bash
# Play a specific ElevenLabs voice sample
python tts_cli.py voice-sample --provider elevenlabs --voice-id jkEc5MS24D4CCIhx92nw

# Play a specific Mistral voice sample
python tts_cli.py voice-sample --provider mistral --voice-id YOUR_VOICE_ID

# Interactive: pick provider → pick voice → play samples until you find one you like
python tts_cli.py voice-sample

# Save the sample audio to a file instead of playing it
python tts_cli.py voice-sample --provider elevenlabs --voice-id ID -o sample.mp3

# Use custom sample text (Mistral only)
python tts_cli.py voice-sample --provider mistral --voice-id ID --sample-text "Testing one two three."
```

### Flags

| Flag              | Purpose                                                                     |
| ----------------- | --------------------------------------------------------------------------- |
| `--provider` / `-p` | `mistral` or `elevenlabs` (omit to pick interactively)                    |
| `--voice-id`      | Voice id to sample (omit to open the provider's voice picker with preview)  |
| `--sample-text`   | Custom text for Mistral sample generation (default: a standard sentence)    |
| `--output` / `-o` | Save the sample audio to this path instead of playing it                    |
| `--no-gui`        | Headless mode — requires both `--provider` and `--voice-id`                 |

### Sampling in the voice pickers

The same **Play Sample** button is also available in the voice pickers shown by the `mistral` and `elevenlabs` commands when no `--voice-id` is supplied. Select a voice in the list, click **Play Sample** to hear it, and click **Use selected voice** when ready.

> **Tip:** Install [`pygame`](https://pypi.org/project/pygame/) for in-picker playback (no external media player window). Without it, samples open in your system's default audio player.
>
> ```bash
> pip install pygame
> ```

---

## Fish Audio API

[Fish Audio](https://fish.audio) exposes a simple `POST /v1/tts` endpoint. The model is passed in a `model` header and defaults to **`s2.1-pro-free`** — their current best model, free for developers under the Fair Use Policy with no hard character cap (see the [S2.1 Pro Free announcement](https://fish.audio/blog/s2-1-pro-free-api/)). It covers 83 languages.

Requires `FISH_API_KEY`. No extra dependency — uses the Python standard library.

```bash
# Default voice, mp3 output
python tts_cli.py fish -t "Hello from Fish Audio." -o out_fish.mp3

# Specific voice: copy the id from a fish.audio model URL (https://fish.audio/m/<id>)
python tts_cli.py fish -t "你好世界" -o out_fish.mp3 --reference-id ca3007f96ae7499ab87d27ea3599956a

# Paid model + WAV + lower-latency tier
python tts_cli.py fish -t "Streaming ready." -o out_fish.wav --model s2-pro --format wav --latency balanced
```

| Flag              | Default         | Notes                                                                                           |
| ----------------- | --------------- | ---------------------------------------------------------------------------------------------- |
| `--model`         | `s2.1-pro-free` | Fish model string (`s2.1-pro-free`, `s2-pro`, ...)                                             |
| `--reference-id`  | *(default voice)* | Voice/model id from `https://fish.audio/m/<id>`; omit for Fish's default voice                 |
| `--format`        | `mp3`           | `mp3` \| `wav` \| `opus` \| `flac` \| `pcm`                                                    |
| `--latency`       | *(server pick)* | Optional: `normal` \| `balanced`                                                               |
| `--generate-tags` | off             | Use an LLM to add audio/emotion tags before synthesis                                          |

**As a library:**

```python
from ivs_tts import synthesize_to_file, TTSProvider

synthesize_to_file(
    text="Hello from Fish Audio.",
    output=Path("out_fish.mp3"),
    provider=TTSProvider.fish,
    # reference_id="ca3007f96ae7499ab87d27ea3599956a",  # optional voice id
)
```

---

## NeuTTS Air (local, on-device)

[NeuTTS Air](https://github.com/neuphonic/neutts) by Neuphonic is an open-source (Apache 2.0), on-device TTS speech-language model with **instant voice cloning**. Unlike the API providers above, it runs **locally** — no API key, fully offline after the first model download. It uses a Q4 GGUF quantized backbone (`neuphonic/neutts-air-q4-gguf`, ~527 MB) via `llama-cpp-python`, so it runs in real time on CPU.

NeuTTS is **voice-cloning only**: there is no default voice. You must supply a reference clip **and its verbatim transcript** (the "prompt"), exactly like the `omnivoice`/`voxcpm` providers. Reference clips should be mono, 16–44 kHz, 3–15 seconds, clean.

**One-time setup** (these are heavy deps, so they're an optional extra — not in `requirements.txt`):

```bash
# 1. Python package — [all] pulls both llama-cpp-python (GGUF backbone)
#    AND onnxruntime (ONNX codec decoder). Both are needed for the default config.
pip install "neutts[all]"

# 2. espeak-ng phonemizer (system dependency)
#    macOS:   brew install espeak
#    Linux:   sudo apt install espeak-ng
#    Windows: choco install espeak-ng
#             (or download the .msi from the espeak-ng GitHub releases)
#    On Windows, ensure the espeak-ng install dir is on your PATH.
```

The model weights download automatically from Hugging Face on first run (your `HF_TOKEN` is used if present). No API key is required.

```bash
# Clone a voice: reference WAV + its transcript -> synthesise new text
python tts_cli.py neutts \
  -t "This is a completely different sentence in the cloned voice." \
  --ref dave.wav \
  --ref-text "My name is Dave, and um, I'm from London" \
  -o out_neutts.wav
```

| Flag           | Default                          | Notes                                                                       |
| -------------- | -------------------------------- | --------------------------------------------------------------------------- |
| `--backbone`   | `neuphonic/neutts-air-q4-gguf`   | HF repo of the GGUF backbone (also `…-q8-gguf`, `neutts-nano-*-q4/q8-gguf`) |
| `--codec`      | `neuphonic/neucodec`             | HF repo of the audio codec. Must support **encode** for cloning. The `neuphonic/neucodec-onnx-decoder*` variants are decode-only and **cannot** be used with `--ref` cloning. |
| `--device`     | `cpu`                            | `cpu` \| `cuda` \| `mps`                                                    |
| `--ref`        | *(required)*                     | Reference WAV for cloning (3–15s, mono, 16–44kHz)                           |
| `--ref-text`   | *(required)*                     | Verbatim transcript of the reference audio (or a `.txt` file path)          |
| `--pick-ref`   | off                              | Open a tkinter file picker for `--ref`                                      |

**As a library:**

```python
from ivs_tts import synthesize_to_file, TTSProvider

synthesize_to_file(
    text="This is a completely different sentence in the cloned voice.",
    output=Path("out_neutts.wav"),
    provider=TTSProvider.neutts,
    ref="dave.wav",
    ref_text="My name is Dave, and um, I'm from London",
)
```

> **Note:** the first run downloads ~0.5 GB+ of weights and needs `espeak-ng` + torch installed, so NeuTTS is not smoke-tested by this repo — install the extra and run the example above to verify on your machine.

---

## 4. OmniVoice (Hugging Face)

Works with any Space that exposes the same Gradio UI (e.g. `k2-fsa/OmniVoice`, `gubernac/OmniVoice`).

```bash
python tts_cli.py omnivoice -t "你好" -o out.wav --ref ref.wav

python tts_cli.py omnivoice --space gubernac/OmniVoice -t "Hello" -o out.wav --ref ref.wav --pick-ref
```

---

## 5. OpenBMB VoxCPM2 demo Space

```bash
python tts_cli.py voxcpm -t "Hello" -o out.wav --ref ref.wav
```

---

## 6. Any Hugging Face Space

**Inspect** the Space to see routes and the **order** of parameters:

```bash
python tts_cli.py inspect gubernac/SAM3-Gemma4-CUDA
```

Call a route with a **JSON array** of arguments in Gradio order (file paths as strings are uploaded by `gradio_client`):

```bash
python tts_cli.py space --space gubernac/SAM3-Gemma4-CUDA --api-name "/whatever" --args-json "[...]" -o result.bin
```

Optional: splice text or a reference file path into the JSON array by index:

```bash
python tts_cli.py space --space user/Space --api-name "/predict" --args-json "[]" -t "hello" --inject-text 0 -o out.wav
```

---

## 7. `mistralai/voxtral-tts-demo` (Hugging Face Space)

> The [Voxtral TTS demo Space](https://huggingface.co/spaces/mistralai/voxtral-tts-demo) uses **Sign in with Hugging Face** (OAuth) in the UI, so it is meant for the browser, not unattended CLI use.
>
> For automation, use the `**mistral`** subcommand against the official API (`ref_audio` and `voice_id`).

---

## Interactive mode (`mistral`, `elevenlabs`, `omnivoice`, `voxcpm`)

If you only pass an output path (e.g. `python tts_cli.py mistral -o out.mp3`) and omit **both** text (`-t` / `-T`) **and** voice source (`--ref` / `--voice-id`), the CLI opens:

1. A **text window** — type or paste copy, or use **Load text file…** for a `.txt` / `.md` file
2. A **voice source** step:
  - `**mistral`** — a small window that loads your [saved voices](https://docs.mistral.ai/capabilities/audio/text_to_speech/voices) from the API (scrollable list; double-click or **Use selected voice**), or **Reference audio file…** for one-off cloning. If the voices API fails, you can still choose a file. A **Play Sample** button generates and plays a short TTS clip for the selected voice.
  - `**elevenlabs`** — a scrollable list of voices from your ElevenLabs account (double-click or **Use selected voice**). A **Play Sample** button downloads and plays the voice's built-in preview clip. You can also use `--pick-model` to choose a TTS model from a dialog.
  - `**omnivoice` / `voxcpm`** — a **reference audio** file picker only (those Spaces do not use saved-voice libraries).

Use `**--no-gui`** for scripts or CI so missing `-t`/`-T` or `--ref` / `--voice-id` is an error instead of opening dialogs.

- `--voice-id` — saved voice id (skips the voice-source dialog when set)  
- `--ref PATH` — path to a reference clip (optional if dialogs are allowed; Mistral and HF only)  
- `--pick-ref` — on `**mistral`**, skip the saved-voice list and open only the reference file picker; on `**omnivoice` / `voxcpm`**, open the reference picker (same as before)

---

## Implementation notes

- Gradio outputs are written from a returned file path, or from `(sample_rate, numpy)` using the standard library `wave` module.
- OmniVoice clone uses `/_clone_fn`; VoxCPM uses `/generate`, matching the live Spaces.
- Source: `tts_cli.py` (`cmd_mistral`, `cmd_voices`, `cmd_voice_create`, `cmd_elevenlabs`, `cmd_elevenlabs_models`, `cmd_elevenlabs_voices`, `cmd_elevenlabs_voice_create`, `cmd_voice_sample`, `cmd_omnivoice`, `cmd_voxcpm`, `cmd_space`, `cmd_inspect`).

