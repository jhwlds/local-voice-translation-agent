
# Local Voice Translator (CS 479 Final)

Bidirectional **English ↔ Korean** speech-to-speech translation on **Apple Silicon Macs**, with **all inference running locally** on your Mac after the one-time model downloads. No cloud translation APIs.

Tested on an M3 MacBook Air (24 GB RAM).

## What it does

1. **Whisper Small (MLX)** — speech → text (EN or KO)
2. **NLLB** — text translation (choose one of three models)
3. **Qwen3-TTS (MLX)** — translated text → speech with optional voice cloning
4. **Gradio** — web UI at `http://127.0.0.1:7860`

### Translation models (Hugging Face)

| UI name | Hub repo | Notes |
|--------|----------|--------|
| Original NLLB | `facebook/nllb-200-distilled-600M` | Baseline |
| A14 Fine-Tuned NLLB | `jhwlds/nllb-a14-en-ko` | Course fine-tune |
| Everyday Fine-Tuned NLLB | `jhwlds/nllb-everyday-en-ko` | Course fine-tune |

Models download automatically the first time you select them in the app. They are cached under `~/.cache/huggingface/` (not in this repo). Only **one** NLLB model is loaded in memory at a time.

### Offline use

Whisper, NLLB, and Qwen3-TTS all run on your machine; Hugging Face is only used to download model files. After each model has been downloaded once, `uv run python app.py` works **with or without internet** — no environment variables needed.

The app is **local-first**: for each model it checks the local cache first and uses it directly, without contacting Hugging Face. Only a model that is missing from the cache is downloaded.

- Each model needs internet **once** (Whisper and TTS on the first Submit, each NLLB model the first time you select it). To pre-download everything before going offline, run a Submit with each of the three translation models once.
- Cached models load with no network access, so there is no delay when offline.
- If a model was never downloaded, the app shows an error that an **initial download is required**; connect to the internet once and try again.

## Requirements

- **Mac with Apple Silicon** (M1/M2/M3 or later)
- **Python 3.11** (see `.python-version`)
- **[uv](https://docs.astral.sh/uv/)** package manager
- **FFmpeg**: `brew install ffmpeg`
- **Internet** for the first run only (model downloads). After that, everything runs locally, offline if needed.
- **Disk**: several GB free for Whisper, NLLB, and TTS caches
- **RAM**: 16 GB minimum recommended; 24 GB comfortable when switching large models

## Setup (instructor / grader)

From an empty folder, run the commands below **in order** at the repo root (`cd` once after clone). When they finish without errors, setup is done—then start the app in [Run](#run).

```bash
git clone https://github.com/jhwlds/local-voice-translation-agent.git
cd local-voice-translation-agent   # stay in the repo root for all commands below

# Main virtualenv → .venv/ (Whisper, NLLB, Gradio)
uv venv --python 3.11
uv sync --locked

# TTS virtualenv → tts/.venv/ (--project tts points at the tts/ subfolder; do not cd into tts/)
uv venv --python 3.11 --project tts
uv sync --project tts --locked
```

`uv run …` uses these envs automatically; you do **not** need `source .venv/bin/activate` unless you prefer an activated shell.

**That’s it for setup.** Next: `uv run python app.py` ([Run](#run)).

### Voice reference (in the app)

No extra audio files are required for a normal demo.

| Setting | What happens |
|--------|----------------|
| **Unchecked** (default) | **Reference voice** is shown next to source audio — **upload or record** a short (~5–15 s) clip there (required). Whisper transcribes it for `ref_text` automatically. |
| **“Use input audio as voice reference” checked** | TTS clones from the same clip you are translating (source upload or mic). |

**Tip:** For a separate reference clip, record in the **output language** of your direction — **Korean** for English → Korean, **English** for Korean → English. That usually gives more natural pronunciation in the generated speech. Using the source clip as the reference (checkbox on) is fine for demos but may carry a foreign accent in the output language.

## Run

```bash
uv run python app.py
```

Open **http://127.0.0.1:7860** in a browser.

1. Upload or record **source audio**.
2. Pick **direction** (EN→KO or KO→EN).
3. Pick a **translation model** (first selection may take a minute to download).
4. Choose **voice reference** (same clip as source, or a separate upload/recording).
5. Click **Submit**.

## Verify installation

Quick text-only check (all three NLLB models, both directions):

```bash
PYTHONPATH=. uv run python scripts/verify_nllb_models.py
```

Full speech pipeline with the Everyday model (requires `test.m4a` or your own file):

```bash
PYTHONPATH=. uv run python scripts/verify_nllb_models.py --pipeline-audio test.m4a
```

## Project layout

```text
app.py           # Gradio UI
pipeline.py      # Whisper → translate → TTS
translate.py     # NLLB load/translate (Hugging Face)
model_cache.py   # Local-first model lookup, download only if not cached
scripts/         # Optional verification
tts/             # Separate uv project for MLX-Audio
```

## Troubleshooting

| Issue | What to try |
|-------|----------------|
| Model download fails | Check network; confirm Hub repos are reachable; free disk space |
| "An initial download is required" | That model was never downloaded; connect to the internet once and retry |
| `No Metal device` / MLX errors | Use Apple Silicon Mac; not supported on Intel-only Macs for MLX paths |
| TTS subprocess fails | Run `uv sync --project tts --locked` again |
| Korean→English sounds accented when cloning from Korean input | Uncheck input-as-reference; **record or upload an English** reference clip in the app |
| Out of memory | Close other apps; use **Original NLLB** first; avoid rapid model switching |

## Limitations

- **Intel Macs**: MLX Whisper/TTS expect Apple Silicon; translation (PyTorch) may run on CPU but the full app is intended for M-series Macs.
- Fine-tuned repos are named **en–ko**; **KO→EN** works via NLLB language codes but may be weaker than EN→KO.
- First load of each NLLB variant downloads weights from Hugging Face (can take 1–2 minutes on a slow connection).

## License / attribution

Course project; NLLB and Qwen weights subject to their respective Hugging Face model licenses.