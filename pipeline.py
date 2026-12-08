import os
import subprocess
from pathlib import Path

import mlx_whisper
from model_cache import resolve_model
from translate import load_model, translate

WHISPER = "mlx-community/whisper-small-mlx"
TTS = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
_DIRECTION_CONFIG: dict[str, dict[str, str]] = {
    "en_to_ko": {"whisper": "en", "tts_lang": "Korean"},
    "ko_to_en": {"whisper": "ko", "tts_lang": "English"},
}


def _resolve_reference(
    input_audio: str,
    input_transcript: str,
    *,
    use_input_as_ref: bool,
    ref_audio: str | None = None,
) -> tuple[str, str]:
    if use_input_as_ref:
        text = input_transcript.strip()
        if not text:
            raise ValueError("Input transcript is empty; cannot use it as reference text.")
        return input_audio, text

    if ref_audio is not None and str(ref_audio).strip():
        ref_path = str(ref_audio)
        result = mlx_whisper.transcribe(
            ref_path,
            path_or_hf_repo=resolve_model(WHISPER),
        )
        ref_text = result["text"].strip()
        if not ref_text:
            raise ValueError(
                "Could not transcribe the reference audio. "
                "Try a clearer clip or leave it empty for the built-in default."
            )
        return ref_path, ref_text

    raise ValueError(
        "Reference voice is required when not using the source clip. "
        "Upload or record a reference in the app, or enable "
        "\"Use input audio as voice reference\"."
    )


def _synthesize_speech(
    translated: str,
    direction: str,
    ref_path: str,
    ref_text: str,
) -> str:
    cfg = _DIRECTION_CONFIG[direction]
    # Make sure the TTS model is in the local cache (downloads on first use, falls back to
    # the cache when offline); the subprocess then reads it without touching the network.
    resolve_model(TTS)
    subprocess.run([
        "uv", "run", "--project", "tts",
        "mlx_audio.tts.generate",
        "--model", TTS,
        "--text", translated,
        "--ref_audio", ref_path,
        "--ref_text", ref_text,
        "--lang_code", cfg["tts_lang"],
        "--output_path", "tts/output",
    ], check=True, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    return str(Path("tts/output/audio_000.wav").resolve())


def run_from_transcript(
    source_text: str,
    audio_path: str,
    *,
    nllb_variant: str = "original",
    use_input_as_ref: bool = False,
    direction: str = "en_to_ko",
    ref_audio: str | None = None,
) -> tuple[str, str, str]:
    direction = direction.lower()
    if direction not in _DIRECTION_CONFIG:
        raise ValueError(f"Unknown direction: {direction!r}")

    source_text = source_text.strip()
    if not source_text:
        raise ValueError("Source transcript is empty.")

    load_model(nllb_variant)
    translated = translate(source_text, direction=direction)

    ref_path, ref_text = _resolve_reference(
        audio_path,
        source_text,
        use_input_as_ref=use_input_as_ref,
        ref_audio=ref_audio,
    )
    out_audio = _synthesize_speech(translated, direction, ref_path, ref_text)
    return source_text, translated, out_audio


def run(
    audio,
    nllb_variant: str = "original",
    use_input_as_ref: bool = False,
    direction: str = "en_to_ko",
    ref_audio: str | None = None,
):
    direction = direction.lower()
    if direction not in _DIRECTION_CONFIG:
        raise ValueError(f"Unknown direction: {direction!r}")

    cfg = _DIRECTION_CONFIG[direction]
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=resolve_model(WHISPER),
        language=cfg["whisper"],
    )
    source_text = result["text"].strip()
    return run_from_transcript(
        source_text,
        str(audio),
        nllb_variant=nllb_variant,
        use_input_as_ref=use_input_as_ref,
        direction=direction,
        ref_audio=ref_audio,
    )


if __name__ == "__main__":
    print(run("test.m4a"))