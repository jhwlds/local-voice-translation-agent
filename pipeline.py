import subprocess
from pathlib import Path

import mlx_whisper
from translate import load_model, translate

WHISPER = "mlx-community/whisper-small-mlx"
TTS = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
DEFAULT_REF_AUDIO = "tts/reference.wav"
DEFAULT_REF_TEXT = (
    "Hello, my name is Ho-Won. This is testing testing. Thank you."
)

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
            path_or_hf_repo=WHISPER,
        )
        ref_text = result["text"].strip()
        if not ref_text:
            raise ValueError(
                "Could not transcribe the reference audio. "
                "Try a clearer clip or leave it empty for the built-in default."
            )
        return ref_path, ref_text

    return DEFAULT_REF_AUDIO, DEFAULT_REF_TEXT


def run(
    audio,
    nllb_variant: str = "original",
    use_input_as_ref: bool = True,
    direction: str = "en_to_ko",
    ref_audio: str | None = None,
):
    direction = direction.lower()
    if direction not in _DIRECTION_CONFIG:
        raise ValueError(f"Unknown direction: {direction!r}")

    cfg = _DIRECTION_CONFIG[direction]
    load_model(nllb_variant)
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=WHISPER,
        language=cfg["whisper"],
    )
    source_text = result["text"].strip()
    translated = translate(source_text, direction=direction)

    ref_path, ref_text = _resolve_reference(
        str(audio),
        source_text,
        use_input_as_ref=use_input_as_ref,
        ref_audio=ref_audio,
    )

    subprocess.run([
        "uv", "run", "--project", "tts",
        "mlx_audio.tts.generate",
        "--model", TTS,
        "--text", translated,
        "--ref_audio", ref_path,
        "--ref_text", ref_text,
        "--lang_code", cfg["tts_lang"],
        "--output_path", "tts/output",
    ], check=True)

    output = Path("tts/output/audio_000.wav").resolve()
    return source_text, translated, str(output)


if __name__ == "__main__":
    print(run("test.m4a"))