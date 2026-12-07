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


def _resolve_reference(
    input_audio: str,
    input_transcript: str,
    *,
    use_input_as_ref: bool,
) -> tuple[str, str]:
    if use_input_as_ref:
        text = input_transcript.strip()
        if not text:
            raise ValueError("Input transcript is empty; cannot use it as reference text.")
        return input_audio, text
    return DEFAULT_REF_AUDIO, DEFAULT_REF_TEXT


def run(
    audio,
    nllb_variant: str = "original",
    use_input_as_ref: bool = True,
):
    load_model(nllb_variant)
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=WHISPER,
        language="en",
    )
    english = result["text"].strip()
    korean = translate(english)

    ref_path, ref_text = _resolve_reference(
        str(audio),
        english,
        use_input_as_ref=use_input_as_ref,
    )

    subprocess.run([
        "uv", "run", "--project", "tts",
        "mlx_audio.tts.generate",
        "--model", TTS,
        "--text", korean,
        "--ref_audio", ref_path,
        "--ref_text", ref_text,
        "--lang_code", "Korean",
        "--output_path", "tts/output",
    ], check=True)

    output = Path("tts/output/audio_000.wav").resolve()
    return english, korean, str(output)


if __name__ == "__main__":
    print(run("test.m4a"))