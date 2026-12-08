import time
from typing import Final

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from model_cache import resolve_model

MODEL_IDS: Final[dict[str, str]] = {
    "original": "facebook/nllb-200-distilled-600M",
    "a14": "jhwlds/nllb-a14-en-ko",
    "everyday": "jhwlds/nllb-everyday-en-ko",
}

MODEL_CHOICES: Final[list[tuple[str, str]]] = [
    ("Original NLLB", "original"),
    ("A14 Fine-Tuned NLLB", "a14"),
    ("Everyday Fine-Tuned NLLB", "everyday"),
]

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_SOURCE_LENGTH = 96
MAX_NEW_TOKENS = 96

_DIRECTION_LANGS: dict[str, tuple[str, str]] = {
    "en_to_ko": ("eng_Latn", "kor_Hang"),
    "ko_to_en": ("kor_Hang", "eng_Latn"),
}

_tokenizer: AutoTokenizer | None = None
_model: AutoModelForSeq2SeqLM | None = None
_current_variant: str | None = None
_last_load_seconds: float | None = None


def last_load_seconds() -> float | None:
    return _last_load_seconds


def _clear_loaded_model() -> None:
    global _tokenizer, _model, _current_variant
    if _model is not None:
        del _model
        _model = None
    _tokenizer = None
    _current_variant = None
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_model(variant: str = "original") -> None:
    """Load one NLLB checkpoint from Hugging Face (cached after first download)."""
    global _tokenizer, _model, _current_variant, _last_load_seconds

    variant = variant.lower()
    if variant not in MODEL_IDS:
        raise ValueError(
            f"Unknown NLLB variant: {variant!r}. "
            f"Choose from: {', '.join(MODEL_IDS)}"
        )

    if _current_variant == variant and _model is not None and _tokenizer is not None:
        return

    repo_id = MODEL_IDS[variant]
    # Resolve first: downloads on first use, falls back to the local cache when offline,
    # and raises a clear error (keeping the currently loaded model) if neither works.
    local_path = resolve_model(repo_id)
    _clear_loaded_model()

    print(f"Loading NLLB ({variant}) from {repo_id} ...")
    t0 = time.perf_counter()
    try:
        _tokenizer = AutoTokenizer.from_pretrained(local_path)
        _model = AutoModelForSeq2SeqLM.from_pretrained(local_path)
    except OSError as e:
        _clear_loaded_model()
        raise RuntimeError(
            f"Could not load model '{repo_id}' from {local_path}. The cached files may be "
            "incomplete: connect to the internet once and run the app again to re-download."
        ) from e
    except Exception as e:
        _clear_loaded_model()
        raise RuntimeError(f"Failed to load model '{repo_id}': {e}") from e

    _model = _model.to(DEVICE)
    _model.eval()
    _current_variant = variant
    _last_load_seconds = time.perf_counter() - t0
    print(f"NLLB ({variant}) ready on {DEVICE} in {_last_load_seconds:.2f}s")


def translate(
    text: str,
    direction: str = "en_to_ko",
    variant: str | None = None,
) -> str:
    direction = direction.lower()
    if direction not in _DIRECTION_LANGS:
        raise ValueError(f"Unknown direction: {direction!r}")

    if variant is not None:
        load_model(variant)
    elif _model is None:
        load_model("original")

    assert _tokenizer is not None and _model is not None

    src_lang, tgt_lang = _DIRECTION_LANGS[direction]
    _tokenizer.src_lang = src_lang
    tgt_token_id = _tokenizer.convert_tokens_to_ids(tgt_lang)

    inputs = _tokenizer(
        text,
        return_tensors="pt",
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
    ).to(DEVICE)

    with torch.inference_mode():
        output = _model.generate(
            **inputs,
            forced_bos_token_id=tgt_token_id,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=1,
            do_sample=False,
        )

    return _tokenizer.batch_decode(output, skip_special_tokens=True)[0]


if __name__ == "__main__":
    load_model("original")
    text = "Hello, my name is Howon. This is a test for my machine translation project."

    print("English:", text)
    print("Korean:", translate(text, direction="en_to_ko"))
    print("Back to English:", translate("안녕하세요.", direction="ko_to_en"))