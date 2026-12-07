import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_ID = "facebook/nllb-200-distilled-600M"
A14_CHECKPOINT = Path("models/nllb-a14/best.pt")
DEVICE = "mps"

_DIRECTION_LANGS: dict[str, tuple[str, str]] = {
    "en_to_ko": ("eng_Latn", "kor_Hang"),
    "ko_to_en": ("kor_Hang", "eng_Latn"),
}

_tokenizer: AutoTokenizer | None = None
_model: AutoModelForSeq2SeqLM | None = None
_current_variant: str | None = None


def load_model(variant: str = "original") -> None:
    """Load one NLLB variant at a time (original or a14 fine-tuned)."""
    global _tokenizer, _model, _current_variant

    variant = variant.lower()
    if variant not in ("original", "a14"):
        raise ValueError(f"Unknown NLLB variant: {variant!r}")

    if _current_variant == variant and _model is not None:
        return

    if _model is not None:
        del _model
        _model = None
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print(f"Loading NLLB ({variant})...")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, src_lang="eng_Latn")
    _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)

    if variant == "a14":
        checkpoint = torch.load(A14_CHECKPOINT, map_location="cpu", weights_only=False)
        _model.load_state_dict(checkpoint["model"], strict=True)

    _model = _model.to(DEVICE)
    _model.eval()
    _current_variant = variant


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

    inputs = _tokenizer(text, return_tensors="pt").to(DEVICE)

    with torch.inference_mode():
        output = _model.generate(
            **inputs,
            forced_bos_token_id=tgt_token_id,
            max_new_tokens=128,
        )

    return _tokenizer.batch_decode(output, skip_special_tokens=True)[0]


if __name__ == "__main__":
    load_model("original")
    text = "Hello, my name is Howon. This is a test for my machine translation project."

    print("English:", text)
    print("Korean:", translate(text, direction="en_to_ko"))
    print("Back to English:", translate("안녕하세요.", direction="ko_to_en"))