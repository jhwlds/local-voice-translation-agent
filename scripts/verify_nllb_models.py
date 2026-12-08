"""Verify all NLLB variants (both directions) and optional speech pipeline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from translate import MODEL_IDS, load_model, last_load_seconds, translate

EN_SAMPLE = "The weather is nice today."
KO_SAMPLE = "오늘 날씨가 정말 좋아요."


def bench_variant(variant: str) -> dict[str, float | str]:
    load_model(variant)
    load_s = last_load_seconds() or 0.0

    t0 = time.perf_counter()
    en_ko = translate(EN_SAMPLE, direction="en_to_ko")
    en_ko_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    ko_en = translate(KO_SAMPLE, direction="ko_to_en")
    ko_en_s = time.perf_counter() - t0

    return {
        "repo": MODEL_IDS[variant],
        "load_s": load_s,
        "en_ko": en_ko,
        "en_ko_s": en_ko_s,
        "ko_en": ko_en,
        "ko_en_s": ko_en_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipeline-audio",
        type=Path,
        help="Optional audio file for full pipeline run with everyday model",
    )
    args = parser.parse_args()

    print("Device tests use translate.py (MPS when available).\n")
    for variant in MODEL_IDS:
        print(f"=== {variant} ({MODEL_IDS[variant]}) ===")
        try:
            stats = bench_variant(variant)
        except Exception as e:
            print(f"FAILED: {e}\n")
            continue
        print(f"  load: {stats['load_s']:.2f}s")
        print(f"  EN→KO ({stats['en_ko_s']:.3f}s): {stats['en_ko']}")
        print(f"  KO→EN ({stats['ko_en_s']:.3f}s): {stats['ko_en']}")
        print()

    if args.pipeline_audio is not None:
        from pipeline import run

        audio = str(args.pipeline_audio)
        print(f"=== Pipeline (everyday) on {audio} ===")
        t0 = time.perf_counter()
        source, translated, out_wav = run(
            audio,
            nllb_variant="everyday",
            use_input_as_ref=False,
            direction="en_to_ko",
        )
        elapsed = time.perf_counter() - t0
        print(f"  total pipeline: {elapsed:.2f}s")
        print(f"  source: {source[:120]}...")
        print(f"  translation: {translated[:120]}...")
        print(f"  audio: {out_wav}")


if __name__ == "__main__":
    main()