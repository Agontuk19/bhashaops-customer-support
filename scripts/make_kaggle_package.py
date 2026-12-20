"""Packs everything the Kaggle run needs into kaggle_package/bhashaops_extractor_pkg.zip (no test data inside).

  python3 scripts/make_kaggle_package.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "scripts/train_lora.py", "scripts/eval_adapter.py", "scripts/kaggle_run_extractor.py", "scripts/eval_lib.py",
    "scripts/run_eval.py", "scripts/validate_dataset.py",
    "data/kb_v1.json",
    "data/sft/train_extraction_chat_v1.jsonl", "data/sft/val_extraction_chat_v1.jsonl",
    "data/sft/folds_v1.json", "data/sft/split_manifest_v1.json",
    "data/full/train_extraction_v1.jsonl",           # gold labels of TRAIN records, for scoring
]


def main():
    out = ROOT / "kaggle_package"
    out.mkdir(exist_ok=True)
    z = out / "bhashaops_extractor_pkg.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in FILES:
            assert (ROOT / f).exists(), f
            assert "test" not in Path(f).name.replace("kaggle", ""), f"refusing to pack a test file: {f}"
            zf.write(ROOT / f, f)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    assert not any("test_" in n for n in names), "test data found in package"
    print(f"{z}  {z.stat().st_size / 1e6:.1f} MB, {len(names)} files")
    for n in names:
        print("  ", n)


if __name__ == "__main__":
    main()
