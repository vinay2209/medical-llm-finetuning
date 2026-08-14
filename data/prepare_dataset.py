"""Download the medical instruction dataset and split it into train/val/test JSONL files.

Usage:
    python data/prepare_dataset.py --config configs/qlora_mistral7b_medical.yaml

Produces:
    data/processed/train.jsonl
    data/processed/val.jsonl
    data/processed/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompt_utils import load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qlora_mistral7b_medical.yaml")
    parser.add_argument("--out-dir", default="data/processed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    ds_cfg = config["dataset"]

    # Imported lazily: only needed when actually downloading data, not for tests.
    from datasets import load_dataset

    print(f"Loading dataset: {ds_cfg['name']}")
    dataset = load_dataset(ds_cfg["name"], split=ds_cfg.get("text_split", "train"))

    if ds_cfg.get("max_examples"):
        dataset = dataset.shuffle(seed=ds_cfg["seed"]).select(
            range(min(ds_cfg["max_examples"], len(dataset)))
        )

    required_cols = {"instruction", "input", "output"}
    missing = required_cols - set(dataset.column_names)
    if missing:
        raise ValueError(
            f"Dataset is missing expected Alpaca-style columns {missing}. "
            f"Found columns: {dataset.column_names}. Adjust prepare_dataset.py "
            "if you swap in a differently-formatted dataset."
        )

    val_frac = ds_cfg.get("val_fraction", 0.05)
    test_frac = ds_cfg.get("test_fraction", 0.05)
    seed = ds_cfg.get("seed", 42)

    split1 = dataset.train_test_split(test_size=val_frac + test_frac, seed=seed)
    train_split = split1["train"]
    remainder = split1["test"]

    rel_test = test_frac / (val_frac + test_frac)
    split2 = remainder.train_test_split(test_size=rel_test, seed=seed)
    val_split, test_split = split2["train"], split2["test"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, split in [("train", train_split), ("val", val_split), ("test", test_split)]:
        out_path = out_dir / f"{name}.jsonl"
        with open(out_path, "w") as f:
            for row in split:
                f.write(json.dumps(row) + "\n")
        print(f"  wrote {len(split):>6} examples -> {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
