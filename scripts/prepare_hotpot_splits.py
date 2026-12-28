"""Leak-free stratified HotpotQA Distractor splitter (`dev_20` / `test_120`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of a file in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_splits(
    input_path: Path,
    out_dir: Path,
    manifest_path: Path,
    *,
    seed: int = 42,
    dev_bridge: int = 14,
    dev_comparison: int = 6,
    test_bridge: int = 80,
    test_comparison: int = 40,
) -> dict[str, Any]:
    """Stratify HotpotQA Distractor by `type` into strictly disjoint `dev_20` and `test_120`."""
    raw: list[dict[str, Any]] = json.loads(input_path.read_text(encoding="utf-8"))
    dataset_sha256 = sha256_file(input_path)

    bridge_items = sorted(
        (item for item in raw if item.get("type") == "bridge"),
        key=lambda x: str(x["_id"]),
    )
    comparison_items = sorted(
        (item for item in raw if item.get("type") == "comparison"),
        key=lambda x: str(x["_id"]),
    )

    if len(bridge_items) < dev_bridge + test_bridge:
        raise ValueError(
            f"Not enough bridge items: have {len(bridge_items)}, "
            f"need {dev_bridge + test_bridge}"
        )
    if len(comparison_items) < dev_comparison + test_comparison:
        raise ValueError(
            f"Not enough comparison items: have {len(comparison_items)}, "
            f"need {dev_comparison + test_comparison}"
        )

    rng = random.Random(seed)
    rng.shuffle(bridge_items)
    rng.shuffle(comparison_items)

    dev_items = bridge_items[:dev_bridge] + comparison_items[:dev_comparison]
    test_items = (
        bridge_items[dev_bridge : dev_bridge + test_bridge]
        + comparison_items[dev_comparison : dev_comparison + test_comparison]
    )
    rng.shuffle(dev_items)
    rng.shuffle(test_items)

    dev_ids = [str(item["_id"]) for item in dev_items]
    test_ids = [str(item["_id"]) for item in test_items]
    if not set(dev_ids).isdisjoint(test_ids):
        raise RuntimeError("Leakage detected: dev and test splits overlap!")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    dev_file = out_dir / "dev_20.json"
    test_file = out_dir / "test_120.json"
    dev_file.write_text(json.dumps(dev_items, ensure_ascii=False, indent=2), encoding="utf-8")
    test_file.write_text(json.dumps(test_items, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest: dict[str, Any] = {
        "source_filename": input_path.name,
        "source_sha256": dataset_sha256,
        "source_total_examples": len(raw),
        "seed": seed,
        "disjoint_verified": True,
        "splits": {
            "dev_20": {
                "total": len(dev_items),
                "bridge": dev_bridge,
                "comparison": dev_comparison,
                "items": [{"id": str(x["_id"]), "type": str(x["type"])} for x in dev_items],
            },
            "test_120": {
                "total": len(test_items),
                "bridge": test_bridge,
                "comparison": test_comparison,
                "items": [{"id": str(x["_id"]), "type": str(x["type"])} for x in test_items],
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate leak-free HotpotQA dev_20 / test_120.")
    parser.add_argument("--input", type=Path, required=True, help="hotpot_dev_distractor_v1.json")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/splits_manifest.json"),
        help="Lightweight manifest path",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = prepare_splits(args.input, args.out_dir, args.manifest, seed=args.seed)
    print(
        json.dumps(
            {
                "source_total": manifest["source_total_examples"],
                "source_sha256": manifest["source_sha256"],
                "dev_20": manifest["splits"]["dev_20"]["total"],
                "test_120": manifest["splits"]["test_120"]["total"],
                "manifest": str(args.manifest),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
