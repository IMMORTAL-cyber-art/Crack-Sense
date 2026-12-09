"""Integrity checks for the supplied Crack Sense training data pack."""
from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def validate_training_pack(pack_dir: str | Path) -> dict:
    """Audit paths, labels, dimensions, masks, duplicates and split leakage.

    Filename/mask disagreements are reported and excluded by the segmentation
    loader until their review_status is explicitly resolved.
    """
    pack = Path(pack_dir)
    report: dict = {"classification": {}, "segmentation": {}, "errors": [], "warnings": []}
    cls = pack / "classification" / "sdnet2018_balanced_1000"
    manifest = pack / "classification" / "sdnet2018_balanced_1000_manifest.csv"
    rows = []
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ccounts = Counter()
    groups: dict[str, set[str]] = defaultdict(set)
    c_hashes: dict[str, set[str]] = defaultdict(set)
    c_hash_paths: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for row in rows:
        split, label = row["split"], row["label"]
        if split not in {"train", "val", "test"} or label not in {"crack", "non_crack"}:
            report["errors"].append(f"Invalid classification split/label: {row}")
            continue
        ccounts[(split, label)] += 1
        path = pack / row["pack_relative_path"]
        if not path.is_file():
            report["errors"].append(f"Missing classification image: {path}")
            continue
        expected = cls / split / label / Path(row["source_filename"]).name
        if path.resolve() != expected.resolve():
            report["errors"].append(f"Classification path disagrees with label/split: {path}")
        groups[row["source_group_id"]].add(split)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        c_hashes[digest].add(split)
        c_hash_paths[digest].append(str(path))
        if str(path.resolve()) in seen:
            report["errors"].append(f"Duplicate classification path: {path}")
        seen.add(str(path.resolve()))
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception as exc:
            report["errors"].append(f"Unreadable classification image {path}: {exc}")
    expected = {("train", "crack"): 350, ("train", "non_crack"): 350,
                ("val", "crack"): 75, ("val", "non_crack"): 75,
                ("test", "crack"): 75, ("test", "non_crack"): 75}
    if ccounts != expected:
        report["errors"].append(f"Classification counts mismatch: {dict(ccounts)}")
    manifest_paths = {str((pack / row["pack_relative_path"]).resolve()) for row in rows}
    disk_paths = {str(p.resolve()) for split in ("train", "val", "test")
                  for label in ("crack", "non_crack") for p in (cls / split / label).glob("*") if p.is_file()}
    unlisted = sorted(disk_paths - manifest_paths)
    if unlisted:
        report["errors"].append(f"Classification images absent from manifest: {unlisted[:10]}")
    group_leaks = [k for k, v in groups.items() if len(v) > 1]
    duplicate_leaks = [k for k, v in c_hashes.items() if len(v) > 1]
    duplicate_groups = [v for v in c_hash_paths.values() if len(v) > 1]
    report["classification"] = {"rows": len(rows), "counts": {f"{s}/{l}": n for (s, l), n in ccounts.items()}, "group_leaks": group_leaks,
                                "duplicate_hash_count": len(c_hashes), "duplicate_groups": duplicate_groups,
                                "cross_split_duplicate_hashes": duplicate_leaks}
    if group_leaks or duplicate_leaks or duplicate_groups:
        report["errors"].append("Classification source-group or exact-duplicate leakage detected")

    seg = pack / "segmentation" / "fresh_concrete"
    image_hash_splits: dict[str, set[str]] = defaultdict(set)
    pairs = 0
    dimensions_bad, invalid_masks, missing_images, missing_masks = [], [], [], []
    mask_labels = Counter()
    contradictions = []
    invalid_labels = []
    image_hash_paths: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split in ("train", "val", "test"):
        image_dir, mask_dir = seg / "images" / split, seg / "masks" / split
        images = {p.stem: p for p in image_dir.glob("*") if p.is_file()}
        masks = {p.stem: p for p in mask_dir.glob("*") if p.is_file()}
        missing_masks.extend(f"{split}/{s}" for s in images.keys() - masks.keys())
        missing_images.extend(f"{split}/{s}" for s in masks.keys() - images.keys())
        for stem in sorted(images.keys() & masks.keys()):
            ip, mp = images[stem], masks[stem]
            pairs += 1
            if not (ip.name.lower().startswith("crack_") or ip.name.lower().startswith("non_crack_")):
                invalid_labels.append(str(ip))
            try:
                with Image.open(ip) as im:
                    im.load()
                    image_size = im.size
                    if im.mode != "RGB":
                        dimensions_bad.append(f"Image channel mode {im.mode}: {ip}")
                with Image.open(mp) as mask:
                    mask.load()
                    values = np.unique(np.asarray(mask))
                    vals = set(map(int, values))
                    binary_values = vals.issubset({0, 1}) or vals.issubset({0, 255})
                    if mask.mode not in {"L", "1"} or not binary_values:
                        invalid_masks.append({"path": str(mp), "mode": mask.mode, "values": values.tolist()})
                    if image_size != mask.size:
                        dimensions_bad.append({"image": str(ip), "mask": str(mp), "image_size": image_size, "mask_size": mask.size})
                    positive = bool(np.any(np.asarray(mask) > 0))
                    named_crack = ip.name.lower().startswith("crack_")
                    mask_labels[(split, "crack" if named_crack else "non_crack", positive)] += 1
                    if positive != named_crack:
                        contradictions.append({"split": split, "image": ip.name, "mask": mp.name,
                                              "filename_says": "crack" if named_crack else "non_crack",
                                              "mask_has_positive_pixels": positive})
                digest = hashlib.sha256(ip.read_bytes()).hexdigest()
                image_hash_splits[digest].add(split)
                image_hash_paths[digest].append((split, str(ip)))
            except Exception as exc:
                dimensions_bad.append(f"Unreadable pair {ip} / {mp}: {exc}")
    duplicate_leak = [h for h, ss in image_hash_splits.items() if len(ss) > 1]
    duplicate_groups = [v for v in image_hash_paths.values() if len(v) > 1]
    report["segmentation"] = {"paired_count": pairs, "split_counts": {s: sum(1 for p in (seg / "images" / s).glob("*" ) if p.is_file()) for s in ("train", "val", "test")},
                              "missing_images": missing_images, "missing_masks": missing_masks,
                              "dimension_or_decode_errors": dimensions_bad, "invalid_masks": invalid_masks,
                              "invalid_filename_labels": invalid_labels,
                              "mask_status_by_filename": {f"{s}/{n}/{'positive' if pos else 'empty'}": count for (s, n, pos), count in mask_labels.items()},
                              "label_mismatches": contradictions, "duplicate_groups": duplicate_groups,
                              "cross_split_duplicate_hashes": duplicate_leak}
    if missing_images or missing_masks or dimensions_bad or invalid_masks or invalid_labels or duplicate_groups or duplicate_leak:
        report["errors"].append("Segmentation pair, dimension, mask-value, or duplicate integrity failure")
    if contradictions:
        report["warnings"].append(f"{len(contradictions)} filename/mask contradictions; review required; loaders exclude unresolved records")
    return report
