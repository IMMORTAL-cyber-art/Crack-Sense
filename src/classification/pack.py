"""Strict manifest-based access to the SDNET2018 1,000-image pack."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


PACK_SPLITS = {"train": "train", "val": "validation", "test": "test"}
PACK_LABELS = {"crack": 1, "non_crack": 0}
EXPECTED_COUNTS = {
    ("train", "crack"): 350,
    ("train", "non_crack"): 350,
    ("val", "crack"): 75,
    ("val", "non_crack"): 75,
    ("test", "crack"): 75,
    ("test", "non_crack"): 75,
}
SOURCE_CODES = {
    "CD": ("crack", "deck", "D"),
    "UD": ("non_crack", "deck", "D"),
    "CP": ("crack", "pavement", "P"),
    "UP": ("non_crack", "pavement", "P"),
    "CW": ("crack", "wall", "W"),
    "UW": ("non_crack", "wall", "W"),
}
MANIFEST_RELATIVE_PATH = Path("classification") / "sdnet2018_balanced_1000_manifest.csv"
IMAGE_ROOT_RELATIVE_PATH = Path("classification") / "sdnet2018_balanced_1000"


def resolve_pack_paths(pack_dir: str | Path) -> tuple[Path, Path, Path]:
    """Accept either the pack root or the classification image root."""
    root = Path(pack_dir).resolve()
    if root.name == "sdnet2018_balanced_1000" and root.parent.name == "classification":
        pack_root = root.parent.parent
    else:
        pack_root = root
    manifest = pack_root / MANIFEST_RELATIVE_PATH
    image_root = pack_root / IMAGE_ROOT_RELATIVE_PATH
    return pack_root, manifest, image_root


def audit_classification_pack(pack_dir: str | Path, *, decode_images: bool = True) -> dict[str, Any]:
    """Validate exact manifest membership, labels, images, groups and duplicate integrity."""
    pack_root, manifest, image_root = resolve_pack_paths(pack_dir)
    report: dict[str, Any] = {
        "pack_root": str(pack_root),
        "manifest": str(manifest),
        "image_root": str(image_root),
        "errors": [],
        "warnings": [],
        "records": [],
    }
    if not manifest.is_file():
        report["errors"].append(f"Classification manifest missing: {manifest}")
        return report

    required = {
        "split", "label", "surface_type", "source_category_code",
        "source_group_id", "source_filename", "pack_relative_path",
    }
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing_fields = sorted(required - set(reader.fieldnames or []))
        if missing_fields:
            report["errors"].append(f"Manifest columns missing: {missing_fields}")
            return report
        source_rows = list(reader)

    counts: Counter[tuple[str, str]] = Counter()
    surface_counts: Counter[tuple[str, str]] = Counter()
    group_splits: dict[str, set[str]] = defaultdict(set)
    hashes: dict[str, list[str]] = defaultdict(list)
    seen_paths: set[Path] = set()
    records: list[dict[str, Any]] = []
    missing_images: list[str] = []
    decode_errors: list[str] = []
    label_mismatches: list[str] = []
    invalid_rows: list[str] = []

    for line_num, row in enumerate(source_rows, start=2):
        raw_split = row["split"].strip().lower()
        label_name = row["label"].strip().lower()
        code = row["source_category_code"].strip().upper()
        expected_code = SOURCE_CODES.get(code)
        split_root = PACK_SPLITS.get(raw_split)
        if split_root is None or label_name not in PACK_LABELS or expected_code is None:
            invalid_rows.append(f"line {line_num}: split={raw_split!r}, label={label_name!r}, code={code!r}")
            continue

        expected_label, expected_surface, expected_folder = expected_code
        source_parts = Path(row["source_filename"].replace("\\", "/")).parts
        if (
            label_name != expected_label
            or row["surface_type"].strip().lower() != expected_surface
            or len(source_parts) < 3
            or source_parts[-3].upper() != expected_folder
            or source_parts[-2].upper() != code
        ):
            label_mismatches.append(f"line {line_num}: {row}")

        rel = Path(row["pack_relative_path"].replace("\\", "/"))
        path = (pack_root / rel).resolve()
        try:
            path.relative_to(pack_root.resolve())
        except ValueError:
            invalid_rows.append(f"line {line_num}: path escapes pack root: {rel}")
            continue

        expected_path = (
            image_root / raw_split / label_name / Path(row["source_filename"]).name
        ).resolve()
        if path != expected_path:
            invalid_rows.append(f"line {line_num}: manifest path does not match split/label/source filename")
        if not path.is_file():
            missing_images.append(str(rel))
            continue
        if path in seen_paths:
            invalid_rows.append(f"line {line_num}: duplicate manifest path {rel}")
        seen_paths.add(path)

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[digest].append(str(rel))
        group = row["source_group_id"].strip()
        if not group:
            invalid_rows.append(f"line {line_num}: empty source_group_id")
        group_splits[group].add(raw_split)
        counts[(raw_split, label_name)] += 1
        surface_counts[(raw_split, row["surface_type"].strip().lower())] += 1

        if decode_images:
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    if image.mode != "RGB":
                        decode_errors.append(f"Expected RGB image, got {image.mode}: {rel}")
            except Exception as exc:
                decode_errors.append(f"{rel}: {type(exc).__name__}: {exc}")

        records.append({
            "path": path,
            "label": PACK_LABELS[label_name],
            "label_name": label_name,
            "split": split_root,
            "manifest_split": raw_split,
            "surface_type": expected_surface,
            "source_category_code": code,
            "source_group_id": group,
            "source_filename": row["source_filename"],
            "pack_relative_path": row["pack_relative_path"],
            "sha256": digest,
        })

    expected = EXPECTED_COUNTS
    if counts != expected:
        report["errors"].append({"count_mismatch": {"expected": {f"{s}/{l}": n for (s, l), n in expected.items()}, "actual": {f"{s}/{l}": n for (s, l), n in counts.items()}}})
    group_leaks = sorted(group for group, splits in group_splits.items() if len(splits) > 1)
    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    if group_leaks:
        report["errors"].append(f"Source group leakage: {group_leaks[:10]}")
    if duplicate_groups:
        report["errors"].append(f"Exact duplicate image groups: {duplicate_groups[:10]}")
    if missing_images:
        report["errors"].append(f"Missing image paths ({len(missing_images)}): {missing_images[:10]}")
    if decode_errors:
        report["errors"].append(f"Image decode/channel failures ({len(decode_errors)}): {decode_errors[:10]}")
    if label_mismatches:
        report["errors"].append(f"Manifest label/source-code mismatches ({len(label_mismatches)}): {label_mismatches[:10]}")
    if invalid_rows:
        report["errors"].append(f"Invalid manifest rows ({len(invalid_rows)}): {invalid_rows[:10]}")

    expected_manifest_paths = {record["path"] for record in records}
    disk_paths = {
        path.resolve()
        for split in ("train", "val", "test")
        for label in ("crack", "non_crack")
        for path in (image_root / split / label).glob("*")
        if path.is_file()
    }
    unlisted = sorted(str(path.relative_to(pack_root.resolve())) for path in disk_paths - expected_manifest_paths)
    if unlisted:
        report["errors"].append(f"Image files not listed in manifest ({len(unlisted)}): {unlisted[:10]}")

    report.update({
        "status": "PASS" if not report["errors"] else "FAIL",
        "record_count": len(source_rows),
        "counts": {f"{split}/{label}": counts[(split, label)] for split, label in EXPECTED_COUNTS},
        "split_counts": {split: sum(n for (s, _), n in counts.items() if s == split) for split in PACK_SPLITS},
        "label_counts": {label: sum(n for (_, l), n in counts.items() if l == label) for label in PACK_LABELS},
        "surface_counts": {f"{split}/{surface}": count for (split, surface), count in sorted(surface_counts.items())},
        "source_group_count": len(group_splits),
        "source_group_leaks": group_leaks,
        "unique_sha256_count": len(hashes),
        "exact_duplicate_groups": duplicate_groups,
        "missing_images": missing_images,
        "decode_errors": decode_errors,
        "label_mismatches": label_mismatches,
        "invalid_rows": invalid_rows,
        "unlisted_images": unlisted,
        "records": records,
    })
    return report


def require_valid_classification_pack(pack_dir: str | Path, *, decode_images: bool = True) -> dict[str, Any]:
    report = audit_classification_pack(pack_dir, decode_images=decode_images)
    if report["status"] != "PASS":
        raise ValueError("Classification pack validation failed: " + "; ".join(map(str, report["errors"])))
    return report
