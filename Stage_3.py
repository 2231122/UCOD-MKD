"""Stage 3: quality-tier and filter the Stage 2 SAM masks."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity


project_root = Path(__file__).resolve().parent
CANDIDATE_PATTERN = re.compile(
    r"^(?P<image>.+)_box(?P<box>\d+)_candidate(?P<candidate>\d+)_iou(?P<score>[0-9.]+)\.png$"
)
QUALITY_ORDER = {"Low": 0, "Normal": 1, "High": 2}
REJECTION_CATEGORIES = ("ETC_only", "FGC_only", "ETC_and_FGC")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "SAM_Masks" / "multi_mask",
        help="Stage 2 multi-mask output directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "Quality_Masks",
        help="Directory for quality-tiered final masks and the manifest.",
    )
    parser.add_argument("--high-threshold", type=float, default=0.9)
    parser.add_argument("--low-threshold", type=float, default=0.6)
    parser.add_argument("--edge-margin", type=int, default=10)
    parser.add_argument("--edge-pixels", type=int, default=20)
    parser.add_argument("--max-edge-touch", type=int, default=1)
    parser.add_argument("--max-components", type=int, default=49)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_binary_mask(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read mask: {path}")
    return image >= 128


def mask_iou(mask_a, mask_b):
    union = np.logical_or(mask_a, mask_b).sum()
    return float(np.logical_and(mask_a, mask_b).sum() / union) if union else 0.0


def mask_ssim(mask_a, mask_b):
    minimum_size = min(mask_a.shape)
    if minimum_size < 7:
        return float(np.array_equal(mask_a, mask_b))
    window_size = min(7, minimum_size if minimum_size % 2 else minimum_size - 1)
    return float(structural_similarity(mask_a.astype(np.uint8), mask_b.astype(np.uint8), data_range=1, win_size=window_size))


def average_similarity(masks):
    pairs = ((0, 1), (0, 2), (1, 2))
    ious = [mask_iou(masks[first], masks[second]) for first, second in pairs]
    ssims = [mask_ssim(masks[first], masks[second]) for first, second in pairs]
    return float(np.mean(ious)), float(np.mean(ssims))


def edge_truncation_count(mask, margin, min_foreground_pixels):
    height, width = mask.shape
    margin = min(margin, max(0, height - 1), max(0, width - 1))
    rows = (mask[margin, :], mask[height - 1 - margin, :])
    columns = (mask[:, margin], mask[:, width - 1 - margin])
    return int(sum(strip.sum() > min_foreground_pixels for strip in (*rows, *columns)))


def fragmentation_count(mask):
    num_labels, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return int(num_labels - 1)  # Label 0 is the background.


def group_candidates(input_dir):
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted(input_dir.glob("*.png")):
        match = CANDIDATE_PATTERN.match(path.name)
        if not match:
            continue
        info = match.groupdict()
        groups[info["image"]][int(info["box"])].append(
            {"path": path, "candidate": int(info["candidate"]), "sam_iou": float(info["score"])}
        )
    return groups


def tier_box(candidates, args):
    candidates = sorted(candidates, key=lambda item: item["candidate"])
    if len(candidates) != 3 or [item["candidate"] for item in candidates] != [1, 2, 3]:
        raise ValueError("expected exactly candidates 1, 2, and 3")
    masks = [load_binary_mask(item["path"]) for item in candidates]
    if len({mask.shape for mask in masks}) != 1:
        raise ValueError("candidate mask sizes do not match")

    average_iou, average_ssim = average_similarity(masks)
    selected_index = max(range(3), key=lambda index: candidates[index]["sam_iou"])
    selected_mask = masks[selected_index]
    edge_count = edge_truncation_count(selected_mask, args.edge_margin, args.edge_pixels)
    component_count = fragmentation_count(selected_mask)

    if average_iou > args.high_threshold and average_ssim > args.high_threshold:
        tier = "High"
    elif average_iou < args.low_threshold or average_ssim < args.low_threshold:
        tier = "Low"
    else:
        if edge_count <= args.max_edge_touch and component_count <= args.max_components:
            tier = "Normal"
        else:
            tier = "Low"

    return selected_mask, {
        "tier": tier,
        "average_iou": average_iou,
        "average_ssim": average_ssim,
        "selected_candidate": candidates[selected_index]["candidate"],
        "selected_sam_iou": candidates[selected_index]["sam_iou"],
        "edge_truncation_count": edge_count,
        "fragmentation_count": component_count,
        "etc_passed": edge_count <= args.max_edge_touch,
        "fgc_passed": component_count <= args.max_components,
    }


def main():
    args = parse_args()
    cv2.setNumThreads(1)
    if (args.output_dir / "manifest.jsonl").exists() and not args.overwrite:
        raise FileExistsError("Output manifest already exists; use a new --output-dir or --overwrite")
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Stage 2 multi-mask directory does not exist: {args.input_dir}")

    for tier in QUALITY_ORDER:
        (args.output_dir / tier).mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    groups = group_candidates(args.input_dir)
    manifest, rejected = [], []

    for image_name, boxes in groups.items():
        output_paths = [args.output_dir / tier / f"{image_name}.png" for tier in QUALITY_ORDER]
        output_paths += [args.output_dir / "Rejected" / tier / category / f"{image_name}.png"
                         for tier in QUALITY_ORDER for category in REJECTION_CATEGORIES]
        if not args.overwrite and any(path.exists() for path in output_paths):
            raise FileExistsError(f"Output exists for {image_name}; use --overwrite or a new --output-dir")
        if args.overwrite:
            for path in output_paths:
                if path.exists():
                    path.unlink()

        selected_masks = []
        box_records = []
        for box_index, candidates in sorted(boxes.items()):
            try:
                selected_mask, record = tier_box(candidates, args)
            except ValueError as error:
                print(f"[skip] {image_name}: invalid box {box_index} ({error})")
                break
            record["box_index"] = box_index
            selected_masks.append(selected_mask)
            box_records.append(record)

        if not selected_masks or len(selected_masks) != len(boxes):
            continue
        if len({mask.shape for mask in selected_masks}) != 1:
            print(f"[skip] {image_name}: selected box mask sizes do not match")
            continue

        # A composite containing any Low box is Low; otherwise Normal takes precedence over High.
        image_tier = min((record["tier"] for record in box_records), key=QUALITY_ORDER.get)
        composite_mask = np.logical_or.reduce(selected_masks).astype(np.uint8) * 255
        etc_failed = any(not record["etc_passed"] for record in box_records)
        fgc_failed = any(not record["fgc_passed"] for record in box_records)
        category = ("ETC_and_FGC" if etc_failed and fgc_failed else
                    "ETC_only" if etc_failed else "FGC_only" if fgc_failed else "Pass")
        passed = category == "Pass"
        relative = (Path(image_tier) / f"{image_name}.png" if passed else
                    Path("Rejected") / image_tier / category / f"{image_name}.png")
        destination = args.output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), composite_mask):
            raise OSError(f"Could not write {destination}")
        record = {"image": image_name, "tier": image_tier, "boxes": box_records,
                  "original_tier": image_tier, "etc_fgc_passed": passed,
                  "crosscheck_category": category, "mask_path": str(relative)}
        (manifest if passed else rejected).append(record)
        print(f"[done] {image_name}: {image_tier}, {category} ({len(box_records)} box(es))")

    manifest_path.write_text("\n".join(json.dumps(record) for record in manifest) + ("\n" if manifest else ""), encoding="utf-8")
    (args.output_dir / "rejected_manifest.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in rejected), encoding="utf-8")
    summary = {"retained_images": len(manifest), "rejected_images": len(rejected),
               "retained_tier_counts": dict(Counter(record["tier"] for record in manifest)),
               "parameters": {name: getattr(args, name) for name in
                              ("high_threshold", "low_threshold", "edge_margin", "edge_pixels",
                               "max_edge_touch", "max_components")}}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
