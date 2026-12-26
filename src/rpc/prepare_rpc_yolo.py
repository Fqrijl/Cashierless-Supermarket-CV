"""
Prepare RPC (Retail Product Checkout) Parquet shards into Ultralytics YOLO format.

Features:
- Reads Hugging Face Parquet shards (benjamintli/retail-product-checkout) from D:
- Automatically detects & validates bounding box convention (COCO [x, y, w, h] vs XYXY)
- Maps 200 fine-grained SKUs to the 17 official RPC meta-categories
- Produces reproducible 80/20 train/val split from RPC multi-product `validation` (6,000 images)
  and strictly held-out `test` split from RPC `test-*.parquet` (zero data leakage)
- Runs EDA comparing single-product exemplar (`train-00000`) vs cluttered checkout scenes
- Saves EDA JSON stats and publication-ready visualization charts
"""

from __future__ import annotations

import io
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_RPC_DIR = PROJECT_ROOT / "data" / "rpc" / "raw" / "data"
YOLO_OUT_DIR = PROJECT_ROOT / "data" / "rpc" / "yolo_dataset"
OUTPUT_RPC_DIR = PROJECT_ROOT / "outputs" / "rpc"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

META_CATEGORIES = [
    "puffed_food",
    "dried_fruit",
    "dried_food",
    "instant_drink",
    "instant_noodles",
    "dessert",
    "drink",
    "alcohol",
    "milk",
    "canned_food",
    "chocolate",
    "gum",
    "candy",
    "seasoner",
    "personal_hygiene",
    "tissue",
    "stationery",
]
META_TO_ID = {name: idx for idx, name in enumerate(META_CATEGORIES)}


def extract_sku_names_from_parquet(parquet_path: Path) -> list[str]:
    """Extract HuggingFace ClassLabel names from Parquet schema metadata."""
    schema = pq.read_schema(parquet_path)
    hf_meta_raw = schema.metadata.get(b"huggingface") if schema.metadata else None
    if hf_meta_raw:
        hf_meta = json.loads(hf_meta_raw.decode("utf-8"))
        features = hf_meta.get("info", {}).get("features", {})
        objects_feat = features.get("objects", {})
        cat_feat = None
        if isinstance(objects_feat, dict):
            cat_feat = objects_feat.get("category")
            if isinstance(cat_feat, dict) and "feature" in cat_feat:
                cat_feat = cat_feat["feature"]
        if isinstance(cat_feat, dict) and "names" in cat_feat:
            return list(cat_feat["names"])
    # Fallback: parse README.md from raw RPC dir
    readme_path = RAW_RPC_DIR.parent / "README.md"
    if readme_path.exists():
        text = readme_path.read_text(encoding="utf-8", errors="ignore")
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 2:
                meta = yaml.safe_load(parts[1])
                feats = meta.get("dataset_info", {}).get("features", [])
                for f in feats:
                    if f.get("name") == "objects":
                        for sf in f.get("struct", []):
                            if sf.get("name") == "category":
                                names_dict = sf.get("list", {}).get("class_label", {}).get("names", {})
                                if isinstance(names_dict, dict):
                                    return [names_dict[str(i)] for i in range(len(names_dict))]
                                if isinstance(names_dict, list):
                                    return names_dict
    raise RuntimeError(f"Could not extract SKU class names from {parquet_path}")


def sku_name_to_meta(sku_name: str) -> str:
    """Convert SKU name like '42_instant_noodles' to meta-category 'instant_noodles'."""
    if "_" in sku_name:
        meta = sku_name.split("_", 1)[1].strip().lower()
    else:
        meta = sku_name.strip().lower()
    if meta not in META_TO_ID:
        raise ValueError(f"Unknown RPC meta-category '{meta}' parsed from SKU '{sku_name}'")
    return meta


def detect_bbox_format(sample_rows: list[tuple[int, int, list[list[float]]]]) -> str:
    """
    Detect whether bboxes are COCO [x, y, w, h] or XYXY [x1, y1, x2, y2].
    Heuristic:
    - In XYXY, x2 > x1 and y2 > y1 ALWAYS holds, whereas in COCO [x, y, w, h],
      w is often smaller than x (so b[2] < b[0] happens frequently) and x + w <= img_w.
    """
    b2_lt_b0 = 0
    b3_lt_b1 = 0
    sum_exceeds_w = 0
    total = 0
    for img_w, img_h, bboxes in sample_rows:
        for b in bboxes:
            if len(b) != 4:
                continue
            total += 1
            x, y, a, c = map(float, b)
            if a < x:
                b2_lt_b0 += 1
            if c < y:
                b3_lt_b1 += 1
            if x + a > img_w * 1.05 or y + c > img_h * 1.05:
                sum_exceeds_w += 1
    if total == 0:
        return "xywh"
    if (b2_lt_b0 / total > 0.15 or b3_lt_b1 / total > 0.15) and (sum_exceeds_w / total < 0.05):
        return "xywh"
    if sum_exceeds_w / total > 0.25 and b2_lt_b0 == 0 and b3_lt_b1 == 0:
        return "xyxy"
    return "xywh"


def convert_bbox_to_yolo(
    bbox: list[float], img_w: int, img_h: int, fmt: str
) -> tuple[float, float, float, float] | None:
    """Convert raw bbox to normalized YOLO [xc, yc, w, h] in (0, 1]."""
    if len(bbox) != 4:
        return None
    b0, b1, b2, b3 = map(float, bbox)
    if fmt == "xywh":
        x1, y1, w, h = b0, b1, b2, b3
        x2, y2 = x1 + w, y1 + h
    else:
        x1, y1, x2, y2 = b0, b1, b2, b3
    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 2.0 or bh < 2.0:
        return None
    xc = (x1 + bw / 2.0) / img_w
    yc = (y1 + bh / 2.0) / img_h
    wn = bw / img_w
    hn = bh / img_h
    return (
        max(0.0, min(1.0, xc)),
        max(0.0, min(1.0, yc)),
        max(0.0, min(1.0, wn)),
        max(0.0, min(1.0, hn)),
    )


def decode_pil_image(img_cell: Any) -> Image.Image:
    """Decode HF Parquet image struct {'bytes': ..., 'path': ...} into RGB PIL Image."""
    if isinstance(img_cell, dict) and img_cell.get("bytes") is not None:
        return Image.open(io.BytesIO(img_cell["bytes"])).convert("RGB")
    if isinstance(img_cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_cell)).convert("RGB")
    raise ValueError(f"Unsupported image cell type: {type(img_cell)}")


def inspect_exemplar_shard(exemplar_path: Path, sku_to_meta: dict[int, str]) -> dict[str, Any]:
    """Quick EDA on single-product exemplar shard to quantify domain gap vs checkout scenes."""
    if not exemplar_path.exists():
        return {}
    pf = pq.ParquetFile(exemplar_path)
    total_rows = pf.metadata.num_rows
    obj_counts = []
    img_sizes = []
    meta_counter = Counter()
    # Read first 500 rows for lightweight stats
    batch = next(pf.iter_batches(batch_size=500, columns=["image", "objects"]))
    data = batch.to_pydict()
    for img_cell, objs in zip(data["image"], data["objects"]):
        im = decode_pil_image(img_cell)
        img_sizes.append(im.size)
        cats = objs.get("category", []) if isinstance(objs, dict) else []
        obj_counts.append(len(cats))
        for c in cats:
            meta_counter[sku_to_meta[int(c)]] += 1
    return {
        "shard_file": exemplar_path.name,
        "shard_total_rows": total_rows,
        "sampled_rows": len(obj_counts),
        "avg_objects_per_image": float(np.mean(obj_counts)) if obj_counts else 0.0,
        "sample_image_resolution": list(img_sizes[0]) if img_sizes else [],
        "top_meta_categories_in_sample": meta_counter.most_common(5),
    }


def save_eda_visualizations(
    stats: dict[str, Any],
    sample_vis_items: list[tuple[Path, Path]],
) -> None:
    """Generate publication-quality EDA plots for RPC dataset."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution bar chart across train / val / test
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    cats = META_CATEGORIES
    x = np.arange(len(cats))
    width = 0.27
    train_c = [stats["splits"]["train"]["class_counts"].get(c, 0) for c in cats]
    val_c = [stats["splits"]["val"]["class_counts"].get(c, 0) for c in cats]
    test_c = [stats["splits"]["test"]["class_counts"].get(c, 0) for c in cats]

    ax.bar(x - width, train_c, width, label=f"Train ({stats['splits']['train']['images']} img)", color="#2563EB")
    ax.bar(x, val_c, width, label=f"Val ({stats['splits']['val']['images']} img)", color="#10B981")
    ax.bar(x + width, test_c, width, label=f"Test ({stats['splits']['test']['images']} img)", color="#F59E0B")
    ax.set_ylabel("Jumlah Instansi Bounding Box", fontsize=11)
    ax.set_title("Distribusi 17 Meta-Kategori Produk RPC pada Split Train, Val, dan Test", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=40, ha="right", fontsize=9)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "rpc_class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Sample annotated checkout images grid (2x3)
    if sample_vis_items:
        n_show = min(6, len(sample_vis_items))
        fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=150)
        axes_flat = axes.flatten()
        rng = np.random.default_rng(42)
        palette = rng.integers(40, 235, size=(len(META_CATEGORIES), 3), dtype=np.uint8)

        for idx in range(6):
            ax = axes_flat[idx]
            if idx >= n_show:
                ax.axis("off")
                continue
            img_path, lbl_path = sample_vis_items[idx]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            n_boxes = 0
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    x1 = int((xc - bw / 2) * w)
                    y1 = int((yc - bh / 2) * h)
                    x2 = int((xc + bw / 2) * w)
                    y2 = int((yc + bh / 2) * h)
                    color = tuple(int(v) for v in palette[cid])
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        img,
                        META_CATEGORIES[cid][:10],
                        (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                    n_boxes += 1
            ax.imshow(img)
            ax.set_title(f"{img_path.name} ({n_boxes} produk)", fontsize=10)
            ax.axis("off")
        fig.suptitle("Contoh Citra Checkout Multi-Produk RPC Beserta Anotasi Bounding Box", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "rpc_eda_samples.png", bbox_inches="tight")
        plt.close(fig)


def prepare_rpc_dataset(
    max_test_images: int = 2000,
    val_ratio: float = 0.2,
    resize_max_side: int = 960,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Export RPC parquet shards into YOLO dataset format on D:.
    Images are resized cleanly (preserving aspect ratio, max side <= 960px, JPEG quality 92)
    for fast RTX 3050 disk I/O while maintaining full detail for 640px YOLO training.
    """
    random.seed(seed)
    OUTPUT_RPC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    val_shards = sorted(RAW_RPC_DIR.glob("validation-*.parquet"))
    test_shards = sorted(RAW_RPC_DIR.glob("test-*.parquet"))
    train_shards = sorted(RAW_RPC_DIR.glob("train-*.parquet"))

    if not val_shards:
        raise FileNotFoundError(f"No validation-*.parquet found in {RAW_RPC_DIR}")
    if not test_shards:
        raise FileNotFoundError(f"No test-*.parquet found in {RAW_RPC_DIR}")

    sku_names = extract_sku_names_from_parquet(val_shards[0])
    sku_to_meta = {idx: sku_name_to_meta(name) for idx, name in enumerate(sku_names)}
    print(f"[RPC] Loaded {len(sku_names)} SKU names mapped to {len(META_CATEGORIES)} meta-categories.")

    # Auto-detect bbox format on first 50 rows of validation shard 0
    pf0 = pq.ParquetFile(val_shards[0])
    probe_batch = next(pf0.iter_batches(batch_size=50, columns=["image", "objects"])).to_pydict()
    probe_rows = []
    for img_cell, objs in zip(probe_batch["image"], probe_batch["objects"]):
        im = decode_pil_image(img_cell)
        bboxes = objs.get("bbox", []) if isinstance(objs, dict) else []
        probe_rows.append((im.width, im.height, bboxes))
    bbox_fmt = detect_bbox_format(probe_rows)
    print(f"[RPC] Auto-detected bbox format: {bbox_fmt}")

    # Prepare YOLO output directories
    for split in ("train", "val", "test"):
        (YOLO_OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_stats = {
        s: {"images": 0, "instances": 0, "objects_per_image": [], "class_counts": Counter()}
        for s in ("train", "val", "test")
    }
    sample_vis_items: list[tuple[Path, Path]] = []

    # 1. Process ALL validation-*.parquet (6,000 multi-product checkout images) -> 80% train / 20% val
    val_total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in val_shards)
    indices = list(range(val_total_rows))
    random.shuffle(indices)
    n_val_holdout = int(round(val_total_rows * val_ratio))
    val_idx_set = set(indices[:n_val_holdout])
    print(f"[RPC] Splitting {val_total_rows} checkout validation images -> {val_total_rows - n_val_holdout} train / {n_val_holdout} val")

    global_idx = 0
    pbar = tqdm(total=val_total_rows, desc="Exporting RPC train/val")
    for shard_path in val_shards:
        pf = pq.ParquetFile(shard_path)
        for batch in pf.iter_batches(batch_size=128, columns=["image", "objects"]):
            d = batch.to_pydict()
            for img_cell, objs in zip(d["image"], d["objects"]):
                split = "val" if global_idx in val_idx_set else "train"
                im = decode_pil_image(img_cell)
                orig_w, orig_h = im.size
                bboxes = objs.get("bbox", []) if isinstance(objs, dict) else []
                cats = objs.get("category", []) if isinstance(objs, dict) else []

                yolo_lines = []
                for b, c in zip(bboxes, cats):
                    converted = convert_bbox_to_yolo(b, orig_w, orig_h, bbox_fmt)
                    if converted is None:
                        continue
                    meta_name = sku_to_meta[int(c)]
                    cls_id = META_TO_ID[meta_name]
                    xc, yc, wn, hn = converted
                    yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                    split_stats[split]["class_counts"][meta_name] += 1

                if yolo_lines:
                    # Resize image cleanly (normalized YOLO coords stay identical!)
                    if max(orig_w, orig_h) > resize_max_side:
                        scale = resize_max_side / float(max(orig_w, orig_h))
                        im = im.resize((int(round(orig_w * scale)), int(round(orig_h * scale))), Image.BILINEAR)

                    stem = f"rpc_{split}_{global_idx:05d}"
                    img_out = YOLO_OUT_DIR / "images" / split / f"{stem}.jpg"
                    lbl_out = YOLO_OUT_DIR / "labels" / split / f"{stem}.txt"
                    im.save(img_out, format="JPEG", quality=92)
                    lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

                    split_stats[split]["images"] += 1
                    split_stats[split]["instances"] += len(yolo_lines)
                    split_stats[split]["objects_per_image"].append(len(yolo_lines))
                    if split == "train" and len(sample_vis_items) < 6 and len(yolo_lines) >= 6:
                        sample_vis_items.append((img_out, lbl_out))

                global_idx += 1
                pbar.update(1)
    pbar.close()

    # 2. Process strictly held-out test-*.parquet -> test split (up to max_test_images, evenly sampled across shards)
    test_total_available = sum(pq.ParquetFile(p).metadata.num_rows for p in test_shards)
    per_shard_quota = max(1, max_test_images // len(test_shards))
    print(f"[RPC] Exporting up to {max_test_images} strictly held-out test images from {len(test_shards)} shards ({test_total_available} available)")

    test_count = 0
    pbar_t = tqdm(total=min(max_test_images, test_total_available), desc="Exporting RPC test")
    for s_idx, shard_path in enumerate(test_shards):
        pf = pq.ParquetFile(shard_path)
        shard_rows = pf.metadata.num_rows
        quota = max_test_images - test_count if s_idx == len(test_shards) - 1 else min(per_shard_quota, max_test_images - test_count)
        if quota <= 0:
            break
        chosen = set(random.sample(range(shard_rows), min(quota, shard_rows)))
        row_i = 0
        for batch in pf.iter_batches(batch_size=128, columns=["image", "objects"]):
            d = batch.to_pydict()
            for img_cell, objs in zip(d["image"], d["objects"]):
                if row_i in chosen:
                    im = decode_pil_image(img_cell)
                    orig_w, orig_h = im.size
                    bboxes = objs.get("bbox", []) if isinstance(objs, dict) else []
                    cats = objs.get("category", []) if isinstance(objs, dict) else []
                    yolo_lines = []
                    for b, c in zip(bboxes, cats):
                        converted = convert_bbox_to_yolo(b, orig_w, orig_h, bbox_fmt)
                        if converted is None:
                            continue
                        meta_name = sku_to_meta[int(c)]
                        cls_id = META_TO_ID[meta_name]
                        xc, yc, wn, hn = converted
                        yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                        split_stats["test"]["class_counts"][meta_name] += 1
                    if yolo_lines:
                        if max(orig_w, orig_h) > resize_max_side:
                            scale = resize_max_side / float(max(orig_w, orig_h))
                            im = im.resize((int(round(orig_w * scale)), int(round(orig_h * scale))), Image.BILINEAR)
                        stem = f"rpc_test_{test_count:05d}"
                        img_out = YOLO_OUT_DIR / "images" / "test" / f"{stem}.jpg"
                        lbl_out = YOLO_OUT_DIR / "labels" / "test" / f"{stem}.txt"
                        im.save(img_out, format="JPEG", quality=92)
                        lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
                        split_stats["test"]["images"] += 1
                        split_stats["test"]["instances"] += len(yolo_lines)
                        split_stats["test"]["objects_per_image"].append(len(yolo_lines))
                        test_count += 1
                        pbar_t.update(1)
                row_i += 1
    pbar_t.close()

    # Write Ultralytics dataset.yaml
    dataset_yaml = {
        "path": str(YOLO_OUT_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(META_CATEGORIES),
        "names": {i: name for i, name in enumerate(META_CATEGORIES)},
    }
    yaml_path = YOLO_OUT_DIR / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    # Exemplar EDA (domain-gap documentation)
    exemplar_eda = inspect_exemplar_shard(train_shards[0], sku_to_meta) if train_shards else {}

    # Final stats summary
    summary = {
        "dataset": "RPC (Retail Product Checkout) - benjamintli/retail-product-checkout",
        "license": "CC BY-NC-SA 4.0",
        "bbox_format_detected": bbox_fmt,
        "num_original_skus": len(sku_names),
        "num_meta_categories": len(META_CATEGORIES),
        "meta_categories": META_CATEGORIES,
        "resize_max_side": resize_max_side,
        "seed": seed,
        "exemplar_domain_eda": exemplar_eda,
        "splits": {},
    }
    for s in ("train", "val", "test"):
        arr = split_stats[s]["objects_per_image"]
        summary["splits"][s] = {
            "images": split_stats[s]["images"],
            "instances": split_stats[s]["instances"],
            "avg_objects_per_image": round(float(np.mean(arr)), 2) if arr else 0.0,
            "min_objects_per_image": int(min(arr)) if arr else 0,
            "max_objects_per_image": int(max(arr)) if arr else 0,
            "class_counts": dict(split_stats[s]["class_counts"]),
        }

    (OUTPUT_RPC_DIR / "rpc_eda_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT_RPC_DIR / "sku_to_meta_mapping.json").write_text(
        json.dumps({sku_names[k]: v for k, v in sku_to_meta.items()}, indent=2),
        encoding="utf-8",
    )
    save_eda_visualizations(summary, sample_vis_items)
    print(f"[RPC] Done! dataset.yaml -> {yaml_path}")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "class_counts"} for k, v in summary["splits"].items()}, indent=2))
    return summary


if __name__ == "__main__":
    prepare_rpc_dataset()
