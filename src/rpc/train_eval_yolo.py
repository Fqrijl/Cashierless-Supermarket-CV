"""
Train & evaluate YOLO11s on RPC (17 meta-categories) with full RTX 3050 GPU utilization.

Optimizations for NVIDIA RTX 3050 Laptop GPU (4 GB VRAM):
- PyTorch CUDA FP16 Automatic Mixed Precision (amp=True)
- torch.backends.cudnn.benchmark = True
- Dedicated multi-worker DataLoader (workers=4) to avoid CPU bottleneck
- Optimal batch size tuned to fill ~85-95% GPU compute safely without OOM
- Evaluates strictly on unseen `test` split (zero data leakage)
- Exports metrics JSON, per-class AP table, training curve charts, and prediction visual grids
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = PROJECT_ROOT / "data" / "rpc" / "yolo_dataset" / "dataset.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_RPC_DIR = PROJECT_ROOT / "outputs" / "rpc"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def setup_gpu_environment() -> dict[str, Any]:
    os.environ["TORCH_HOME"] = str(PROJECT_ROOT / ".cache" / "torch")
    os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / ".cache" / "ultralytics")
    torch.backends.cudnn.benchmark = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available! Check PyTorch CUDA installation.")
    props = torch.cuda.get_device_properties(0)
    info = {
        "device_name": props.name,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }
    print(f"[GPU] Using {info['device_name']} ({info['total_vram_gb']} GB VRAM) | CUDA {info['cuda_version']}")
    return info


def plot_training_curves(results_csv: Path, out_png: Path) -> None:
    if not results_csv.exists():
        return
    rows = list(csv.DictReader(results_csv.open("r", encoding="utf-8")))
    if not rows:
        return

    def col(name: str) -> list[float]:
        for k in rows[0].keys():
            if k.strip() == name:
                return [float(r[k]) for r in rows]
        return []

    epochs = col("epoch")
    box_loss = col("train/box_loss")
    cls_loss = col("train/cls_loss")
    val_box = col("val/box_loss")
    val_cls = col("val/cls_loss")
    map50 = col("metrics/mAP50(B)")
    map5095 = col("metrics/mAP50-95(B)")
    prec = col("metrics/precision(B)")
    rec = col("metrics/recall(B)")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    axes[0].plot(epochs, box_loss, label="Train Box Loss", color="#2563EB", lw=2)
    axes[0].plot(epochs, val_box, label="Val Box Loss", color="#93C5FD", lw=2, ls="--")
    axes[0].plot(epochs, cls_loss, label="Train Cls Loss", color="#DC2626", lw=2)
    axes[0].plot(epochs, val_cls, label="Val Cls Loss", color="#FCA5A5", lw=2, ls="--")
    axes[0].set_title("Kurva Loss Training & Validasi", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.35)

    axes[1].plot(epochs, map50, label="mAP@0.5", color="#059669", lw=2.2)
    axes[1].plot(epochs, map5095, label="mAP@0.5:0.95", color="#0D9488", lw=2.2, ls="--")
    axes[1].set_title("Perkembangan mAP pada Validasi", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.35)

    axes[2].plot(epochs, prec, label="Precision", color="#7C3AED", lw=2)
    axes[2].plot(epochs, rec, label="Recall", color="#D97706", lw=2)
    f1 = [2 * p * r / (p + r + 1e-9) for p, r in zip(prec, rec)]
    axes[2].plot(epochs, f1, label="F1-Score", color="#111827", lw=2, ls=":")
    axes[2].set_title("Precision, Recall & F1-Score Validasi", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0, 1.02)
    axes[2].legend()
    axes[2].grid(alpha=0.35)

    fig.suptitle("Kurva Pelatihan YOLO11s pada Dataset RPC (17 Meta-Kategori)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_map(per_class: list[dict[str, Any]], out_png: Path) -> None:
    if not per_class:
        return
    ordered = sorted(per_class, key=lambda x: x["map50_95"], reverse=True)
    names = [r["class_name"] for r in ordered]
    ap50 = [r["map50"] for r in ordered]
    ap5095 = [r["map50_95"] for r in ordered]

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 7), dpi=150)
    h = 0.38
    ax.barh(y - h / 2, ap50, h, label="AP@0.5", color="#2563EB")
    ax.barh(y + h / 2, ap5095, h, label="AP@0.5:0.95", color="#10B981")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Average Precision (Test Set)")
    ax.set_title("Evaluasi Per-Kategori Produk YOLO11s pada Test Set RPC", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_test_predictions(model: YOLO, test_img_dir: Path, out_png: Path) -> None:
    imgs = sorted(test_img_dir.glob("*.jpg"))
    if not imgs:
        return
    step = max(1, len(imgs) // 6)
    chosen = imgs[::step][:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=150)
    for ax, img_path in zip(axes.flatten(), chosen):
        res = model.predict(str(img_path), imgsz=640, conf=0.35, device=0, verbose=False)[0]
        plotted = res.plot(line_width=2, font_size=0.55)
        plotted_rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
        ax.imshow(plotted_rgb)
        ax.set_title(f"{img_path.name} — {len(res.boxes)} deteksi", fontsize=10)
        ax.axis("off")
    fig.suptitle("Visualisasi Hasil Deteksi Produk YOLO11s pada Citra Test Set RPC", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def benchmark_fps(model: YOLO, test_img_dir: Path, n_frames: int = 100) -> dict[str, float]:
    imgs = sorted(test_img_dir.glob("*.jpg"))[:n_frames]
    if not imgs:
        return {}
    # Warmup
    for p in imgs[:5]:
        model.predict(str(p), imgsz=640, half=True, device=0, verbose=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in imgs:
        model.predict(str(p), imgsz=640, half=True, device=0, verbose=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {
        "benchmarked_images": len(imgs),
        "total_time_s": round(dt, 3),
        "avg_latency_ms": round((dt / len(imgs)) * 1000.0, 2),
        "throughput_fps": round(len(imgs) / dt, 2),
    }


def train_and_evaluate(
    model_name: str = "yolo11s.pt",
    epochs: int = 35,
    imgsz: int = 640,
    batch: int = 12,
    workers: int = 4,
    run_name: str = "rpc_yolo11s",
) -> dict[str, Any]:
    gpu_info = setup_gpu_environment()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_RPC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Missing {DATA_YAML}. Run prepare_rpc_yolo.py first.")

    model = YOLO(model_name)
    t_start = time.perf_counter()
    train_results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=workers,
        amp=True,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.01,
        cos_lr=True,
        patience=10,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        degrees=15.0,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        project=str(OUTPUT_RPC_DIR / "runs"),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        plots=True,
        verbose=True,
    )
    train_duration_min = round((time.perf_counter() - t_start) / 60.0, 2)

    run_dir = Path(train_results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"
    dest_pt = MODELS_DIR / "rpc_yolo_best.pt"
    shutil.copy2(best_pt, dest_pt)
    print(f"[RPC] Saved best YOLO weights to {dest_pt}")

    # Evaluate on strictly held-out TEST split
    best_model = YOLO(str(dest_pt))
    test_res = best_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=workers,
        half=True,
        project=str(OUTPUT_RPC_DIR / "runs"),
        name=f"{run_name}_test_eval",
        exist_ok=True,
        plots=True,
    )

    precision = float(test_res.box.mp)
    recall = float(test_res.box.mr)
    f1_score = float(2.0 * precision * recall / (precision + recall + 1e-9))
    map50 = float(test_res.box.map50)
    map50_95 = float(test_res.box.map)

    per_class = []
    names_map = best_model.names
    ap50_arr = test_res.box.ap50
    ap_arr = test_res.box.ap
    p_arr = test_res.box.p
    r_arr = test_res.box.r
    ap_cls_idx = test_res.box.ap_class_index
    for i, cls_idx in enumerate(ap_cls_idx):
        ci = int(cls_idx)
        pc = float(p_arr[i])
        rc = float(r_arr[i])
        per_class.append({
            "class_id": ci,
            "class_name": names_map[ci],
            "precision": round(pc, 4),
            "recall": round(rc, 4),
            "f1_score": round(2 * pc * rc / (pc + rc + 1e-9), 4),
            "map50": round(float(ap50_arr[i]), 4),
            "map50_95": round(float(ap_arr[i]), 4),
        })

    test_img_dir = DATA_YAML.parent / "images" / "test"
    speed_bench = benchmark_fps(best_model, test_img_dir, n_frames=100)

    metrics = {
        "model": model_name,
        "weights_path": str(dest_pt),
        "gpu": gpu_info,
        "training_config": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "amp_fp16": True,
            "optimizer": "AdamW",
            "cos_lr": True,
            "train_duration_minutes": train_duration_min,
        },
        "test_metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
        },
        "inference_speed_gpu": speed_bench,
        "per_class_test_metrics": per_class,
    }
    metrics_path = OUTPUT_RPC_DIR / "yolo_test_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save publication plots
    plot_training_curves(run_dir / "results.csv", FIGURES_DIR / "rpc_yolo_training_curves.png")
    plot_per_class_map(per_class, FIGURES_DIR / "rpc_yolo_per_class_map.png")
    plot_test_predictions(best_model, test_img_dir, FIGURES_DIR / "rpc_yolo_predictions.png")

    # Copy confusion matrix from test eval if generated
    cm_src = Path(test_res.save_dir) / "confusion_matrix_normalized.png"
    if cm_src.exists():
        shutil.copy2(cm_src, FIGURES_DIR / "rpc_yolo_confusion_matrix.png")

    print("\n=== RPC YOLO TEST METRICS ===")
    print(json.dumps(metrics["test_metrics"], indent=2))
    print(json.dumps(metrics["inference_speed_gpu"], indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="rpc_yolo11s")
    args = parser.parse_args()
    train_and_evaluate(
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        run_name=args.name,
    )
