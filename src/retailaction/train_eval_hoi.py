"""
Train & evaluate two Spatio-Temporal Deep Learning models on RetailAction (Take / Put / Touch)
using 100% NVIDIA RTX 3050 GPU (PyTorch CUDA FP16 AMP):

Model 1 (Baseline):
  - 3D-CNN R3D-18 (pretrained Kinetics-400) on single-view (rank0) ROI RGB clips (16x112x112)
  - Standard Cross-Entropy Loss (shows real impact of class imbalance)

Model 2 (Proposed Multi-Modal Dual-View Fusion):
  - Factorized Spatio-Temporal CNN R(2+1)D-18 (Tran et al., CVPR 2018; pretrained Kinetics-400)
    fused with a BiGRU Pose-Kinematics Encoder (88-dim hand/wrist velocity & 24-joint trajectory)
  - Trained across BOTH synchronized camera views (rank0 + rank1) with Class-Balanced Sampling
    + Focal Loss (Lin et al., ICCV 2017, gamma=2.0) to mitigate extreme imbalance (97% Take vs 2% Put vs <1% Touch)
  - Evaluated with Dual-View Late Fusion (averaging rank0 & rank1 probabilities) on strictly held-out test clips!

Saves best model checkpoint to models/retailaction_best.pt and full metrics + charts to outputs/.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models.video import (
    R2Plus1D_18_Weights,
    R3D_18_Weights,
    r2plus1d_18,
    r3d_18,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "retailaction" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_RA_DIR = PROJECT_ROOT / "outputs" / "retailaction"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

ACTION_CLASSES = ["take", "put", "touch"]
KINETICS_MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
KINETICS_STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (Lin et al., ICCV 2017) with optional class alpha weights."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0, label_smoothing: float = 0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            at = self.alpha.to(logits.device)[targets]
            focal = at * focal
        return focal.mean()


class RetailActionClipDataset(Dataset):
    """Loads pre-cropped .npz ROI RGB + Pose tensors cleanly into RAM/GPU with spatial-color augmentation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        use_both_views_as_samples: bool = False,
        augment: bool = False,
    ):
        self.augment = augment
        self.items: list[tuple[str, int, int]] = []  # (npz_path, view_idx, label_id)
        for r in records:
            self.items.append((r["npz_path"], 0, int(r["label_id"])))
            if use_both_views_as_samples and r.get("has_rank1", False):
                self.items.append((r["npz_path"], 1, int(r["label_id"])))

    def __len__(self) -> int:
        return len(self.items)

    def _augment_clip(self, rgb: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Horizontal flip (consistent across RGB and relative x-coordinates!)
        if random.random() < 0.5:
            rgb = rgb[:, :, ::-1, :].copy()
            pose = pose.copy()
            # Flip relative x in joints (cols 0,2,4..46) and hand vx (cols 72,76,80,84)
            pose[:, 0:48:2] *= -1.0
            pose[:, 72:88:4] *= -1.0
        # Slight brightness/contrast jitter
        if random.random() < 0.5:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12.0, 12.0)
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        # Random small spatial crop/shift (96..112 -> resize 112)
        if random.random() < 0.4:
            s = random.randint(96, 108)
            h, w = rgb.shape[1], rgb.shape[2]
            y0 = random.randint(0, h - s)
            x0 = random.randint(0, w - s)
            rgb = rgb[:, y0 : y0 + s, x0 : x0 + s, :]
            t_t = torch.from_numpy(rgb).permute(0, 3, 1, 2).float()
            t_t = F.interpolate(t_t, size=(112, 112), mode="bilinear", align_corners=False)
            rgb = t_t.permute(0, 2, 3, 1).byte().numpy()
        # Small Gaussian noise on pose coordinates for regularization
        if random.random() < 0.4:
            pose = pose + np.random.normal(0.0, 0.01, size=pose.shape).astype(np.float32)
        return rgb, pose

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        npz_path, view_idx, label_id = self.items[idx]
        arr = np.load(npz_path)
        rgb = arr["rgb0"] if view_idx == 0 else arr["rgb1"]
        pose = arr["pose0"] if view_idx == 0 else arr["pose1"]

        if self.augment:
            rgb, pose = self._augment_clip(rgb, pose)

        # (T, H, W, 3) -> (3, T, H, W) float32 normalized to Kinetics stats
        vid = torch.from_numpy(rgb).permute(3, 0, 1, 2).float() / 255.0
        vid = (vid - KINETICS_MEAN) / KINETICS_STD
        pose_t = torch.from_numpy(np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0)).float()
        return {
            "video": vid,
            "pose": pose_t,
            "label": torch.tensor(label_id, dtype=torch.long),
        }


class DualViewEvalDataset(Dataset):
    """Returns BOTH rank0 and rank1 tensors per event for true dual-view late-fusion inference."""

    def __init__(self, records: list[dict[str, Any]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def _to_tensor(self, rgb: np.ndarray, pose: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        vid = torch.from_numpy(rgb).permute(3, 0, 1, 2).float() / 255.0
        vid = (vid - KINETICS_MEAN) / KINETICS_STD
        pose_t = torch.from_numpy(np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0)).float()
        return vid, pose_t

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        arr = np.load(r["npz_path"])
        vid0, pose0 = self._to_tensor(arr["rgb0"], arr["pose0"])
        vid1, pose1 = self._to_tensor(arr["rgb1"], arr["pose1"])
        return {
            "event_uid": r["event_uid"],
            "video0": vid0,
            "pose0": pose0,
            "video1": vid1,
            "pose1": pose1,
            "has_rank1": torch.tensor(bool(arr["has_rank1"]), dtype=torch.bool),
            "label": torch.tensor(int(r["label_id"]), dtype=torch.long),
        }


class BaselineR3D18(nn.Module):
    """Baseline 3D-CNN (R3D-18 pretrained on Kinetics-400) for RGB-only action classification."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.35):
        super().__init__()
        self.backbone = r3d_18(weights=R3D_18_Weights.DEFAULT)
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_f, num_classes),
        )

    def forward(self, video: torch.Tensor, pose: torch.Tensor | None = None) -> torch.Tensor:
        return self.backbone(video)


class SpatioTemporalR2Plus1DPoseFusion(nn.Module):
    """
    Proposed Multi-Modal Architecture:
    - Visual Branch: R(2+1)D-18 (Tran et al., CVPR 2018; pretrained Kinetics-400) -> 512-dim
    - Pose-Kinematics Branch: Temporal 1D-Conv + BiGRU over 24-joint relative trajectory & hand velocity -> 128-dim
    - Gated Feature Fusion Head -> 3-class (Take / Put / Touch)
    """

    def __init__(self, pose_dim: int = 88, num_classes: int = 3, dropout: float = 0.4):
        super().__init__()
        self.visual = r2plus1d_18(weights=R2Plus1D_18_Weights.DEFAULT)
        vis_dim = self.visual.fc.in_features
        self.visual.fc = nn.Identity()

        self.pose_proj = nn.Sequential(
            nn.LayerNorm(pose_dim),
            nn.Linear(pose_dim, 96),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.pose_gru = nn.GRU(
            input_size=96,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        pose_out_dim = 128

        self.fusion = nn.Sequential(
            nn.LayerNorm(vis_dim + pose_out_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim + pose_out_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(192, num_classes),
        )

    def forward(self, video: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        v_feat = self.visual(video)  # (B, 512)
        p_in = self.pose_proj(pose)  # (B, T, 96)
        p_seq, _ = self.pose_gru(p_in)  # (B, T, 128)
        # Temporal mean + max pooling over pose sequence
        p_feat = 0.5 * (p_seq.mean(dim=1) + p_seq.max(dim=1).values)
        fused = torch.cat([v_feat, p_feat], dim=1)
        return self.fusion(fused)


def make_balanced_sampler(dataset: RetailActionClipDataset, power: float = 0.85) -> WeightedRandomSampler:
    labels = [item[2] for item in dataset.items]
    counts = np.bincount(labels, minlength=len(ACTION_CLASSES)).astype(np.float64)
    class_w = 1.0 / np.maximum(counts, 1.0) ** power
    sample_w = [float(class_w[y]) for y in labels]
    return WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    eval_loader: DataLoader,
    device: torch.device,
    dual_view_fusion: bool = False,
) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_probs: list[list[float]] = []

    t0 = time.perf_counter()
    for batch in eval_loader:
        v0 = batch["video0"].to(device, non_blocking=True)
        p0 = batch["pose0"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            probs = F.softmax(model(v0, p0), dim=1)
            if dual_view_fusion:
                v1 = batch["video1"].to(device, non_blocking=True)
                p1 = batch["pose1"].to(device, non_blocking=True)
                has1 = batch["has_rank1"].to(device, non_blocking=True).float().unsqueeze(1)
                probs1 = F.softmax(model(v1, p1), dim=1)
                probs = (probs + has1 * probs1) / (1.0 + has1)

        preds = probs.argmax(dim=1).cpu().numpy()
        y_true.extend(batch["label"].numpy().tolist())
        y_pred.extend(preds.tolist())
        y_probs.extend(probs.cpu().numpy().tolist())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": {
            ACTION_CLASSES[i]: {
                "precision": round(float(per_p[i]), 4),
                "recall": round(float(per_r[i]), 4),
                "f1_score": round(float(per_f1[i]), 4),
                "support": int(per_sup[i]),
            }
            for i in range(len(ACTION_CLASSES))
        },
        "confusion_matrix": cm,
        "inference_clips": len(y_true),
        "inference_clips_per_sec": round(len(y_true) / max(elapsed, 1e-6), 2),
        "avg_latency_ms": round(elapsed / max(1, len(y_true)) * 1000.0, 2),
        "classification_report_text": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=ACTION_CLASSES, zero_division=0, digits=4
        ),
    }


def train_one_experiment(
    name: str,
    model: nn.Module,
    train_ds: RetailActionClipDataset,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 10,
    lr: float = 2.5e-4,
    use_balanced_sampler: bool = True,
    use_focal_loss: bool = True,
    dual_view_eval: bool = False,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    print(f"\n================ TRAINING: {name} ================")
    model = model.to(device)

    if use_balanced_sampler:
        sampler = make_balanced_sampler(train_ds, power=0.80)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True, drop_last=True
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True
        )

    if use_focal_loss:
        # Moderate alpha boost on Put/Touch (paired with balanced sampler to prevent collapse)
        alpha = torch.tensor([0.75, 1.25, 1.60], dtype=torch.float32)
        criterion: nn.Module = FocalLoss(alpha=alpha, gamma=2.0, label_smoothing=0.05)
    else:
        criterion = nn.CrossEntropyLoss()

    # Differential learning rate: lower LR for Kinetics-pretrained 3D backbone, higher LR for head/pose
    head_params, backbone_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in pname for k in ("fc", "fusion", "pose_")):
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.35},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history: list[dict[str, float]] = []
    best_score = -1.0
    best_state = None
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            vid = batch["video"].to(device, non_blocking=True)
            pose = batch["pose"].to(device, non_blocking=True)
            lbl = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(vid, pose)
                loss = criterion(logits, lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_m = evaluate_model(model, val_loader, device, dual_view_fusion=dual_view_eval)
        avg_loss = running_loss / max(1, n_batches)

        # Selection criterion: prioritize Macro-F1 + Balanced Accuracy so rare classes aren't ignored!
        sel_score = 0.65 * val_m["macro_f1"] + 0.35 * val_m["balanced_accuracy"]
        history.append({
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "val_acc": val_m["accuracy"],
            "val_bal_acc": val_m["balanced_accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_weighted_f1": val_m["weighted_f1"],
        })
        print(
            f"[{name}] Ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_acc={val_m['accuracy']:.4f} | bal_acc={val_m['balanced_accuracy']:.4f} | "
            f"macro_f1={val_m['macro_f1']:.4f} | w_f1={val_m['weighted_f1']:.4f}"
        )
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_min = round((time.perf_counter() - t_start) / 60.0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)
        if save_ckpt_path is not None:
            save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": name,
                    "classes": ACTION_CLASSES,
                    "pose_dim": 88,
                    "state_dict": best_state,
                },
                save_ckpt_path,
            )

    val_best = evaluate_model(model, val_loader, device, dual_view_fusion=dual_view_eval)
    test_best = evaluate_model(model, test_loader, device, dual_view_fusion=dual_view_eval)
    print(f"\n--- {name} TEST REPORT ---")
    print(test_best["classification_report_text"])

    return {
        "name": name,
        "train_duration_minutes": train_min,
        "epochs": epochs,
        "batch_size": batch_size,
        "use_balanced_sampler": use_balanced_sampler,
        "use_focal_loss": use_focal_loss,
        "dual_view_eval": dual_view_eval,
        "history": history,
        "val_metrics": val_best,
        "test_metrics": test_best,
    }


def plot_all_hoi_figures(baseline_res: dict[str, Any], proposed_res: dict[str, Any]) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Training curves (Loss & Macro-F1 / Balanced Accuracy)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    b_ep = [h["epoch"] for h in baseline_res["history"]]
    p_ep = [h["epoch"] for h in proposed_res["history"]]

    axes[0].plot(b_ep, [h["train_loss"] for h in baseline_res["history"]], label="Baseline R3D-18 (CE)", color="#6B7280", lw=2, ls="--")
    axes[0].plot(p_ep, [h["train_loss"] for h in proposed_res["history"]], label="Proposed R(2+1)D+Pose (Focal)", color="#2563EB", lw=2.2)
    axes[0].set_title("Kurva Loss Training", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.35)

    axes[1].plot(b_ep, [h["val_macro_f1"] for h in baseline_res["history"]], label="Baseline R3D-18", color="#6B7280", lw=2, ls="--")
    axes[1].plot(p_ep, [h["val_macro_f1"] for h in proposed_res["history"]], label="Proposed R(2+1)D+Pose", color="#059669", lw=2.2)
    axes[1].set_title("Validation Macro-F1 (3 Kelas)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.35)

    axes[2].plot(b_ep, [h["val_bal_acc"] for h in baseline_res["history"]], label="Baseline R3D-18", color="#6B7280", lw=2, ls="--")
    axes[2].plot(p_ep, [h["val_bal_acc"] for h in proposed_res["history"]], label="Proposed R(2+1)D+Pose", color="#D97706", lw=2.2)
    axes[2].set_title("Validation Balanced Accuracy", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Balanced Accuracy")
    axes[2].set_ylim(0, 1.02)
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.35)

    fig.suptitle("Kurva Pelatihan Pengenalan Interaksi RetailAction (Take, Put, Touch)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "retailaction_training_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrix (Raw + Normalized) for Proposed Model on Test Set
    cm = np.array(proposed_res["test_metrics"]["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    lbls = [c.upper() for c in ACTION_CLASSES]

    sns.heatmap(cm.astype(int), annot=True, fmt="d", cmap="Blues", xticklabels=lbls, yticklabels=lbls, ax=axes[0], cbar=False)
    axes[0].set_title("Confusion Matrix (Jumlah Sampel Test)", fontweight="bold")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Aktual")

    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Greens", xticklabels=lbls, yticklabels=lbls, ax=axes[1], vmin=0, vmax=1, cbar=False)
    axes[1].set_title("Confusion Matrix (Ternormalisasi per Baris)", fontweight="bold")
    axes[1].set_xlabel("Prediksi")
    axes[1].set_ylabel("Aktual")

    fig.suptitle("Confusion Matrix Model R(2+1)D-18 + Pose Fusion (Dual-View) pada Test Set RetailAction", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "retailaction_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Model Comparison Bar Chart (Baseline vs Proposed on Test Set)
    metrics_keys = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    metrics_lbls = ["Accuracy", "Balanced Acc", "Macro Prec", "Macro Rec", "Macro F1", "Weighted F1"]
    b_vals = [baseline_res["test_metrics"][k] for k in metrics_keys]
    p_vals = [proposed_res["test_metrics"][k] for k in metrics_keys]

    x = np.arange(len(metrics_keys))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    bars1 = ax.bar(x - w / 2, b_vals, w, label="Baseline: R3D-18 (Single-View, CE)", color="#9CA3AF")
    bars2 = ax.bar(x + w / 2, p_vals, w, label="Proposed: R(2+1)D-18 + Pose (Dual-View, Focal + Balanced)", color="#2563EB")
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for b in bars2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_lbls)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Skor Evaluasi (Test Set)")
    ax.set_title("Perbandingan Performa Baseline R3D-18 vs Proposed R(2+1)D-18 + Pose Fusion (RetailAction)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "retailaction_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def run_all_hoi_experiments(epochs_baseline: int = 12, epochs_proposed: int = 18) -> dict[str, Any]:
    os.environ["TORCH_HOME"] = str(PROJECT_ROOT / ".cache" / "torch")
    seed_everything(42)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for RetailAction 3D-CNN training!")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "device_name": props.name,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "cuda_version": torch.version.cuda,
    }
    print(f"[GPU] RetailAction HOI training on {gpu_info['device_name']} ({gpu_info['total_vram_gb']} GB)")

    manifest_path = PROCESSED_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run prepare_retailaction.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    val_loader = DataLoader(DualViewEvalDataset(manifest["val"]), batch_size=12, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(DualViewEvalDataset(manifest["test"]), batch_size=12, shuffle=False, num_workers=2, pin_memory=True)

    # Experiment 1: Baseline R3D-18 (Single-View rank0, Standard Cross-Entropy)
    train_ds_base = RetailActionClipDataset(manifest["train"], use_both_views_as_samples=False, augment=True)
    base_model = BaselineR3D18(num_classes=3, dropout=0.35)
    baseline_res = train_one_experiment(
        name="Baseline_R3D18_SingleView_CE",
        model=base_model,
        train_ds=train_ds_base,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=epochs_baseline,
        batch_size=12,
        lr=2.5e-4,
        use_balanced_sampler=False,
        use_focal_loss=False,
        dual_view_eval=False,
        save_ckpt_path=MODELS_DIR / "retailaction_baseline_r3d18.pt",
    )
    del base_model
    torch.cuda.empty_cache()

    # Experiment 2: Proposed R(2+1)D-18 + Pose Kinematics BiGRU (Dual-View + Balanced Sampling + Focal Loss)
    train_ds_prop = RetailActionClipDataset(manifest["train"], use_both_views_as_samples=True, augment=True)
    prop_model = SpatioTemporalR2Plus1DPoseFusion(pose_dim=88, num_classes=3, dropout=0.40)
    proposed_res = train_one_experiment(
        name="Proposed_R2Plus1D18_PoseFusion_DualView_Focal",
        model=prop_model,
        train_ds=train_ds_prop,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=epochs_proposed,
        batch_size=10,
        lr=2.5e-4,
        use_balanced_sampler=True,
        use_focal_loss=True,
        dual_view_eval=True,
        save_ckpt_path=MODELS_DIR / "retailaction_best.pt",
    )

    OUTPUT_RA_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "RetailAction (Standard AI)",
        "classes": ACTION_CLASSES,
        "gpu": gpu_info,
        "split_sizes": {k: len(v) for k, v in manifest.items()},
        "baseline": baseline_res,
        "proposed": proposed_res,
        "selected_best_weights": str(MODELS_DIR / "retailaction_best.pt"),
    }
    (OUTPUT_RA_DIR / "hoi_test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_all_hoi_figures(baseline_res, proposed_res)
    print(f"\n[RetailAction] All experiments finished! Metrics saved to {OUTPUT_RA_DIR / 'hoi_test_metrics.json'}")
    return summary


def load_hoi_model(weights_path: str | Path, device: torch.device | str | None = None) -> dict[str, Any]:
    """Load trained R(2+1)D-18 + BiGRU Pose Fusion (or Baseline R3D-18) checkpoint for inference."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
    model_name = str(ckpt.get("model_name", "Proposed_R2Plus1D18_PoseFusion_DualView_Focal"))
    classes = list(ckpt.get("classes", ACTION_CLASSES))
    pose_dim = int(ckpt.get("pose_dim", 88))

    if "r3d18" in model_name.lower() and "pose" not in model_name.lower():
        model: nn.Module = BaselineR3D18(num_classes=len(classes))
        uses_pose = False
    else:
        model = SpatioTemporalR2Plus1DPoseFusion(pose_dim=pose_dim, num_classes=len(classes))
        uses_pose = True

    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    return {
        "model": model,
        "model_name": model_name,
        "classes": classes,
        "num_frames": 16,
        "img_size": 112,
        "pose_dim": pose_dim,
        "uses_pose": uses_pose,
        "input_layout": "BCTHW",
        "device": device,
        "source": "src.retailaction.train_eval_hoi.load_hoi_model",
    }


@torch.no_grad()
def predict_retailaction_clip(
    bundle: dict[str, Any],
    rank0_video_path: str | Path,
    metadata_path: str | Path | None = None,
    event_idx: int = 0,
) -> dict[str, Any]:
    """
    Run real GPU/CPU inference using the trained R(2+1)D-18 + BiGRU Pose Fusion model.
    If RetailAction `metadata.json` + `rank1_video.mp4` are present alongside `rank0_video.mp4`,
    performs full Dual-View ROI + 24-Joint Pose Kinematics fusion; otherwise runs RGB-only
    center-cropped inference cleanly on any uploaded video.
    """
    from src.retailaction.prepare_retailaction import (
        extract_roi_video_clip,
        parse_pose_sequence,
    )

    device = bundle["device"]
    model = bundle["model"]
    classes = list(bundle["classes"])
    num_frames = int(bundle.get("num_frames", 16))
    img_size = int(bundle.get("img_size", 112))
    pose_dim = int(bundle.get("pose_dim", 88))

    v0_path = Path(rank0_video_path)
    meta_p = Path(metadata_path) if metadata_path else v0_path.parent / "metadata.json"

    start_n, end_n = 0.0, 1.0
    ix0, iy0 = 0.5, 0.5
    ix1, iy1 = 0.5, 0.5
    gt_label = None
    poses0: list[Any] = []
    poses1: list[Any] = []
    has_meta = False

    if meta_p.exists():
        try:
            content = json.loads(meta_p.read_text(encoding="utf-8")).get("content", {})
            actions = (content.get("labels") or {}).get("action") or []
            action_cam = content.get("action_cam") or {}
            poses0 = (action_cam.get("rank0") or {}).get("poses") or []
            poses1 = (action_cam.get("rank1") or {}).get("poses") or []
            if actions:
                act = actions[min(event_idx, len(actions) - 1)]
                gt_label = str(act.get("label", "")).lower()
                start_n = float(act.get("start", 0.0))
                end_n = float(act.get("end", 1.0))
                sc = (act.get("spatial") or {}).get("action_cam") or {}
                r0 = sc.get("rank0") or {}
                r1 = sc.get("rank1") or {}
                if "x" in r0 and "y" in r0:
                    ix0, iy0 = float(r0["x"]), float(r0["y"])
                if "x" in r1 and "y" in r1:
                    ix1, iy1 = float(r1["x"]), float(r1["y"])
                has_meta = True
        except Exception:
            pass

    rgb0, idxs0 = extract_roi_video_clip(
        v0_path, start_n, end_n, ix0, iy0,
        num_frames=num_frames, out_size=img_size,
        crop_ratio=0.55 if has_meta else 0.85,
    )
    if rgb0 is None:
        raise ValueError(f"Gagal mengekstrak frame dari {v0_path}")

    pose0 = parse_pose_sequence(poses0, idxs0, ix0, iy0) if poses0 else np.zeros((num_frames, pose_dim), dtype=np.float32)

    def _prep(rgb_arr: np.ndarray, pose_arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        vid = torch.from_numpy(rgb_arr).permute(3, 0, 1, 2).float() / 255.0
        vid = ((vid - KINETICS_MEAN) / KINETICS_STD).unsqueeze(0).to(device)
        pt = torch.from_numpy(np.nan_to_num(pose_arr, nan=0.0, posinf=0.0, neginf=0.0)).float().unsqueeze(0).to(device)
        return vid, pt

    v0_t, p0_t = _prep(rgb0, pose0)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        probs = F.softmax(model(v0_t, p0_t), dim=1)

    used_dual_view = False
    v1_path = v0_path.parent / "rank1_video.mp4"
    if has_meta and v1_path.exists() and v0_path.name == "rank0_video.mp4":
        rgb1, idxs1 = extract_roi_video_clip(
            v1_path, start_n, end_n, ix1, iy1,
            num_frames=num_frames, out_size=img_size, crop_ratio=0.55,
        )
        if rgb1 is not None:
            pose1 = parse_pose_sequence(poses1, idxs1, ix1, iy1) if poses1 else np.zeros((num_frames, pose_dim), dtype=np.float32)
            v1_t, p1_t = _prep(rgb1, pose1)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                probs1 = F.softmax(model(v1_t, p1_t), dim=1)
            probs = 0.5 * (probs + probs1)
            used_dual_view = True

    probs_np = probs[0].float().cpu().numpy()
    prob_map = {cls_name: round(float(p), 4) for cls_name, p in zip(classes, probs_np)}
    pred_class = max(prob_map, key=lambda k: prob_map[k])
    return {
        "predicted_action": pred_class,
        "confidence": prob_map[pred_class],
        "probabilities": prob_map,
        "ground_truth": gt_label,
        "used_dual_view": used_dual_view,
        "used_pose": bool(poses0),
        "interaction_xy_rank0": (ix0, iy0) if has_meta else None,
        "temporal_window": (start_n, end_n) if has_meta else (0.0, 1.0),
    }


if __name__ == "__main__":
    run_all_hoi_experiments()
