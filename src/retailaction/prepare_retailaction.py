"""
Preprocess RetailAction (Standard AI) extracted clips into fast GPU-ready tensors + EDA figures.

Verified schema handling (from real metadata.json inspection):
- Top-level wrapper key: "content"
- Labels: content["labels"]["action"] -> list of {start, end, label, spatial: {action_cam: {rank0/rank1: {x, y}}}}
- Camera data: content["action_cam"][rank0|rank1] -> poses (variable up to 24 joints, [row, col] = [y, x]!)
- Axis alignment: spatial uses (x=col, y=row), pose uses [row, col] -> unified to (x, y) in [0, 1].
- Videos: 600x600, 6 FPS, H.264, 16-32 frames.
- Strict clip-disjoint stratified split (70% train / 15% val / 15% test) so rank0 and rank1
  of the same clip/shopper NEVER cross splits (zero data leakage).
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_DIR = PROJECT_ROOT / "data" / "retailaction" / "extracted"
PROCESSED_DIR = PROJECT_ROOT / "data" / "retailaction" / "processed"
OUTPUT_RA_DIR = PROJECT_ROOT / "outputs" / "retailaction"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

ACTION_CLASSES = ["take", "put", "touch"]
ACTION_TO_ID = {c: i for i, c in enumerate(ACTION_CLASSES)}

# Canonical 24 body joints verified in RetailAction metadata.json
POSE_JOINTS = [
    "top_of_head", "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hand", "right_hand", "middle_of_waist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle", "left_foot", "right_foot",
]
HAND_JOINTS = ["left_wrist", "right_wrist", "left_hand", "right_hand"]
SKELETON_EDGES = [
    ("top_of_head", "neck"), ("neck", "left_shoulder"), ("neck", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("left_wrist", "left_hand"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("right_wrist", "right_hand"),
    ("neck", "middle_of_waist"), ("middle_of_waist", "left_hip"), ("middle_of_waist", "right_hip"),
]


def discover_clip_dirs() -> list[tuple[str, Path]]:
    """Find all valid extracted clip directories containing metadata.json (ignoring macOS ._*)."""
    found: list[tuple[str, Path]] = []
    if not EXTRACTED_DIR.exists():
        return found
    for meta_path in sorted(EXTRACTED_DIR.rglob("metadata.json")):
        if meta_path.name.startswith("._") or any(p.startswith("._") for p in meta_path.parts):
            continue
        clip_dir = meta_path.parent
        if not (clip_dir / "rank0_video.mp4").exists():
            continue
        # Infer source split folder (validation / test / train)
        rel = clip_dir.relative_to(EXTRACTED_DIR)
        src_split = rel.parts[0] if rel.parts else "unknown"
        clip_uid = f"{src_split}_{clip_dir.name}"
        found.append((clip_uid, clip_dir))
    return found


def parse_pose_sequence(
    poses_list: list[Any],
    frame_indices: list[int],
    ix: float,
    iy: float,
) -> np.ndarray:
    """
    Build a (T, D) kinematic pose tensor aligned to sampled frame_indices.
    Per frame features (D = 24*3 + 4*4 = 88):
    - For each of 24 joints: (x_rel_to_interaction, y_rel_to_interaction, clipped_conf)
      converting RetailAction pose [row, col] -> (x=col, y=row)
    - For each of 4 hand/wrist joints: (vx, vy, dist_to_interaction, delta_dist)
    """
    t_len = len(frame_indices)
    n_joints = len(POSE_JOINTS)
    raw_xy = np.zeros((t_len, n_joints, 2), dtype=np.float32)
    raw_conf = np.zeros((t_len, n_joints), dtype=np.float32)

    for ti, fi in enumerate(frame_indices):
        if fi < 0 or fi >= len(poses_list):
            continue
        entry = poses_list[fi]
        if not isinstance(entry, dict):
            continue
        pose_dict = entry.get("pose") or {}
        score_dict = entry.get("joint_scores") or {}
        for ji, jname in enumerate(POSE_JOINTS):
            coords = pose_dict.get(jname)
            if isinstance(coords, (list, tuple)) and len(coords) == 2:
                # Verified convention: pose[joint] = [row, col] = [y, x]
                row, col = float(coords[0]), float(coords[1])
                raw_xy[ti, ji, 0] = col - ix
                raw_xy[ti, ji, 1] = row - iy
                raw_conf[ti, ji] = float(np.clip(score_dict.get(jname, 0.5), 0.0, 1.0))

    base_feats = np.concatenate([raw_xy.reshape(t_len, -1), raw_conf], axis=1)  # (T, 72)

    # Hand & wrist temporal velocity + radial distance to interaction point
    hand_feats = np.zeros((t_len, len(HAND_JOINTS) * 4), dtype=np.float32)
    for hi, jname in enumerate(HAND_JOINTS):
        ji = POSE_JOINTS.index(jname)
        xy = raw_xy[:, ji, :]  # relative to interaction point
        conf = raw_conf[:, ji]
        dist = np.linalg.norm(xy, axis=1) * (conf > 0.05).astype(np.float32)
        vel = np.zeros_like(xy)
        vel[1:] = xy[1:] - xy[:-1]
        ddist = np.zeros_like(dist)
        ddist[1:] = dist[1:] - dist[:-1]
        hand_feats[:, hi * 4 : (hi + 1) * 4] = np.stack([vel[:, 0], vel[:, 1], dist, ddist], axis=1)

    return np.concatenate([base_feats, hand_feats], axis=1).astype(np.float32)  # (T, 88)


def extract_roi_video_clip(
    video_path: Path,
    start_norm: float,
    end_norm: float,
    ix: float,
    iy: float,
    num_frames: int = 16,
    out_size: int = 112,
    crop_ratio: float = 0.55,
    margin_norm: float = 0.12,
) -> tuple[np.ndarray | None, list[int]]:
    """
    Decode frames around [start_norm - margin, end_norm + margin] and crop a square ROI
    centered at (ix, iy) covering `crop_ratio` of the 600x600 frame (330x330 -> resized to 112x112).
    Returns uint8 RGB array of shape (T, H, W, 3) and the sampled source frame indices.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, []
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    total_f = len(frames)
    if total_f < 4:
        return None, []

    s_norm = max(0.0, min(0.95, start_norm - margin_norm))
    e_norm = max(s_norm + 0.05, min(1.0, end_norm + margin_norm))
    s_idx = int(round(s_norm * (total_f - 1)))
    e_idx = int(round(e_norm * (total_f - 1)))
    if e_idx - s_idx < 3:
        center = (s_idx + e_idx) // 2
        s_idx = max(0, center - 4)
        e_idx = min(total_f - 1, center + 4)

    sampled_indices = [int(round(v)) for v in np.linspace(s_idx, e_idx, num_frames)]
    h, w = frames[0].shape[:2]
    half_box = int(round(min(h, w) * crop_ratio * 0.5))
    cx = int(round(np.clip(ix, 0.0, 1.0) * w))
    cy = int(round(np.clip(iy, 0.0, 1.0) * h))

    # Clamp crop window cleanly inside frame
    x1 = max(0, min(w - 2 * half_box, cx - half_box))
    y1 = max(0, min(h - 2 * half_box, cy - half_box))
    x2 = min(w, x1 + 2 * half_box)
    y2 = min(h, y1 + 2 * half_box)

    clip_rgb = np.empty((num_frames, out_size, out_size, 3), dtype=np.uint8)
    for ti, fi in enumerate(sampled_indices):
        crop = frames[fi][y1:y2, x1:x2]
        if crop.size == 0:
            crop = frames[fi]
        resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
        clip_rgb[ti] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return clip_rgb, sampled_indices


def render_sample_filmstrips(sample_records: dict[str, dict[str, Any]], out_png: Path) -> None:
    """Render a 3-row x 5-frame visual filmstrip of real Take, Put, and Touch sequences."""
    classes_present = [c for c in ACTION_CLASSES if c in sample_records]
    if not classes_present:
        return
    n_rows = len(classes_present)
    n_cols = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.2 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, cls_name in enumerate(classes_present):
        rec = sample_records[cls_name]
        vpath = Path(rec["rank0_video"])
        cap = cv2.VideoCapture(str(vpath))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if not frames:
            continue
        tot = len(frames)
        s_i = int(round(max(0.0, rec["start"] - 0.05) * (tot - 1)))
        e_i = int(round(min(1.0, rec["end"] + 0.05) * (tot - 1)))
        idxs = [int(round(v)) for v in np.linspace(s_i, max(s_i + 1, e_i), n_cols)]
        h, w = frames[0].shape[:2]
        ix_px = int(round(rec["ix"] * w))
        iy_px = int(round(rec["iy"] * h))
        poses = rec.get("poses") or []

        for c_i, fi in enumerate(idxs):
            ax = axes[r, c_i]
            vis = cv2.cvtColor(frames[min(fi, tot - 1)], cv2.COLOR_BGR2RGB).copy()
            # Draw skeleton if present
            if fi < len(poses) and isinstance(poses[fi], dict):
                pdict = poses[fi].get("pose") or {}
                for j1, j2 in SKELETON_EDGES:
                    if j1 in pdict and j2 in pdict:
                        pt1 = (int(pdict[j1][1] * w), int(pdict[j1][0] * h))
                        pt2 = (int(pdict[j2][1] * w), int(pdict[j2][0] * h))
                        cv2.line(vis, pt1, pt2, (34, 197, 94), 2, cv2.LINE_AA)
            # Draw interaction point & ROI box
            cv2.circle(vis, (ix_px, iy_px), 9, (239, 68, 68), -1)
            cv2.circle(vis, (ix_px, iy_px), 15, (255, 255, 255), 2)
            ax.imshow(vis)
            if c_i == 0:
                ax.set_ylabel(f"{cls_name.upper()}\n({rec['clip_uid']})", fontsize=10, fontweight="bold")
            ax.set_title(f"Frame {fi}/{tot-1}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Contoh Sekuens Multi-Frame Interaksi RetailAction (Take, Put, Touch) Beserta Pose & Titik Interaksi", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(eda: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    # Panel A: Real-world event imbalance (log scale + exact labels)
    raw_counts = eda["all_event_counts"]
    labels = ["Take", "Put", "Touch", "No-Action (clip)"]
    vals = [
        raw_counts.get("take", 0),
        raw_counts.get("put", 0),
        raw_counts.get("touch", 0),
        eda["no_action_clips"],
    ]
    colors = ["#2563EB", "#D97706", "#DC2626", "#6B7280"]
    bars = axes[0].bar(labels, vals, color=colors)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Jumlah Sampel (Skala Logaritmik)")
    axes[0].set_title("Distribusi Asli RetailAction (Extreme Class Imbalance)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: Processed Clip-Disjoint Split breakdown
    splits = ["train", "val", "test"]
    x = np.arange(len(ACTION_CLASSES))
    w = 0.25
    split_colors = {"train": "#2563EB", "val": "#10B981", "test": "#F59E0B"}
    for i, sp in enumerate(splits):
        sc = [eda["processed_split_event_counts"][sp].get(c, 0) for c in ACTION_CLASSES]
        bars2 = axes[1].bar(x + (i - 1) * w, sc, w, label=sp.capitalize(), color=split_colors[sp])
        for b, v in zip(bars2, sc):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 5, f"{v}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c.upper() for c in ACTION_CLASSES])
    axes[1].set_ylabel("Jumlah Event Interaksi (Tiap Event = 2 Kamera)")
    axes[1].set_title("Pembagian Dataset Clip-Disjoint (Train / Val / Test)", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def prepare_retailaction_dataset(
    max_take_train: int = 600,
    max_take_val: int = 150,
    max_take_test: int = 250,
    num_frames: int = 16,
    out_size: int = 112,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Build clean, clip-disjoint, dual-view pre-cropped ROI + pose dataset for RetailAction.
    - Retains 100% of ALL `put` and ALL `touch` events across all extracted splits!
    - Stratifies by clip (grouping clips by their rarest contained action so `touch` & `put`
      are distributed fairly across train 70% / val 15% / test 15% with ZERO clip/shopper leakage).
    - Keeps a clean representative sample of `take` events in each split (controlled size for
      rapid, thorough 100% RTX 3050 training & evaluation, while saving full real distribution stats).
    """
    random.seed(seed)
    np.random.seed(seed)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_RA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    clip_dirs = discover_clip_dirs()
    if not clip_dirs:
        raise FileNotFoundError(f"No extracted RetailAction clips found under {EXTRACTED_DIR}")
    print(f"[RetailAction] Discovered {len(clip_dirs)} extracted multi-view clips.")

    all_event_counts: Counter[str] = Counter()
    no_action_clips = 0
    clip_records: list[dict[str, Any]] = []
    sample_vis_candidates: dict[str, dict[str, Any]] = {}

    for clip_uid, cdir in tqdm(clip_dirs, desc="Scanning RetailAction metadata"):
        meta_path = cdir / "metadata.json"
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        content = raw.get("content") or {}
        actions = (content.get("labels") or {}).get("action") or []
        if not actions:
            no_action_clips += 1
            continue

        valid_events = []
        for idx, act in enumerate(actions):
            lbl = str(act.get("label", "")).strip().lower()
            if lbl not in ACTION_TO_ID:
                continue
            spatial_cam = (act.get("spatial") or {}).get("action_cam") or {}
            r0 = spatial_cam.get("rank0") or {}
            r1 = spatial_cam.get("rank1") or {}
            if "x" not in r0 or "y" not in r0:
                continue
            ev = {
                "event_uid": f"{clip_uid}_ev{idx}",
                "clip_uid": clip_uid,
                "clip_dir": str(cdir),
                "label": lbl,
                "label_id": ACTION_TO_ID[lbl],
                "start": float(act.get("start", 0.0)),
                "end": float(act.get("end", 1.0)),
                "rank0_xy": (float(r0["x"]), float(r0["y"])),
                "rank1_xy": (float(r1["x"]), float(r1["y"])) if ("x" in r1 and "y" in r1) else None,
            }
            valid_events.append(ev)
            all_event_counts[lbl] += 1

            if lbl not in sample_vis_candidates and (cdir / "rank0_video.mp4").exists():
                poses_r0 = ((content.get("action_cam") or {}).get("rank0") or {}).get("poses") or []
                sample_vis_candidates[lbl] = {
                    "clip_uid": clip_uid,
                    "rank0_video": str(cdir / "rank0_video.mp4"),
                    "start": ev["start"],
                    "end": ev["end"],
                    "ix": ev["rank0_xy"][0],
                    "iy": ev["rank0_xy"][1],
                    "poses": poses_r0,
                }

        if valid_events:
            # Bucket clip by its rarest contained class (touch > put > take) to guarantee balanced clip-disjoint split
            lbls = {e["label"] for e in valid_events}
            if "touch" in lbls:
                bucket = "touch"
            elif "put" in lbls:
                bucket = "put"
            else:
                bucket = "take"
            clip_records.append({"clip_uid": clip_uid, "bucket": bucket, "events": valid_events})

    print(f"[RetailAction] Total scanned events: {dict(all_event_counts)} | no_action clips: {no_action_clips}")

    # Clip-disjoint stratified 70 / 15 / 15 split
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clip_records:
        by_bucket[rec["bucket"]].append(rec)

    split_events: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for bucket, recs in by_bucket.items():
        rng = random.Random(seed + hash(bucket) % 1000)
        rng.shuffle(recs)
        n = len(recs)
        # Ensure at least 2 clips in val and test when n >= 6 (so ultra-rare touch has >=2 clips each)
        if n >= 6:
            n_val = max(2, int(round(n * 0.15)))
            n_test = max(2, int(round(n * 0.15)))
            n_train = n - n_val - n_test
        elif n >= 3:
            n_val = 1
            n_test = 1
            n_train = n - 2
        else:
            n_train, n_val, n_test = n, 0, 0
        for rec in recs[:n_train]:
            split_events["train"].extend(rec["events"])
        for rec in recs[n_train : n_train + n_val]:
            split_events["val"].extend(rec["events"])
        for rec in recs[n_train + n_val :]:
            split_events["test"].extend(rec["events"])

    # Keep 100% of ALL put & touch events in every split; cap redundant take events cleanly per split
    take_caps = {"train": max_take_train, "val": max_take_val, "test": max_take_test}
    selected_events: dict[str, list[dict[str, Any]]] = {}
    for sp in ("train", "val", "test"):
        rare = [e for e in split_events[sp] if e["label"] in ("put", "touch")]
        takes = [e for e in split_events[sp] if e["label"] == "take"]
        rng = random.Random(seed + len(sp) * 17)
        rng.shuffle(takes)
        kept_takes = takes[: take_caps[sp]]
        selected_events[sp] = rare + kept_takes
        rng.shuffle(selected_events[sp])

    # Extract & save compact .npz tensors per event (both rank0 and rank1 together!)
    manifest: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    proc_event_counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "val", "test")}

    for sp in ("train", "val", "test"):
        sp_dir = PROCESSED_DIR / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        for ev in tqdm(selected_events[sp], desc=f"Extracting RetailAction {sp} ROI+Pose"):
            cdir = Path(ev["clip_dir"])
            meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))["content"]
            action_cam = meta.get("action_cam") or {}

            # Rank 0 (always required)
            r0_vid_path = cdir / "rank0_video.mp4"
            ix0, iy0 = ev["rank0_xy"]
            rgb0, idxs0 = extract_roi_video_clip(
                r0_vid_path, ev["start"], ev["end"], ix0, iy0, num_frames=num_frames, out_size=out_size
            )
            if rgb0 is None:
                continue
            poses0 = (action_cam.get("rank0") or {}).get("poses") or []
            pose_feat0 = parse_pose_sequence(poses0, idxs0, ix0, iy0)

            # Rank 1 (optional dual-view; fallback to rank0 if missing)
            r1_vid_path = cdir / "rank1_video.mp4"
            rgb1 = None
            pose_feat1 = None
            if r1_vid_path.exists() and ev["rank1_xy"] is not None:
                ix1, iy1 = ev["rank1_xy"]
                rgb1, idxs1 = extract_roi_video_clip(
                    r1_vid_path, ev["start"], ev["end"], ix1, iy1, num_frames=num_frames, out_size=out_size
                )
                if rgb1 is not None:
                    poses1 = (action_cam.get("rank1") or {}).get("poses") or []
                    pose_feat1 = parse_pose_sequence(poses1, idxs1, ix1, iy1)

            has_rank1 = rgb1 is not None
            if not has_rank1:
                rgb1 = rgb0.copy()
                pose_feat1 = pose_feat0.copy()

            npz_path = sp_dir / f"{ev['event_uid']}.npz"
            np.savez(
                npz_path,
                rgb0=rgb0,           # (16, 112, 112, 3) uint8
                pose0=pose_feat0,    # (16, 88) float32
                rgb1=rgb1,           # (16, 112, 112, 3) uint8
                pose1=pose_feat1,    # (16, 88) float32
                label=np.int64(ev["label_id"]),
                has_rank1=np.bool_(has_rank1),
            )
            manifest[sp].append({
                "event_uid": ev["event_uid"],
                "clip_uid": ev["clip_uid"],
                "label": ev["label"],
                "label_id": ev["label_id"],
                "has_rank1": has_rank1,
                "npz_path": str(npz_path),
            })
            proc_event_counts[sp][ev["label"]] += 1

    # Save manifest & EDA summary
    (PROCESSED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    eda_summary = {
        "dataset": "RetailAction (Standard AI / Standard Cognition)",
        "license": "Standard.AI Dataset License Agreement (Copyright © Standard Corp.)",
        "total_scanned_clips": len(clip_dirs),
        "no_action_clips": no_action_clips,
        "all_event_counts": dict(all_event_counts),
        "all_event_percentages": {
            k: round(v / max(1, sum(all_event_counts.values())) * 100.0, 2)
            for k, v in all_event_counts.items()
        },
        "tensor_config": {
            "num_frames": num_frames,
            "roi_size": out_size,
            "pose_feature_dim": 88,
            "views_per_event": 2,
        },
        "processed_split_event_counts": {s: dict(proc_event_counts[s]) for s in ("train", "val", "test")},
        "processed_split_totals": {s: len(manifest[s]) for s in ("train", "val", "test")},
    }
    (OUTPUT_RA_DIR / "retailaction_eda_stats.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    plot_class_distribution(eda_summary, FIGURES_DIR / "retailaction_class_distribution.png")
    render_sample_filmstrips(sample_vis_candidates, FIGURES_DIR / "retailaction_sample_sequences.png")

    print("\n=== RETAILACTION PREPROCESSING SUMMARY ===")
    print(json.dumps(eda_summary, indent=2))
    return eda_summary


if __name__ == "__main__":
    prepare_retailaction_dataset()
