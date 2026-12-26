"""Aplikasi Web Streamlit — Cashierless Supermarket Computer Vision (Konsep Amazon Go).

Menjalankan 6 tab interaktif:
0. Demo Full Workflow (QR -> Orang Berjalan -> YOLO+ByteTrack -> TAKE/TOUCH/PUT -> Checkout)
1. Check-In QR & Sesi Pelanggan
2. Deteksi Produk (YOLO + ByteTrack)
3. Pengenalan Interaksi (Take / Put / Touch)
4. Simulasi Keranjang Virtual & Automatic Checkout
5. Dashboard Hasil Evaluasi Eksperimen

Jalankan dari root proyek:
    streamlit run src/app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

# Pastikan root proyek berada di sys.path agar `streamlit run src/app/streamlit_app.py`
# dapat mengimpor paket `src.*` dari direktori kerja mana pun.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from src.simulation.cart_engine import (
    CustomerDetection,
    CustomerProductAssociator,
    EventConfirmationEngine,
    InteractionObservation,
    ProductDetection,
)
from src.simulation.database import StoreDatabase
from src.simulation.qr_session import QRSessionManager
from src.simulation.scenarios import (
    SCENARIO_CATALOG,
    SHELF_ROI,
    run_all_scenarios,
    run_scenario,
)
from src.utils.config import (
    DEFAULT_DB_PATH,
    FIGURES_OUTPUT_DIR,
    META_CATEGORY_DEFAULT_SKU,
    RETAILACTION_CLASSES_4,
    RETAILACTION_EXTRACTED_DIR,
    RETAILACTION_INTERACTION_CLASSES,
    RETAILACTION_OUTPUT_DIR,
    RETAILACTION_WEIGHTS,
    RPC_META_CATEGORIES,
    RPC_META_CATEGORY_LABELS_ID,
    RPC_OUTPUT_DIR,
    RPC_YOLO_DIR,
    RPC_YOLO_WEIGHTS,
    SIMULATION_CONFIG,
    SIMULATION_OUTPUT_DIR,
    configure_cache_env,
    ensure_directories,
    format_idr,
)

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore[assignment]
    patches = None  # type: ignore[assignment]


configure_cache_env(create_dirs=True)
ensure_directories()


# ---------------------------------------------------------------------------
# Cached Resources & Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def get_database() -> StoreDatabase:
    return StoreDatabase(DEFAULT_DB_PATH, auto_init=True, auto_seed=True)


@st.cache_resource
def get_qr_manager() -> QRSessionManager:
    return QRSessionManager(get_database())


@st.cache_resource
def load_yolo_model(weights_path_str: str) -> tuple[Any, Optional[str]]:
    path = Path(weights_path_str)
    if not path.exists():
        return None, f"File bobot YOLO tidak ditemukan di `{path}`."
    try:
        from ultralytics import YOLO

        model = YOLO(str(path))
        return model, None
    except Exception as exc:
        return None, f"Gagal memuat model YOLO: {exc}"


@st.cache_resource
def load_hoi_checkpoint(weights_path_str: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Load trained RetailAction HOI model flexibly without fabricating outputs."""
    path = Path(weights_path_str)
    if not path.exists():
        return None, f"File bobot HOI tidak ditemukan di `{path}`."

    try:
        import torch
    except ImportError:
        return None, "PyTorch (`torch`) belum terpasang pada lingkungan Python ini."

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Coba impor loader/model khusus dari modul `src.retailaction` jika tersedia
    for module_name in (
        "src.retailaction.inference",
        "src.retailaction.model",
        "src.retailaction.train_eval_hoi",
        "src.retailaction.train_eval",
    ):
        try:
            mod = __import__(module_name, fromlist=["*"])
            for loader_fn in ("load_hoi_model", "load_model", "load_trained_model"):
                if hasattr(mod, loader_fn):
                    loaded = getattr(mod, loader_fn)(str(path), device=device)
                    if isinstance(loaded, dict) and "model" in loaded:
                        loaded["device"] = device
                        return loaded, None
                    if hasattr(loaded, "eval"):
                        loaded.eval()
                        return {
                            "model": loaded,
                            "classes": RETAILACTION_INTERACTION_CLASSES,
                            "num_frames": 8,
                            "img_size": 224,
                            "input_layout": "BCTHW",
                            "device": device,
                            "source": f"{module_name}.{loader_fn}",
                        }, None
        except Exception:
            continue

    # 2) Coba muat TorchScript terlebih dahulu
    try:
        scripted = torch.jit.load(str(path), map_location=device)
        scripted.eval()
        return {
            "model": scripted,
            "classes": RETAILACTION_INTERACTION_CLASSES,
            "num_frames": 8,
            "img_size": 224,
            "input_layout": "BCTHW",
            "device": device,
            "source": "torchscript",
        }, None
    except Exception:
        pass

    # 3) Muat checkpoint PyTorch standar
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    except Exception as exc:
        return None, f"Gagal membaca checkpoint `{path.name}`: {exc}"

    if isinstance(ckpt, torch.nn.Module):
        ckpt.eval()
        return {
            "model": ckpt.to(device),
            "classes": RETAILACTION_INTERACTION_CLASSES,
            "num_frames": 8,
            "img_size": 224,
            "input_layout": "BCTHW",
            "device": device,
            "source": "nn.Module",
        }, None

    if not isinstance(ckpt, dict):
        return None, f"Format checkpoint tidak dikenali ({type(ckpt).__name__})."

    state_dict = (
        ckpt.get("model_state_dict")
        or ckpt.get("state_dict")
        or (ckpt if all(isinstance(v, torch.Tensor) for v in ckpt.values()) else None)
    )
    classes = (
        ckpt.get("classes")
        or ckpt.get("class_names")
        or ckpt.get("label_names")
        or (
            RETAILACTION_CLASSES_4
            if ckpt.get("num_classes") == 4
            else RETAILACTION_INTERACTION_CLASSES
        )
    )
    num_classes = len(classes)
    num_frames = int(ckpt.get("num_frames", ckpt.get("clip_len", 8)))
    img_size = int(ckpt.get("img_size", ckpt.get("frame_size", 224)))
    arch = str(ckpt.get("arch", ckpt.get("backbone", ckpt.get("model_name", "")))).lower()

    if state_dict is None:
        return None, (
            f"Checkpoint `{path.name}` tidak memiliki `model_state_dict`/`state_dict`. "
            f"Kunci tersedia: {list(ckpt.keys())}"
        )

    # Coba rekonstruksi arsitektur video/temporal umum (r3d_18, r2plus1d_18, mc3_18, resnet18 temporal)
    try:
        import torch.nn as nn
        import torchvision.models as tv_models

        candidates: list[tuple[str, nn.Module, str]] = []
        if hasattr(tv_models, "video"):
            for vname in ("r3d_18", "r2plus1d_18", "mc3_18"):
                if not arch or vname in arch:
                    try:
                        m = getattr(tv_models.video, vname)(weights=None)
                        m.fc = nn.Linear(m.fc.in_features, num_classes)
                        candidates.append((vname, m, "BCTHW"))
                    except Exception:
                        pass

        # Frame-level ResNet18 temporal mean-pooling classifier
        class _ResNet18Temporal(nn.Module):
            def __init__(self, n_cls: int) -> None:
                super().__init__()
                base = tv_models.resnet18(weights=None)
                in_f = base.fc.in_features
                base.fc = nn.Identity()
                self.backbone = base
                self.head = nn.Linear(in_f, n_cls)

            def forward(self, x: Any) -> Any:
                # x: (B, T, C, H, W)
                b, t, c, h, w = x.shape
                feat = self.backbone(x.reshape(b * t, c, h, w)).reshape(b, t, -1)
                return self.head(feat.mean(dim=1))

        candidates.append(("resnet18_temporal", _ResNet18Temporal(num_classes), "BTCHW"))

        for cname, model_inst, layout in candidates:
            try:
                model_inst.load_state_dict(state_dict, strict=True)
                model_inst.to(device).eval()
                return {
                    "model": model_inst,
                    "classes": list(classes),
                    "num_frames": num_frames,
                    "img_size": img_size,
                    "input_layout": layout,
                    "device": device,
                    "source": f"reconstructed:{cname}",
                    "metadata": {
                        k: v
                        for k, v in ckpt.items()
                        if k not in ("model_state_dict", "state_dict", "optimizer_state_dict")
                    },
                }, None
            except Exception:
                continue
    except Exception:
        pass

    return None, (
        f"Checkpoint `{path.name}` ditemukan, namun arsitektur custom belum cocok secara "
        f"otomatis (arch='{arch or 'unknown'}', num_classes={num_classes}). "
        "Pastikan modul `src/retailaction/` mengekspor fungsi `load_hoi_model(path, device)`."
    )


def _extract_clip_frames(
    video_path: Path,
    num_frames: int = 8,
) -> list[Any]:
    """Uniformly sample `num_frames` RGB frames from a video file."""
    if cv2 is None or np is None:
        return []
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[Any] = []
    if total > 0:
        indices = np.linspace(0, max(0, total - 1), num=num_frames, dtype=int).tolist()
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        all_f: list[Any] = []
        while len(all_f) < 240:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            all_f.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if all_f:
            indices = np.linspace(0, len(all_f) - 1, num=num_frames, dtype=int).tolist()
            frames = [all_f[i] for i in indices]
    cap.release()
    while frames and len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def _run_hoi_inference(
    bundle: dict[str, Any],
    frames_rgb: list[Any],
) -> dict[str, Any]:
    """Run real forward pass on sampled RGB frames and return class probabilities."""
    import torch

    if np is None or cv2 is None:
        raise RuntimeError("numpy & opencv-python diperlukan untuk pra-pemrosesan frame.")
    if not frames_rgb:
        raise ValueError("Tidak ada frame yang dapat diekstrak dari klip.")

    img_size = int(bundle.get("img_size", 224))
    num_frames = int(bundle.get("num_frames", 8))
    layout = str(bundle.get("input_layout", "BCTHW")).upper()
    device = bundle["device"]
    classes: list[str] = list(bundle["classes"])

    # Uniformly resample to expected `num_frames`
    idxs = np.linspace(0, len(frames_rgb) - 1, num=num_frames, dtype=int)
    sampled = [cv2.resize(frames_rgb[int(i)], (img_size, img_size)) for i in idxs]
    arr = np.stack(sampled, axis=0).astype(np.float32) / 255.0  # (T, H, W, C)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (0, 3, 1, 2))  # (T, C, H, W)

    tensor = torch.from_numpy(arr).unsqueeze(0).to(device)  # (1, T, C, H, W)
    if layout == "BCTHW":
        tensor = tensor.permute(0, 2, 1, 3, 4).contiguous()  # (1, C, T, H, W)

    model = bundle["model"]
    with torch.no_grad():
        try:
            logits = model(tensor)
        except Exception:
            # Fallback transpose between BCTHW and BTCHW
            alt = tensor.permute(0, 2, 1, 3, 4).contiguous()
            logits = model(alt)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits.squeeze(0), dim=-1).detach().cpu().numpy().tolist()

    # Align probabilities with class names
    if len(probs) != len(classes):
        if len(probs) == 4:
            classes = list(RETAILACTION_CLASSES_4)
        elif len(probs) == 3:
            classes = list(RETAILACTION_INTERACTION_CLASSES)
        else:
            classes = [f"class_{i}" for i in range(len(probs))]

    prob_map = {cls_name: round(float(p), 4) for cls_name, p in zip(classes, probs)}
    pred_class = max(prob_map, key=lambda k: prob_map[k])
    return {
        "predicted_action": pred_class,
        "confidence": prob_map[pred_class],
        "probabilities": prob_map,
    }


def _render_receipt_html(receipt: dict[str, Any]) -> str:
    """Render an authentic monospace digital checkout receipt card."""
    rows_html = ""
    if receipt["items"]:
        for item in receipt["items"]:
            rows_html += (
                f"<tr>"
                f"<td>{item['name']}<br><span style='color:#64748b;font-size:11px;'>"
                f"{item['sku_id']} • {item['meta_category']}</span></td>"
                f"<td style='text-align:center;'>{item['quantity']}x</td>"
                f"<td style='text-align:right;'>{item['unit_price_formatted']}</td>"
                f"<td style='text-align:right;font-weight:600;'>{item['subtotal_formatted']}</td>"
                f"</tr>"
            )
    else:
        rows_html = (
            "<tr><td colspan='4' style='text-align:center;color:#64748b;padding:12px;'>"
            "Tidak ada produk dibeli (Keranjang Kosong — Rp 0)</td></tr>"
        )

    return f"""
    <div style="
        background:#ffffff;
        border:1px solid #cbd5e1;
        border-top:4px solid #0f766e;
        border-radius:10px;
        padding:18px 20px;
        font-family:'Segoe UI', system-ui, sans-serif;
        color:#0f172a;
        box-shadow:0 2px 10px rgba(15,23,42,0.06);
        margin-bottom:14px;
    ">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;border-bottom:1px dashed #cbd5e1;padding-bottom:10px;margin-bottom:10px;">
            <div>
                <div style="font-weight:700;font-size:16px;color:#0f766e;">STRUK DIGITAL — AUTOMATIC CHECKOUT</div>
                <div style="font-size:12px;color:#475569;">{receipt['store_name']}</div>
            </div>
            <div style="text-align:right;font-size:12px;color:#334155;">
                <div><strong>{receipt['receipt_id']}</strong></div>
                <div>Sesi: {receipt['session_id']}</div>
            </div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:10px;">
            <div><strong>Pelanggan:</strong> {receipt['customer_name']} ({receipt['customer_id']})</div>
            <div><strong>Metode:</strong> {receipt['payment_method']}</div>
        </div>
        <table style="width:100%;border-collapse:collapse;font-size:13px;margin-bottom:12px;">
            <thead>
                <tr style="border-bottom:1px solid #e2e8f0;color:#475569;">
                    <th style="text-align:left;padding:6px 0;">Produk</th>
                    <th style="text-align:center;padding:6px 0;">Qty</th>
                    <th style="text-align:right;padding:6px 0;">Harga</th>
                    <th style="text-align:right;padding:6px 0;">Subtotal</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        <div style="border-top:1px dashed #cbd5e1;padding-top:10px;display:flex;justify-content:space-between;align-items:center;">
            <div style="font-size:12px;color:#475569;">
                Total Item: <strong>{receipt['total_items']}</strong> unit ({receipt['total_unique_skus']} SKU) •
                Selesai: {receipt['ended_at']}
            </div>
            <div style="font-size:18px;font-weight:800;color:#0f766e;">
                TOTAL: {receipt['total_amount_formatted']}
            </div>
        </div>
    </div>
    """


def _render_scenario_frame_plot(
    frame_data: dict[str, Any],
    decision: dict[str, Any],
    shelf_roi: tuple[float, float, float, float] = SHELF_ROI,
) -> Any:
    """Create a real 2D top-down shelf & aisle visualization for a scenario frame."""
    if plt is None or patches is None:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120)
    ax.set_xlim(0, 640)
    ax.set_ylim(420, 0)  # Image coordinates (y downward)
    ax.set_facecolor("#f8fafc")

    # Shelf ROI
    sx1, sy1, sx2, sy2 = shelf_roi
    shelf_rect = patches.Rectangle(
        (sx1, sy1),
        sx2 - sx1,
        sy2 - sy1,
        linewidth=2,
        edgecolor="#0284c7",
        facecolor="#e0f2fe",
        alpha=0.55,
    )
    ax.add_patch(shelf_rect)
    ax.text(sx1 + 8, sy1 + 18, "ZONA RAK PRODUK (Shelf ROI)", fontsize=9, fontweight="bold", color="#0369a1")

    # Products
    for prod in frame_data.get("products", []):
        x1, y1, x2, y2 = prod["bbox"]
        color = "#059669" if not prod["in_shelf_zone"] else "#d97706"
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor=color, facecolor=color, alpha=0.25
        )
        ax.add_patch(rect)
        ax.text(
            (x1 + x2) / 2,
            y1 - 6,
            f"{prod['sku_id']}\n({prod['meta_category']})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#1e293b",
        )

    # Customers & Hand keypoints
    cust_colors = ["#7c3aed", "#db2777", "#2563eb", "#0f766e"]
    for idx, cust in enumerate(frame_data.get("customers", [])):
        col = cust_colors[idx % len(cust_colors)]
        x1, y1, x2, y2 = cust["bbox"]
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor=col, facecolor=col, alpha=0.14
        )
        ax.add_patch(rect)
        ax.text(
            (x1 + x2) / 2,
            y2 + 14,
            f"{cust['customer_id']} (Trk #{cust['track_id']})",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color=col,
        )
        hp = cust.get("hand_point")
        if hp:
            ax.scatter([hp[0]], [hp[1]], color=col, s=70, zorder=5, edgecolors="white", linewidths=1.5)
            ax.plot([(x1 + x2) / 2, hp[0]], [y1 + 20, hp[1]], linestyle="--", color=col, alpha=0.7)

    conf_act = decision.get("confirmed_action", "-")
    badge_color = (
        "#059669"
        if conf_act in ("confirmed_take", "confirmed_put")
        else ("#b45309" if conf_act in ("ignored_touch", "pending_temporal") else "#dc2626")
    )
    ax.set_title(
        f"Frame #{frame_data['frame_idx']} | Raw: {frame_data['raw_action'].upper()} "
        f"({frame_data['confidence']:.2f}) -> {conf_act}",
        fontsize=10,
        fontweight="bold",
        color=badge_color,
    )
    ax.set_xlabel("Koordinat X Kamera (px)")
    ax.set_ylabel("Koordinat Y Kamera (px)")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    return fig


def _read_json_safe(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _encode_frames_to_webm_bytes(frames_bgr: list[Any], fps: float = 12.0) -> Optional[bytes]:
    """Encode a list of BGR OpenCV frames into browser-playable WebM (VP80) bytes for st.video."""
    if cv2 is None or not frames_bgr:
        return None
    h, w = frames_bgr[0].shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"VP80"),
            max(1.0, float(fps)),
            (w, h),
        )
        if not writer.isOpened():
            return None
        for fr in frames_bgr:
            if fr.shape[0] != h or fr.shape[1] != w:
                fr = cv2.resize(fr, (w, h))
            writer.write(fr)
        writer.release()
        data = out_path.read_bytes()
        return data if len(data) > 256 else None
    finally:
        out_path.unlink(missing_ok=True)


@st.cache_data(show_spinner=False)
def _transcode_video_to_webm_cached(video_path_str: str, max_frames: int = 180) -> Optional[bytes]:
    """Cached helper converting local video (e.g., mp4v) into browser-playable WebM (VP80) bytes."""
    video_path = Path(video_path_str)
    if cv2 is None or not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frames: list[Any] = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    return _encode_frames_to_webm_bytes(frames, fps=fps)


def _transcode_video_to_webm(video_path: Path, max_frames: int = 180) -> Optional[bytes]:
    """Convert any local OpenCV-readable video (e.g., mp4v) into browser-playable WebM (VP80) bytes."""
    return _transcode_video_to_webm_cached(str(video_path), max_frames=max_frames)


@st.cache_data(show_spinner=False)
def _render_retailaction_annotated_webm_cached(rank0_video_path_str: str) -> Optional[bytes]:
    """Cached helper rendering an annotated WebM overlay with 24-joint Pose Skeleton & Red Interaction Dot."""
    rank0_video_path = Path(rank0_video_path_str)
    if cv2 is None or not rank0_video_path.exists():
        return None
    meta_path = rank0_video_path.parent / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        from src.retailaction.prepare_retailaction import SKELETON_EDGES

        content = json.loads(meta_path.read_text(encoding="utf-8")).get("content", {})
        actions = (content.get("labels") or {}).get("action") or []
        poses = ((content.get("action_cam") or {}).get("rank0") or {}).get("poses") or []
    except Exception:
        return None

    cap = cv2.VideoCapture(str(rank0_video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 6.0
    frames: list[Any] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        return None

    tot = len(frames)
    h, w = frames[0].shape[:2]
    annotated: list[Any] = []
    for fi, frame in enumerate(frames):
        vis = frame.copy()
        # Draw 24-joint green skeleton
        if fi < len(poses) and isinstance(poses[fi], dict):
            pdict = poses[fi].get("pose") or {}
            for j1, j2 in SKELETON_EDGES:
                if j1 in pdict and j2 in pdict:
                    pt1 = (int(pdict[j1][1] * w), int(pdict[j1][0] * h))
                    pt2 = (int(pdict[j2][1] * w), int(pdict[j2][0] * h))
                    cv2.line(vis, pt1, pt2, (34, 197, 94), 2, cv2.LINE_AA)
            for coords in pdict.values():
                if isinstance(coords, (list, tuple)) and len(coords) == 2:
                    cv2.circle(vis, (int(coords[1] * w), int(coords[0] * h)), 3, (16, 185, 129), -1)

        # Draw active interaction target dot & label banner
        t_norm = fi / max(1, tot - 1)
        for act in actions:
            s_n = float(act.get("start", 0.0))
            e_n = float(act.get("end", 1.0))
            lbl = str(act.get("label", "")).upper()
            r0 = ((act.get("spatial") or {}).get("action_cam") or {}).get("rank0") or {}
            if "x" in r0 and "y" in r0:
                ix, iy = int(float(r0["x"]) * w), int(float(r0["y"]) * h)
                active_now = (s_n - 0.05) <= t_norm <= (e_n + 0.05)
                rad = 14 if active_now else 8
                col = (0, 0, 255) if active_now else (0, 165, 255)
                cv2.circle(vis, (ix, iy), rad, col, -1)
                cv2.circle(vis, (ix, iy), rad + 4, (255, 255, 255), 2)
                if active_now:
                    cv2.rectangle(vis, (12, 12), (260, 50), (42, 23, 15), -1)
                    cv2.putText(
                        vis,
                        f"AKSI: {lbl} (f={fi}/{tot-1})",
                        (22, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
        annotated.append(vis)

    return _encode_frames_to_webm_bytes(annotated, fps=fps)


def _render_retailaction_annotated_webm(rank0_video_path: Path) -> Optional[bytes]:
    """Render an annotated WebM overlay with 24-joint Pose Skeleton & Red Interaction Dot."""
    return _render_retailaction_annotated_webm_cached(str(rank0_video_path))


@st.cache_data(show_spinner=False)
def _discover_retailaction_clips_indexed(limit_per_class: int = 25) -> list[dict[str, Any]]:
    """Discover local RetailAction clips grouped cleanly with real Ground-Truth action labels."""
    # Fast path: read pre-built index JSON (<2ms vs walking 3,778 dirs on NTFS)
    idx_file = RETAILACTION_OUTPUT_DIR / "sample_clips_index.json"
    if idx_file.exists():
        try:
            items = json.loads(idx_file.read_text(encoding="utf-8"))
            if isinstance(items, list) and items:
                resolved: list[dict[str, Any]] = []
                for it in items:
                    r0_raw = it.get("rank0")
                    if not r0_raw:
                        continue
                    r0_p = Path(r0_raw) if Path(r0_raw).is_absolute() else (_PROJECT_ROOT / r0_raw.replace("\\", "/"))
                    if not r0_p.exists():
                        continue
                    r1_raw = it.get("rank1")
                    r1_p = (
                        (Path(r1_raw) if Path(r1_raw).is_absolute() else (_PROJECT_ROOT / r1_raw.replace("\\", "/")))
                        if r1_raw
                        else None
                    )
                    meta_raw = it.get("metadata")
                    meta_p = (
                        (Path(meta_raw) if Path(meta_raw).is_absolute() else (_PROJECT_ROOT / meta_raw.replace("\\", "/")))
                        if meta_raw
                        else None
                    )
                    resolved.append({
                        **it,
                        "rank0": str(r0_p),
                        "rank1": str(r1_p) if (r1_p and r1_p.exists()) else None,
                        "metadata": str(meta_p) if (meta_p and meta_p.exists()) else None,
                    })
                if resolved:
                    return resolved
        except Exception:
            pass
    if not RETAILACTION_EXTRACTED_DIR.exists():
        return []
    buckets: dict[str, list[dict[str, Any]]] = {"take": [], "put": [], "touch": [], "no_action": []}
    for meta_path in sorted(RETAILACTION_EXTRACTED_DIR.rglob("metadata.json")):
        if meta_path.name.startswith("._") or any(p.startswith("._") for p in meta_path.parts):
            continue
        r0 = meta_path.parent / "rank0_video.mp4"
        if not r0.exists():
            continue
        try:
            content = json.loads(meta_path.read_text(encoding="utf-8")).get("content", {})
            acts = (content.get("labels") or {}).get("action") or []
        except Exception:
            continue
        lbls = [str(a.get("label", "")).lower() for a in acts if a.get("label")]
        if "touch" in lbls:
            primary = "touch"
        elif "put" in lbls:
            primary = "put"
        elif "take" in lbls:
            primary = "take"
        else:
            primary = "no_action"
        if len(buckets[primary]) < limit_per_class:
            rel = r0.parent.relative_to(RETAILACTION_EXTRACTED_DIR)
            buckets[primary].append({
                "label": primary,
                "all_labels": sorted(set(lbls)) if lbls else ["no_action"],
                "display": f"[{primary.upper()}] {rel}",
                "rank0": str(r0),
                "rank1": str(meta_path.parent / "rank1_video.mp4") if (meta_path.parent / "rank1_video.mp4").exists() else None,
                "metadata": str(meta_path),
            })
        if all(len(v) >= limit_per_class for v in buckets.values()):
            break
    # Order so rare PUT & TOUCH are immediately visible right alongside TAKE!
    return buckets["touch"] + buckets["put"] + buckets["take"] + buckets["no_action"]


def _discover_retailaction_samples(limit: int = 30) -> list[Path]:
    """List sample video clips inside `data/retailaction/extracted/` if available."""
    indexed = _discover_retailaction_clips_indexed(limit_per_class=max(5, limit // 3))
    return [Path(item["rank0"]) for item in indexed[:limit]]


def _discover_rpc_test_samples(limit: int = 20) -> list[Path]:
    """List sample unseen RPC test images if prepared on disk."""
    test_dir = RPC_YOLO_DIR / "images" / "test"
    if not test_dir.exists():
        return []
    return sorted(test_dir.glob("*.jpg"))[:limit]


# ---------------------------------------------------------------------------
# Tab 0: Demo Storytelling Full Workflow (End-to-End untuk Presentasi Dosen)
# ---------------------------------------------------------------------------
def _build_story_stages(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ordered 8-stage end-to-end storytelling metadata synced to generated WebM clips."""
    clips = manifest.get("clips_used", {})
    p_t1 = (clips.get("take_1") or {}).get("pred") or {}
    p_t2 = (clips.get("take_2") or {}).get("pred") or {}
    p_tc = (clips.get("touch") or {}).get("pred") or {}
    p_pt = (clips.get("put") or {}).get("pred") or {}

    return [
        {
            "step": 1,
            "short": "1. QR Check-In",
            "title": "Tahap 1/8 — Customer Identification (QR Code Gate Check-In)",
            "badge": "CHECK-IN QR",
            "badge_type": "success",
            "video": (clips.get("qr") or {}).get("video"),
            "clip_info": f"Payload QR: `{(clips.get('qr') or {}).get('payload', 'CUSTOMER:CUST-001:...')}`",
            "cart": [],
            "event_log": {
                "Tahap": "1. Check-In",
                "Aksi": "QR_SCAN",
                "Produk": "-",
                "Keputusan Engine": "SESI DIBUKA (CUST-001)",
                "Delta": "0",
            },
            "talking_points": (
                "Pelanggan **Budi Santoso (CUST-001)** masuk ke toko dengan memindai QR Code smartphone "
                "melalui `OpenCV QRCodeDetector`. Sistem langsung membuka sesi belanja virtual di SQLite "
                "sehingga seluruh aktivitas pengambilan barang setelah ini otomatis terhubung ke identitas pelanggan ini."
            ),
            "pred": None,
            "raw_clip_dir": None,
        },
        {
            "step": 2,
            "short": "2. Orang Berjalan",
            "title": "Tahap 2/8 — Visual Monitoring: Orang Berjalan & Melihat Rak (NO_ACTION)",
            "badge": "ORANG BERJALAN (NO_ACTION)",
            "badge_type": "info",
            "video": (clips.get("walking") or {}).get("video"),
            "clip_info": f"Video Nyata RetailAction: `{(clips.get('walking') or {}).get('clip_dir', '-')}` (Kamera Plafon + Pose 24 Sendi)",
            "cart": [],
            "event_log": {
                "Tahap": "2. Berjalan",
                "Aksi": "NO_ACTION",
                "Produk": "-",
                "Keputusan Engine": "IGNORED (Tidak Ada Ambil)",
                "Delta": "0",
            },
            "talking_points": (
                "Saat pelanggan **berjalan di lorong dan melihat-lihat rak**, kamera plafon memantau kerangka "
                "tubuh (*24-joint pose skeleton* hijau). Karena tidak ada interaksi mengambil produk (`NO_ACTION`), "
                "keranjang virtual tetap kosong (`Rp 0`)."
            ),
            "pred": None,
            "raw_clip_dir": (clips.get("walking") or {}).get("clip_dir"),
        },
        {
            "step": 3,
            "short": "3. YOLO + ByteTrack",
            "title": "Tahap 3/8 — Product Detection & Object Tracking (YOLO11s + ByteTrack pada RPC)",
            "badge": "DETEKSI & TRACKING",
            "badge_type": "info",
            "video": (clips.get("tracking") or {}).get("video"),
            "clip_info": "YOLO11s terlatih pada RPC (`mAP@0.5 = 99,42%`, `46,66 FPS`) + ByteTrack (`MOTA = 0,9938`, `1 ID switch`)",
            "cart": [],
            "event_log": {
                "Tahap": "3. Tracking",
                "Aksi": "DETECT_TRACK",
                "Produk": "17 Meta-Kategori RPC",
                "Keputusan Engine": "Track ID & Lokasi Rak Aktif",
                "Delta": "0",
            },
            "talking_points": (
                "Di sisi produk, model **YOLO11s** yang telah kita latih pada dataset **RPC** mendeteksi "
                "17 meta-kategori produk supermarket (`mAP@0.5 = 99,42%`, `46,66 FPS`). Algoritma **ByteTrack** "
                "mempertahankan **Track ID** produk secara stabil antar-frame (`MOTA = 0,9938`, konsistensi ID `99,38%`) "
                "sehingga sistem tahu produk mana yang berpindah dari zona rak."
            ),
            "pred": None,
            "raw_clip_dir": None,
        },
        {
            "step": 4,
            "short": "4. TAKE #1 (+1)",
            "title": "Tahap 4/8 — Human-Object Interaction: TAKE Produk #1 (Masuk Keranjang)",
            "badge": "CONFIRMED TAKE (+1)",
            "badge_type": "success",
            "video": (clips.get("take_1") or {}).get("video"),
            "clip_info": (
                f"Video Nyata RetailAction: `{(clips.get('take_1') or {}).get('clip_dir', '-')}` | "
                f"Prediksi Model R(2+1)D-18+Pose: **{str(p_t1.get('predicted_action', 'take')).upper()} "
                f"({float(p_t1.get('confidence', 0.0))*100:.1f}%)** | GT: **TAKE**"
            ),
            "cart": [
                {
                    "sku_id": "SKU-006",
                    "name": "Biskuit Wafer Krim Vanila 140g",
                    "meta_category": "dessert",
                    "quantity": 1,
                    "unit_price_idr": 11000,
                }
            ],
            "event_log": {
                "Tahap": "4. TAKE #1",
                "Aksi": "TAKE",
                "Produk": "Biskuit Wafer Krim (SKU-006)",
                "Keputusan Engine": "CONFIRMED TAKE (+1)",
                "Delta": "+1",
            },
            "talking_points": (
                "Pelanggan mengambil produk pertama (**Biskuit Wafer Krim**). Model **R(2+1)D-18 + BiGRU Pose Fusion** "
                "memprediksi aksi **TAKE** dari dua sudut kamera plafon + kinematika 24 sendi. Setelah bukti temporal "
                "(`>=3 frame`) dan bukti spasial (produk keluar zona rak) terpenuhi, `+1 Biskuit Wafer Krim` otomatis "
                "masuk ke keranjang virtual (`Rp 11.000`)."
            ),
            "pred": p_t1,
            "raw_clip_dir": (clips.get("take_1") or {}).get("clip_dir"),
        },
        {
            "step": 5,
            "short": "5. TAKE #2 (+1)",
            "title": "Tahap 5/8 — Human-Object Interaction: TAKE Produk #2 (Multi-Produk)",
            "badge": "CONFIRMED TAKE (+1)",
            "badge_type": "success",
            "video": (clips.get("take_2") or {}).get("video"),
            "clip_info": (
                f"Video Nyata RetailAction: `{(clips.get('take_2') or {}).get('clip_dir', '-')}` | "
                f"Prediksi Model R(2+1)D-18+Pose: **{str(p_t2.get('predicted_action', 'take')).upper()} "
                f"({float(p_t2.get('confidence', 0.0))*100:.1f}%)** | GT: **TAKE**"
            ),
            "cart": [
                {
                    "sku_id": "SKU-006",
                    "name": "Biskuit Wafer Krim Vanila 140g",
                    "meta_category": "dessert",
                    "quantity": 1,
                    "unit_price_idr": 11000,
                },
                {
                    "sku_id": "SKU-007",
                    "name": "Teh Botol Melati Dingin 450ml",
                    "meta_category": "drink",
                    "quantity": 1,
                    "unit_price_idr": 6500,
                },
            ],
            "event_log": {
                "Tahap": "5. TAKE #2",
                "Aksi": "TAKE",
                "Produk": "Teh Botol Melati (SKU-007)",
                "Keputusan Engine": "CONFIRMED TAKE (+1)",
                "Delta": "+1",
            },
            "talking_points": (
                "Pelanggan kemudian mengambil produk kedua (**Teh Botol Melati**). Sistem kembali mengonfirmasi "
                "interaksi **TAKE** dan memperbarui keranjang virtual menjadi 2 SKU dengan total berjalan **Rp 17.500**."
            ),
            "pred": p_t2,
            "raw_clip_dir": (clips.get("take_2") or {}).get("clip_dir"),
        },
        {
            "step": 6,
            "short": "6. TOUCH (0)",
            "title": "Tahap 6/8 — Safeguard Supermarket Cashierless: TOUCH (Hanya Menyentuh Tanpa Mengambil)",
            "badge": "IGNORED TOUCH (0 FALSE ADD)",
            "badge_type": "warning",
            "video": (clips.get("touch") or {}).get("video"),
            "clip_info": (
                f"Video Nyata RetailAction: `{(clips.get('touch') or {}).get('clip_dir', '-')}` | "
                f"GT: **TOUCH** | Raw HOI: `{str(p_tc.get('predicted_action', '-')).upper()} "
                f"({float(p_tc.get('confidence', 0.0))*100:.1f}%)` -> **Ditolak Safeguard Spasial**"
            ),
            "cart": [
                {
                    "sku_id": "SKU-006",
                    "name": "Biskuit Wafer Krim Vanila 140g",
                    "meta_category": "dessert",
                    "quantity": 1,
                    "unit_price_idr": 11000,
                },
                {
                    "sku_id": "SKU-007",
                    "name": "Teh Botol Melati Dingin 450ml",
                    "meta_category": "drink",
                    "quantity": 1,
                    "unit_price_idr": 6500,
                },
            ],
            "event_log": {
                "Tahap": "6. TOUCH",
                "Aksi": "TOUCH",
                "Produk": "Produk Rak (Diperiksa)",
                "Keputusan Engine": "IGNORED / REJECTED (0 False Add)",
                "Delta": "0",
            },
            "talking_points": (
                "Bagian ini membuktikan **safeguard inti Supermarket Cashierless**: pelanggan hanya menyentuh/memeriksa "
                "produk di rak (**TOUCH**). Meskipun jumlah sampel kelas `touch` sangat langka di RetailAction "
                "(hanya 13 sampel / 0,35%) sehingga prediksi visual mentah rawan salah, **EventConfirmationEngine** "
                "memeriksa bukti fisik — karena produk **diam di zona rak (0 px perpindahan)**, sistem menolak "
                "penambahan item -> **0 False Addition**, keranjang tetap **Rp 17.500**!"
            ),
            "pred": p_tc,
            "raw_clip_dir": (clips.get("touch") or {}).get("clip_dir"),
        },
        {
            "step": 7,
            "short": "7. PUT (-1)",
            "title": "Tahap 7/8 — Human-Object Interaction: PUT (Mengembalikan Produk ke Rak)",
            "badge": "CONFIRMED PUT (-1)",
            "badge_type": "error",
            "video": (clips.get("put") or {}).get("video"),
            "clip_info": (
                f"Video Nyata RetailAction: `{(clips.get('put') or {}).get('clip_dir', '-')}` | "
                f"Prediksi Model R(2+1)D-18+Pose: **{str(p_pt.get('predicted_action', 'put')).upper()} "
                f"({float(p_pt.get('confidence', 0.0))*100:.1f}%)** | GT: **PUT**"
            ),
            "cart": [
                {
                    "sku_id": "SKU-006",
                    "name": "Biskuit Wafer Krim Vanila 140g",
                    "meta_category": "dessert",
                    "quantity": 1,
                    "unit_price_idr": 11000,
                }
            ],
            "event_log": {
                "Tahap": "7. PUT",
                "Aksi": "PUT",
                "Produk": "Teh Botol Melati (SKU-007)",
                "Keputusan Engine": "CONFIRMED PUT (-1 Dihapus)",
                "Delta": "-1",
            },
            "talking_points": (
                "Pelanggan berubah pikiran dan **mengembalikan Teh Botol Melati ke rak (PUT)**. Model usulan "
                "`R(2+1)D-18 + BiGRU Pose Fusion` dengan *Class-Balanced Sampler + Focal Loss* (yang menggandakan "
                "recall kelas minoritas `put` dari `27,27%` menjadi `54,55%`) mengenali aksi **PUT**, lalu engine "
                "memverifikasi bahwa `SKU-007` memang ada di keranjang sebelum menghapusnya -> total kembali **Rp 11.000**."
            ),
            "pred": p_pt,
            "raw_clip_dir": (clips.get("put") or {}).get("clip_dir"),
        },
        {
            "step": 8,
            "short": "8. Checkout",
            "title": "Tahap 8/8 — Automatic Checkout (Just Walk Out & Struk Digital SQLite)",
            "badge": "AUTOMATIC CHECKOUT",
            "badge_type": "success",
            "video": (clips.get("checkout") or {}).get("video"),
            "clip_info": "Sesi `CUST-001` ditutup otomatis -> Struk digital & log audit tersimpan di SQLite",
            "cart": [
                {
                    "sku_id": "SKU-006",
                    "name": "Biskuit Wafer Krim Vanila 140g",
                    "meta_category": "dessert",
                    "quantity": 1,
                    "unit_price_idr": 11000,
                }
            ],
            "event_log": {
                "Tahap": "8. Checkout",
                "Aksi": "EXIT_GATE",
                "Produk": "1 SKU (1 unit)",
                "Keputusan Engine": "STRUK DITERBITKAN (Rp 11.000)",
                "Delta": "SELESAI",
            },
            "talking_points": (
                "Pelanggan langsung keluar toko tanpa antre kasir (*Just Walk Out*). Sistem menyelesaikan sesi "
                "belanja, menghitung total akhir **Rp 11.000** (hanya Biskuit Wafer Krim — karena Teh Botol telah "
                "dikembalikan via `PUT` dan barang yang disentuh via `TOUCH` diabaikan), serta menerbitkan struk digital."
            ),
            "pred": None,
            "raw_clip_dir": None,
        },
    ]


def _resolve_repo_path(path_str: Optional[str]) -> Optional[Path]:
    """Resolve relative POSIX paths (or legacy Windows absolute paths) cross-platform."""
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists():
        return p
    rel = _PROJECT_ROOT / path_str.replace("\\", "/")
    if rel.exists():
        return rel
    # Fallback by filename inside simulation output folders
    name = Path(path_str.replace("\\", "/")).name
    for cand in (SIMULATION_OUTPUT_DIR / name, SIMULATION_OUTPUT_DIR / "story_scenes" / name):
        if cand.exists():
            return cand
    return rel


def render_tab_storytelling_demo() -> None:
    st.subheader("Demo Full Workflow End-to-End")
    st.caption(
        "Alur lengkap **Cashierless Supermarket Cashierless** dari awal sampai akhir dalam satu tempat: "
        "**QR Check-In → Orang Berjalan (NO_ACTION) → YOLO11s + ByteTrack → TAKE #1 → TAKE #2 → TOUCH (Ditolak) → PUT (Kembalikan) → Automatic Checkout**."
    )

    manifest_path = SIMULATION_OUTPUT_DIR / "storytelling_manifest.json"
    manifest = _read_json_safe(manifest_path)

    full_video_path = _resolve_repo_path(manifest.get("full_video"))
    if manifest is None or full_video_path is None or not full_video_path.exists():
        st.warning(
            "Video storytelling end-to-end belum tersedia di `outputs/simulation/cashierless_full_workflow_demo.webm`."
        )
        if st.button("Bangun Video Storytelling Full Workflow Sekarang", type="primary"):
            with st.spinner("Menjalankan model terlatih dan merender 8 adegan WebM (sekitar 20-35 detik)..."):
                try:
                    from scripts.build_storytelling_demo_video import build_all_storytelling_videos

                    build_all_storytelling_videos()
                    st.success("Video storytelling berhasil dibuat!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal membuat video storytelling: {exc}")
        return

    stages = _build_story_stages(manifest)

    story_mode = st.radio(
        "Mode Presentasi",
        [
            "Presentasi Interaktif Per Tahap (8 Langkah + Keranjang Live)",
            "Video Utuh End-to-End (1 Klik Putar Semua Workflow)",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="story_presentation_mode",
    )

    # ------------------------------------------------------------------
    # MODE A: Video Utuh Full Workflow
    # ------------------------------------------------------------------
    if story_mode.startswith("Video Utuh"):
        col_v, col_info = st.columns([1.65, 1.0], gap="large")
        with col_v:
            st.markdown(
                f"#### Video Utuh Full Workflow ({manifest.get('duration_sec', 0)} detik • "
                f"1280×720 HD • {manifest.get('total_frames', 0)} frame)"
            )
            full_bytes = full_video_path.read_bytes()
            st.video(full_bytes, format="video/webm")
            st.download_button(
                "Unduh Video Full Workflow (.webm) untuk Cadangan Presentasi",
                data=full_bytes,
                file_name="Cashierless_Supermarket_Full_Workflow_Demo.webm",
                mime="video/webm",
                use_container_width=True,
            )

        with col_info:
            st.markdown("#### Ringkasan Alur & Naskah Presentasi")
            m1, m2 = st.columns(2)
            m1.metric("Total Tahap Workflow", "8 Babak")
            m2.metric("False Add / False Rem", "0 / 0")
            m3, m4 = st.columns(2)
            m3.metric("YOLO11s mAP@0.5", "99,42%")
            m4.metric("ByteTrack MOTA", "0,9938")

            st.markdown("**Urutan Cerita Saat Video Diputar:**")
            for stg in stages:
                with st.expander(f"{stg['short']} — {stg['badge']}", expanded=False):
                    st.markdown(stg["talking_points"])
                    st.caption(stg["clip_info"])

    # ------------------------------------------------------------------
    # MODE B: Presentasi Interaktif Per Tahap (8 Langkah + Keranjang Live)
    # ------------------------------------------------------------------
    else:
        if "story_step_idx" not in st.session_state:
            st.session_state["story_step_idx"] = 0
        cur_idx = int(st.session_state["story_step_idx"])
        cur_idx = max(0, min(len(stages) - 1, cur_idx))

        # Horizontal 8-step timeline bar
        step_cols = st.columns(len(stages))
        for i, stg in enumerate(stages):
            btn_type = "primary" if i == cur_idx else "secondary"
            if step_cols[i].button(
                stg["short"],
                key=f"story_pill_{i}",
                type=btn_type,
                use_container_width=True,
            ):
                st.session_state["story_step_idx"] = i
                st.rerun()

        # Prev / Next / Reset navigation row
        nav1, nav2, nav3, nav4 = st.columns([1.0, 1.0, 1.0, 2.2])
        with nav1:
            if st.button("◀ Tahap Sebelumnya", disabled=(cur_idx == 0), use_container_width=True):
                st.session_state["story_step_idx"] = cur_idx - 1
                st.rerun()
        with nav2:
            if st.button("Tahap Selanjutnya ▶", type="primary", disabled=(cur_idx == len(stages) - 1), use_container_width=True):
                st.session_state["story_step_idx"] = cur_idx + 1
                st.rerun()
        with nav3:
            if st.button("↺ Ulang dari Awal", use_container_width=True):
                st.session_state["story_step_idx"] = 0
                st.rerun()
        with nav4:
            st.progress((cur_idx + 1) / len(stages), text=f"Progres Alur Belanja: Tahap {cur_idx + 1} dari {len(stages)}")

        active = stages[cur_idx]
        st.divider()
        st.markdown(f"### {active['title']}")
        st.caption(active["clip_info"])

        col_vid, col_side = st.columns([1.5, 1.0], gap="large")

        with col_vid:
            vid_path = _resolve_repo_path(active.get("video"))
            if vid_path is not None and vid_path.exists():
                st.video(vid_path.read_bytes(), format="video/webm")
            else:
                st.info("Video adegan belum ditemukan.")

            # Jika adegan berasal dari klip RetailAction nyata, tampilkan detail probabilitas & kamera kedua
            if active.get("pred") and isinstance(active["pred"], dict):
                probs = active["pred"].get("probabilities") or {}
                if probs:
                    with st.expander("Lihat Probabilitas Real Model R(2+1)D-18 + BiGRU Pose Fusion", expanded=False):
                        if pd is not None:
                            df_p = pd.DataFrame(
                                [{"Kelas": k.upper(), "Probabilitas": round(float(v), 4)} for k, v in probs.items()]
                            ).set_index("Kelas")
                            st.bar_chart(df_p)
                        else:
                            st.json(probs)

            # Tampilkan cuplikan kamera plafon kedua (rank1) bila ada (lookup langsung, tanpa rglob)
            raw_dir = active.get("raw_clip_dir")
            if raw_dir and RETAILACTION_EXTRACTED_DIR.exists():
                r1_candidates = [
                    RETAILACTION_EXTRACTED_DIR / "validation" / "validation" / raw_dir / "rank1_video.mp4",
                    RETAILACTION_EXTRACTED_DIR / "test" / "test" / raw_dir / "rank1_video.mp4",
                    RETAILACTION_EXTRACTED_DIR / "validation" / raw_dir / "rank1_video.mp4",
                    RETAILACTION_EXTRACTED_DIR / "test" / raw_dir / "rank1_video.mp4",
                ]
                r1_match = next((p for p in r1_candidates if p.exists()), None)
                if r1_match is not None:
                    with st.expander(f"Lihat Sudut Kamera Plafon 2 (`{raw_dir}/rank1_video.mp4`)", expanded=False):
                        st.video(r1_match.read_bytes(), format="video/mp4")

        with col_side:
            # 1) Naskah Storytelling
            badge_fn = getattr(st, active["badge_type"], st.info)
            badge_fn(f"**Status Tahap {active['step']}: {active['badge']}**\n\n{active['talking_points']}")

            # 2) Live Virtual Shopping Cart / Digital Receipt
            st.markdown("#### Keranjang Virtual Live (`CUST-001`)")
            cart_now = active["cart"]
            if active["step"] == 8:
                demo_receipt = {
                    "receipt_id": "RCPT-STORY-CUST001",
                    "store_name": "Cashierless Supermarket Simulasi",
                    "session_id": "SES-DEMO-CUST001",
                    "customer_id": "CUST-001",
                    "customer_name": "Budi Santoso",
                    "payment_method": "Auto-Debit Akun Pelanggan (Just Walk Out)",
                    "ended_at": "Otomatis saat keluar toko",
                    "total_items": sum(i["quantity"] for i in cart_now),
                    "total_unique_skus": len(cart_now),
                    "total_amount_formatted": format_idr(sum(i["quantity"] * i["unit_price_idr"] for i in cart_now)),
                    "items": [
                        {
                            **i,
                            "unit_price_formatted": format_idr(i["unit_price_idr"]),
                            "subtotal_formatted": format_idr(i["quantity"] * i["unit_price_idr"]),
                        }
                        for i in cart_now
                    ],
                }
                st.markdown(_render_receipt_html(demo_receipt), unsafe_allow_html=True)
            elif not cart_now:
                st.info("Keranjang masih kosong — **0 item (Rp 0)**")
            else:
                total_now = sum(i["quantity"] * i["unit_price_idr"] for i in cart_now)
                st.dataframe(
                    [
                        {
                            "SKU": i["sku_id"],
                            "Produk": i["name"],
                            "Qty": i["quantity"],
                            "Subtotal": format_idr(i["quantity"] * i["unit_price_idr"]),
                        }
                        for i in cart_now
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                st.metric("Total Belanja Berjalan", format_idr(total_now), delta=f"{len(cart_now)} SKU aktif", delta_color="off")

        # 3) Cumulative Audit Log up to current step
        st.markdown("#### Log Audit Perjalanan Pelanggan (Tahap 1 s.d. Saat Ini)")
        cum_logs = [stages[k]["event_log"] for k in range(cur_idx + 1)]
        st.dataframe(cum_logs, use_container_width=True, hide_index=True)

    st.caption(
        "Atribusi dataset demonstrasi: **RetailAction** oleh Standard Cognition "
        "(Standard.AI Dataset License, Copyright © Standard Corp. — `NOTICE.txt` & `docs/RETAILACTION_LICENSE.txt`) "
        "dan **RPC** (CC BY-NC-SA 4.0)."
    )


# ---------------------------------------------------------------------------
# Tab 1: Check-In QR & Sesi Pelanggan
# ---------------------------------------------------------------------------
def render_tab_qr_checkin(db: StoreDatabase, qr_mgr: QRSessionManager) -> None:
    st.subheader("1. Check-In QR & Manajemen Sesi Pelanggan")
    st.caption(
        "Simulasi gerbang masuk toko: pelanggan memindai QR Code "
        "`CUSTOMER:<customer_id>:<token>` untuk membuka sesi belanja virtual di SQLite."
    )

    multi_mode = st.toggle(
        "Aktifkan Mode Multi-Pelanggan (izinkan beberapa pelanggan belanja bersamaan)",
        value=st.session_state.get("multi_customer_mode", True),
        key="multi_customer_mode",
    )

    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    # Left: Generate QR & Register Customer
    with col_left:
        st.markdown("#### Generator QR Code Pelanggan")
        customers = db.list_customers()
        cust_options = {f"{c['customer_id']} — {c['name']}": c["customer_id"] for c in customers}
        selected_label = st.selectbox(
            "Pilih Pelanggan Terdaftar",
            options=list(cust_options.keys()),
            key="qr_select_customer",
        )
        selected_cid = cust_options[selected_label]

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            gen_clicked = st.button("Generate QR Code", type="primary", use_container_width=True)
        with col_btn2:
            quick_checkin = st.button("Check-In Cepat", use_container_width=True)

        if gen_clicked or st.session_state.get("last_qr_cid") == selected_cid:
            try:
                qr_info = qr_mgr.generate_customer_qr(selected_cid)
                st.session_state["last_qr_cid"] = selected_cid
                st.image(
                    qr_info["png_bytes"],
                    caption=f"Payload: {qr_info['payload']}",
                    width=230,
                )
                st.download_button(
                    "Unduh QR Code (PNG)",
                    data=qr_info["png_bytes"],
                    file_name=f"{selected_cid}_qr.png",
                    mime="image/png",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"Gagal membuat QR Code: {exc}")

        if quick_checkin:
            if not multi_mode:
                for active in qr_mgr.get_active_sessions():
                    if active["customer_id"] != selected_cid:
                        db.cancel_session(active["session_id"])
            res = qr_mgr.check_in_by_customer_id(selected_cid, reuse_active=True)
            if res["ok"]:
                st.success(res["message"])
            else:
                st.error(res["message"])

        with st.expander("Daftarkan Pelanggan Baru"):
            with st.form("register_customer_form", clear_on_submit=True):
                new_name = st.text_input("Nama Pelanggan", placeholder="Contoh: Rina Wulandari")
                new_cid = st.text_input("ID Pelanggan (opsional)", placeholder="Kosongkan untuk otomatis")
                submitted = st.form_submit_button("Simpan Pelanggan")
                if submitted:
                    if not new_name.strip():
                        st.warning("Nama pelanggan tidak boleh kosong.")
                    else:
                        try:
                            created = db.create_customer(
                                name=new_name.strip(),
                                customer_id=new_cid.strip() or None,
                            )
                            st.success(
                                f"Pelanggan baru terdaftar: **{created['customer_id']}** — {created['name']}"
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Gagal mendaftarkan pelanggan: {exc}")

    # Right: Scan QR from Upload / Manual Payload + Active Sessions
    with col_right:
        st.markdown("#### Pemindaian QR Gerbang Masuk (OpenCV QRCodeDetector)")
        scan_tab_upload, scan_tab_text = st.tabs(["Unggah Gambar QR", "Input Payload Manual"])

        with scan_tab_upload:
            uploaded_qr = st.file_uploader(
                "Unggah gambar QR Code (.png / .jpg)",
                type=["png", "jpg", "jpeg"],
                key="qr_image_uploader",
            )
            if uploaded_qr is not None:
                st.image(uploaded_qr, caption="Gambar QR yang diunggah", width=180)
                if st.button("Pindai & Check-In dari Gambar", type="primary"):
                    try:
                        if not multi_mode:
                            decoded = qr_mgr.decode_qr_from_image(uploaded_qr.getvalue())
                            if decoded and decoded[0].get("parsed"):
                                target_cid = decoded[0]["parsed"]["customer_id"]
                                for active in qr_mgr.get_active_sessions():
                                    if active["customer_id"] != target_cid:
                                        db.cancel_session(active["session_id"])
                        res = qr_mgr.check_in_by_image(uploaded_qr.getvalue(), reuse_active=True)
                        if res["ok"]:
                            st.success(res["message"])
                        else:
                            st.error(res["message"])
                    except Exception as exc:
                        st.error(f"Error decoding QR: {exc}")

        with scan_tab_text:
            manual_payload = st.text_input(
                "Masukkan Payload QR",
                placeholder="CUSTOMER:CUST-001:TK01-8F3A9C21",
                key="manual_qr_payload",
            )
            if st.button("Validasi & Check-In Payload"):
                if not multi_mode:
                    parsed = qr_mgr.parse_payload(manual_payload)
                    if parsed:
                        for active in qr_mgr.get_active_sessions():
                            if active["customer_id"] != parsed["customer_id"]:
                                db.cancel_session(active["session_id"])
                res = qr_mgr.check_in_by_payload(manual_payload, reuse_active=True)
                if res["ok"]:
                    st.success(res["message"])
                else:
                    st.error(res["message"])

        st.divider()
        st.markdown("#### Sesi Pelanggan Aktif Saat Ini")
        active_sessions = qr_mgr.get_active_sessions()
        if not active_sessions:
            st.info("Belum ada pelanggan yang sedang berbelanja. Lakukan check-in QR di atas.")
        else:
            for sess in active_sessions:
                cart_sum = db.get_cart_summary(sess["session_id"])
                with st.container(border=True):
                    c1, c2, c3 = st.columns([2.2, 1.3, 1.0])
                    with c1:
                        st.markdown(
                            f"**{sess['customer_name']}** (`{sess['customer_id']}`)  \n"
                            f"Sesi: `{sess['session_id']}`"
                        )
                    with c2:
                        st.metric(
                            "Keranjang",
                            f"{cart_sum['total_items']} item",
                            delta=cart_sum["total_amount_formatted"],
                            delta_color="off",
                        )
                    with c3:
                        if st.button(
                            "Checkout",
                            key=f"btn_co_{sess['session_id']}",
                            use_container_width=True,
                        ):
                            receipt = qr_mgr.checkout_session(sess["session_id"])
                            st.session_state["last_tab1_receipt"] = receipt
                            st.rerun()

        if "last_tab1_receipt" in st.session_state:
            st.markdown("#### Struk Terakhir dari Sesi Check-In")
            st.markdown(_render_receipt_html(st.session_state["last_tab1_receipt"]), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 2: Deteksi Produk (YOLO + ByteTrack)
# ---------------------------------------------------------------------------
def render_tab_product_detection(db: StoreDatabase) -> None:
    st.subheader("2. Deteksi & Pelacakan Produk (YOLO + ByteTrack)")
    st.caption(
        "Mendeteksi 17 meta-kategori Retail Product Checkout (RPC) dan melacak identitas "
        "produk lintas frame menggunakan ByteTrack."
    )

    model, load_err = load_yolo_model(str(RPC_YOLO_WEIGHTS))
    bt_mp4 = RPC_OUTPUT_DIR / "rpc_tracking_bytetrack.mp4"
    bs_mp4 = RPC_OUTPUT_DIR / "rpc_tracking_botsort.mp4"
    raw_mp4 = RPC_OUTPUT_DIR / "rpc_tracking_benchmark_input.mp4"
    bt_webm_file = RPC_OUTPUT_DIR / "rpc_tracking_bytetrack.webm"
    bs_webm_file = RPC_OUTPUT_DIR / "rpc_tracking_botsort.webm"
    has_demo_video = bt_webm_file.exists() or bt_mp4.exists()

    def _render_tracking_demo_videos() -> None:
        st.markdown("#### Putar Video Hasil Deteksi YOLO11s + Object Tracking (90 Frame @ 15 FPS)")
        vc1, vc2 = st.columns(2)
        with vc1:
            st.markdown("**ByteTrack + YOLO11s** *(MOTA 0,9938 | 1 ID Switch | 31,44 FPS)*")
            bt_webm = bt_webm_file.read_bytes() if bt_webm_file.exists() else (_transcode_video_to_webm(bt_mp4) if bt_mp4.exists() else None)
            if bt_webm:
                st.video(bt_webm, format="video/webm")
            elif bt_mp4.exists():
                st.video(str(bt_mp4))
            else:
                st.info("Video demo ByteTrack belum tersedia.")
        with vc2:
            if bs_webm_file.exists() or bs_mp4.exists():
                st.markdown("**BoT-SORT + YOLO11s** *(MOTA 0,9901 | 3 ID Switch | 31,63 FPS)*")
                bs_webm = bs_webm_file.read_bytes() if bs_webm_file.exists() else (_transcode_video_to_webm(bs_mp4) if bs_mp4.exists() else None)
                if bs_webm:
                    st.video(bs_webm, format="video/webm")
                elif bs_mp4.exists():
                    st.video(str(bs_mp4))
            elif raw_mp4.exists():
                st.markdown("**Video Input Asli**")
                raw_webm = _transcode_video_to_webm(raw_mp4)
                if raw_webm:
                    st.video(raw_webm, format="video/webm")

        track_json = _read_json_safe(RPC_OUTPUT_DIR / "tracking_benchmark.json")
        if track_json and track_json.get("trackers"):
            st.markdown("#### Ringkasan Metrik Tracking Video Ini")
            st.dataframe(list(track_json["trackers"].values()), use_container_width=True, hide_index=True)

    if model is None:
        st.info(
            f"**Mode Demo Cloud / Tanpa Bobot Live:** {load_err} "
            "Inferensi *live* pada gambar/video unggahan memerlukan file lokal `models/rpc_yolo_best.pt` "
            "(lihat panduan clone & setup di `README.md`). Di bawah ini Anda tetap dapat memutar "
            "**video hasil deteksi & tracking YOLO11s asli**."
        )
        if has_demo_video:
            _render_tracking_demo_videos()
        with st.expander("Lihat 17 Meta-Kategori Produk RPC yang Didukung"):
            catalog_rows = [
                {
                    "ID": idx,
                    "Meta-Kategori RPC": cat,
                    "Label Indonesia": RPC_META_CATEGORY_LABELS_ID.get(cat, cat),
                    "SKU Default": META_CATEGORY_DEFAULT_SKU.get(cat, "-"),
                }
                for idx, cat in enumerate(RPC_META_CATEGORIES)
            ]
            st.dataframe(catalog_rows, use_container_width=True, hide_index=True)
        return

    st.success(f"Model YOLO terlatih siap digunakan: `{RPC_YOLO_WEIGHTS.name}`")

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        conf_thresh = st.slider("Confidence Threshold", 0.10, 0.95, 0.35, 0.05, key="yolo_conf")
    with col_ctrl2:
        iou_thresh = st.slider("NMS IoU Threshold", 0.10, 0.90, 0.45, 0.05, key="yolo_iou")
    with col_ctrl3:
        use_bytetrack = st.checkbox("Aktifkan Tracking ByteTrack", value=True, key="yolo_bt")

    mode = st.radio(
        "Sumber Input",
        [
            "Video Demo Tracking RPC Lokal (ByteTrack & BoT-SORT)",
            "Unggah Video Singkat (ByteTrack Live)",
            "Sampel Test RPC Lokal",
            "Unggah Gambar Checkout",
        ],
        horizontal=True,
    )

    if mode == "Video Demo Tracking RPC Lokal (ByteTrack & BoT-SORT)":
        if not has_demo_video:
            st.info(
                "Video benchmark tracking lokal belum tersedia. Jalankan `src/rpc/track_demo.py` "
                "atau pilih mode unggah video di atas."
            )
        else:
            _render_tracking_demo_videos()

    elif mode in ("Unggah Gambar Checkout", "Sampel Test RPC Lokal"):
        img_bgr: Any = None
        img_caption = ""

        if mode == "Unggah Gambar Checkout":
            up_img = st.file_uploader(
                "Unggah gambar produk/rak (.jpg, .jpeg, .png)",
                type=["jpg", "jpeg", "png"],
                key="rpc_img_upload",
            )
            if up_img is not None and cv2 is not None and np is not None:
                arr = np.frombuffer(up_img.getvalue(), dtype=np.uint8)
                img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                img_caption = up_img.name
        else:
            samples = _discover_rpc_test_samples()
            if not samples:
                st.info(
                    "Belum ada gambar sampel di `data/rpc/yolo_dataset/images/test/`. "
                    "Silakan gunakan mode unggah gambar."
                )
            else:
                chosen = st.selectbox(
                    "Pilih Gambar Uji RPC (Unseen Test Split)",
                    options=samples,
                    format_func=lambda p: p.name,
                )
                if cv2 is not None and np is not None:
                    raw = np.frombuffer(chosen.read_bytes(), dtype=np.uint8)
                    img_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    img_caption = chosen.name

        if img_bgr is not None:
            if st.button("Jalankan Deteksi Produk", type="primary"):
                with st.spinner("Menjalankan inferensi YOLO..."):
                    if use_bytetrack:
                        results = model.track(
                            img_bgr,
                            conf=conf_thresh,
                            iou=iou_thresh,
                            tracker="bytetrack.yaml",
                            persist=False,
                            verbose=False,
                        )
                    else:
                        results = model.predict(
                            img_bgr,
                            conf=conf_thresh,
                            iou=iou_thresh,
                            verbose=False,
                        )
                    res = results[0]
                    annotated_bgr = res.plot()
                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                    det_rows: list[dict[str, Any]] = []
                    boxes = res.boxes
                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()
                        clss = boxes.cls.cpu().numpy().astype(int)
                        tids = (
                            boxes.id.cpu().numpy().astype(int).tolist()
                            if boxes.id is not None
                            else [None] * len(clss)
                        )
                        for idx, (box, cf, cid, tid) in enumerate(zip(xyxy, confs, clss, tids), start=1):
                            cat_name = str(model.names.get(int(cid), f"class_{cid}"))
                            prod = db.get_product_by_meta_category(cat_name)
                            det_rows.append(
                                {
                                    "No": idx,
                                    "Track ID": tid if tid is not None else "-",
                                    "Meta-Kategori RPC": cat_name,
                                    "SKU Katalog": prod["sku_id"] if prod else "-",
                                    "Nama Produk": prod["name"] if prod else cat_name,
                                    "Harga (IDR)": format_idr(prod["unit_price_idr"]) if prod else "-",
                                    "Confidence": round(float(cf), 4),
                                    "BBox (x1,y1,x2,y2)": f"({box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f})",
                                }
                            )

                c_orig, c_ann = st.columns(2)
                with c_orig:
                    st.image(
                        cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                        caption=f"Input: {img_caption}",
                        use_container_width=True,
                    )
                with c_ann:
                    st.image(
                        annotated_rgb,
                        caption=f"Hasil Deteksi ({len(det_rows)} objek)",
                        use_container_width=True,
                    )

                if det_rows:
                    st.markdown("#### Tabel Deteksi SKU & Kategori")
                    st.dataframe(det_rows, use_container_width=True, hide_index=True)
                else:
                    st.info("Tidak ada produk terdeteksi pada ambang confidence saat ini.")

    else:
        up_vid = st.file_uploader(
            "Unggah video checkout / rak (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            key="rpc_vid_upload",
        )
        max_frames = st.slider("Maksimum Frame Diproses", 15, 180, 60, 15)
        if up_vid is not None and st.button("Jalankan YOLO + ByteTrack pada Video", type="primary"):
            if cv2 is None:
                st.error("OpenCV diperlukan untuk memproses video.")
                return
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
                tmp_in.write(up_vid.getvalue())
                in_path = Path(tmp_in.name)

            cap = cv2.VideoCapture(str(in_path))
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 15.0
            annotated_frames: list[Any] = []
            key_frames: list[tuple[int, Any]] = []
            track_summary: dict[int, dict[str, Any]] = {}
            frame_idx = 0

            progress = st.progress(0.0, text="Memproses frame video dengan YOLO11s + ByteTrack...")
            while frame_idx < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                results = model.track(
                    frame,
                    conf=conf_thresh,
                    iou=iou_thresh,
                    tracker="bytetrack.yaml" if use_bytetrack else "botsort.yaml",
                    persist=True,
                    verbose=False,
                )
                res = results[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    confs = res.boxes.conf.cpu().numpy()
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    tids = (
                        res.boxes.id.cpu().numpy().astype(int).tolist()
                        if res.boxes.id is not None
                        else list(range(len(clss)))
                    )
                    for cf, cid, tid in zip(confs, clss, tids):
                        cat = str(model.names.get(int(cid), f"class_{cid}"))
                        entry = track_summary.setdefault(
                            int(tid),
                            {"Track ID": int(tid), "Meta-Kategori": cat, "Frames": 0, "Max Conf": 0.0},
                        )
                        entry["Frames"] += 1
                        entry["Max Conf"] = max(entry["Max Conf"], round(float(cf), 4))

                plotted_bgr = res.plot()
                annotated_frames.append(plotted_bgr)
                if frame_idx in (0, max_frames // 3, (2 * max_frames) // 3, max_frames - 1):
                    key_frames.append((frame_idx, cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)))
                frame_idx += 1
                progress.progress(min(1.0, frame_idx / max_frames))

            cap.release()
            in_path.unlink(missing_ok=True)
            progress.empty()

            st.success(
                f"Selesai memproses {frame_idx} frame — terdeteksi {len(track_summary)} objek unik (Track ID)."
            )
            out_webm = _encode_frames_to_webm_bytes(annotated_frames, fps=fps_in)
            if out_webm:
                st.markdown("#### Video Hasil Deteksi & Tracking (Putar Langsung)")
                st.video(out_webm, format="video/webm")
            if key_frames:
                with st.expander("Cuplikan Keyframes Video"):
                    cols = st.columns(len(key_frames))
                    for col, (fidx, rgb) in zip(cols, key_frames):
                        col.image(rgb, caption=f"Frame #{fidx}", use_container_width=True)
            if track_summary:
                st.dataframe(list(track_summary.values()), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 3: Pengenalan Interaksi (Take / Put / Touch)
# ---------------------------------------------------------------------------
def render_tab_interaction_hoi(db: StoreDatabase) -> None:
    st.subheader("3. Pengenalan Interaksi Pelanggan-Produk (Take / Put / Touch)")
    st.caption(
        "Klasifikasi Human-Object Interaction (HOI) dari klip video RetailAction, "
        "dilanjutkan dengan validasi aturan konfirmasi (`EventConfirmationEngine`)."
    )

    hoi_bundle, load_err = load_hoi_checkpoint(str(RETAILACTION_WEIGHTS))
    if hoi_bundle is None:
        st.warning(
            f"**Model HOI RetailAction belum tersedia.** {load_err}\n\n"
            "Latih model klasifikasi interaksi terlebih dahulu hingga bobot tersimpan di "
            "`models/retailaction_best.pt`. Tidak ada probabilitas palsu yang dibuat."
        )
        st.info(
            "**Aturan Konfirmasi Event (Aktif di Tab 4):**\n"
            "- **TAKE**: membutuhkan kestabilan temporal (>=3 frame), confidence >= ambang, "
            "serta bukti produk keluar dari rak / masuk tangan pelanggan -> `+1` ke keranjang.\n"
            "- **PUT**: membutuhkan kestabilan temporal + produk **sudah ada di keranjang** "
            "pelanggan -> `-1` / hapus dari keranjang.\n"
            "- **TOUCH**: **selalu ditolak (`ignored_touch`)** — hanya dicatat ke audit log, "
            "tidak pernah mengubah keranjang."
        )
        return

    st.success(
        f"Model HOI siap digunakan: `{RETAILACTION_WEIGHTS.name}` "
        f"(sumber: `{hoi_bundle.get('source', '-')}`, kelas: `{hoi_bundle.get('classes')}`)"
    )

    indexed_clips = _discover_retailaction_clips_indexed(limit_per_class=25)
    source_opts = ["Unggah Klip Video Interaksi"]
    if indexed_clips:
        source_opts.insert(0, "Sampel Video RetailAction Lokal (2 Kamera Plafon + Pose)")
    src_mode = st.radio("Sumber Klip Interaksi", source_opts, horizontal=True)

    clip_path: Optional[Path] = None
    rank1_path: Optional[Path] = None
    meta_path: Optional[Path] = None
    gt_label_str: Optional[str] = None
    temp_file_to_delete: Optional[Path] = None

    if src_mode.startswith("Sampel Video RetailAction Lokal"):
        fc1, fc2 = st.columns([1.0, 2.2])
        with fc1:
            cls_filter = st.selectbox(
                "Filter Kelas Interaksi Asli",
                ["Semua", "TAKE", "PUT", "TOUCH", "NO_ACTION"],
                key="ra_cls_filter",
            )
        filtered = (
            indexed_clips
            if cls_filter == "Semua"
            else [c for c in indexed_clips if c["label"] == cls_filter.lower()]
        )
        if not filtered:
            st.info("Tidak ada klip untuk filter kelas tersebut.")
            return
        with fc2:
            chosen_item = st.selectbox(
                "Pilih Klip Toko Nyata RetailAction",
                options=filtered,
                format_func=lambda item: item["display"],
            )
        clip_path = Path(chosen_item["rank0"])
        rank1_path = Path(chosen_item["rank1"]) if chosen_item.get("rank1") else None
        meta_path = Path(chosen_item["metadata"]) if chosen_item.get("metadata") else None
        gt_label_str = ", ".join(x.upper() for x in chosen_item["all_labels"])

        # Putar langsung video RetailAction (Kamera Plafon Rank0, Rank1, & Overlay Pose!)
        st.markdown(f"#### Pemutar Video Multi-View RetailAction *(Label Ground-Truth: **{gt_label_str}**)*")
        vcol1, vcol2, vcol3 = st.columns(3)
        with vcol1:
            st.caption("Kamera Plafon 1 (`rank0_video.mp4`)")
            st.video(clip_path.read_bytes(), format="video/mp4")
        with vcol2:
            if rank1_path and rank1_path.exists():
                st.caption("Kamera Plafon 2 (`rank1_video.mp4`)")
                st.video(rank1_path.read_bytes(), format="video/mp4")
            else:
                st.info("Kamera kedua tidak tersedia untuk klip ini.")
        with vcol3:
            st.caption("Overlay Pose 24 Sendi + Titik Interaksi")
            ann_webm = _render_retailaction_annotated_webm(clip_path)
            if ann_webm:
                st.video(ann_webm, format="video/webm")
            else:
                st.info("Overlay pose tidak tersedia.")
    else:
        up_clip = st.file_uploader(
            "Unggah klip video interaksi (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            key="hoi_clip_upload",
        )
        if up_clip is not None:
            st.video(up_clip.getvalue())
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tf.write(up_clip.getvalue())
                clip_path = Path(tf.name)
                temp_file_to_delete = clip_path

    # Konteks validasi EventConfirmationEngine
    with st.expander("Konteks Validasi Keranjang Virtual (Simulasi Keputusan Engine)", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            products = db.list_products()
            sku_opts = {f"{p['sku_id']} — {p['name']}": p["sku_id"] for p in products}
            chosen_sku = sku_opts[st.selectbox("Produk yang Diinteraksi", list(sku_opts.keys()), key="hoi_sku")]
        with c2:
            product_left_shelf = st.checkbox("Bukti spasial: produk keluar dari zona rak", value=True)
        with c3:
            already_in_cart = st.checkbox("Status keranjang: produk sudah ada di keranjang", value=False)

    if clip_path is not None and st.button("Analisis Interaksi (Take / Put / Touch)", type="primary"):
        try:
            with st.spinner("Menjalankan inferensi R(2+1)D-18 + BiGRU Pose Fusion di GPU/CPU..."):
                if hoi_bundle.get("uses_pose") or "train_eval_hoi" in str(hoi_bundle.get("source", "")):
                    from src.retailaction.train_eval_hoi import predict_retailaction_clip

                    pred = predict_retailaction_clip(hoi_bundle, clip_path, metadata_path=meta_path)
                else:
                    frames = _extract_clip_frames(clip_path, num_frames=int(hoi_bundle.get("num_frames", 16)))
                    pred = _run_hoi_inference(hoi_bundle, frames)

            st.caption(
                f"Mode Inferensi: **{'Dual-View (rank0+rank1)' if pred.get('used_dual_view') else 'Single-View'}** | "
                f"Kinematika Pose 24 Sendi: **{'Aktif' if pred.get('used_pose') else 'Tidak tersedia (RGB-only)'}**"
                + (f" | Ground Truth: **{gt_label_str}**" if gt_label_str else "")
            )

            # Probabilitas kelas
            col_p1, col_p2 = st.columns([1.2, 1.0])
            with col_p1:
                st.markdown("#### Distribusi Probabilitas Kelas HOI")
                probs = pred["probabilities"]
                if pd is not None:
                    df_prob = pd.DataFrame(
                        [{"Aksi": k.upper(), "Probabilitas": v} for k, v in probs.items()]
                    ).set_index("Aksi")
                    st.bar_chart(df_prob)
                else:
                    st.json(probs)

            with col_p2:
                # Jalankan keputusan nyata lewat EventConfirmationEngine in-memory
                sim_engine = EventConfirmationEngine(
                    db=None,
                    min_confirm_frames=1,
                    min_confidence=float(SIMULATION_CONFIG["min_confidence"]),
                )
                sim_engine.associator.register_track(1, "CUST-001", "PREVIEW-SES")
                if already_in_cart:
                    sim_engine._increment_cart("PREVIEW-SES", chosen_sku)

                decision = sim_engine.process_observation(
                    InteractionObservation(
                        frame_idx=1,
                        raw_action=pred["predicted_action"],
                        confidence=pred["confidence"],
                        customer_track_id=1,
                        sku_id=chosen_sku,
                        product_removed_from_shelf=product_left_shelf,
                        product_returned_to_shelf=not product_left_shelf,
                    )
                )

                st.markdown("#### Keputusan EventConfirmationEngine")
                st.metric(
                    "Prediksi Model HOI",
                    pred["predicted_action"].upper(),
                    delta=f"Confidence {pred['confidence']:.2%}",
                    delta_color="off",
                )
                if decision.confirmed_action in ("confirmed_take", "confirmed_put"):
                    st.success(f"**{decision.confirmed_action}** (delta: {decision.cart_delta:+d})\n\n{decision.reason}")
                elif decision.confirmed_action == "ignored_touch":
                    st.warning(f"**{decision.confirmed_action}** (delta: 0)\n\n{decision.reason}")
                else:
                    st.error(f"**{decision.confirmed_action}** (delta: 0)\n\n{decision.reason}")
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat inferensi HOI: {exc}")
        finally:
            if temp_file_to_delete is not None:
                temp_file_to_delete.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Tab 4: Simulasi Keranjang Virtual & Automatic Checkout
# ---------------------------------------------------------------------------
def render_tab_virtual_cart_sim(db: StoreDatabase, qr_mgr: QRSessionManager) -> None:
    st.subheader("4. Simulasi Keranjang Virtual & Automatic Checkout")
    st.caption(
        "Uji alur penuh Cashierless: asosiasi pelanggan-produk, konfirmasi temporal & spasial, "
        "penolakan TOUCH, pencegahan penghapusan palsu, dan penerbitan struk digital otomatis."
    )

    sim_mode = st.radio(
        "Mode Simulasi",
        [
            "Runner Skenario Terstandar (Skenario 1–6)",
            "Simulator Interaktif Live (Terhubung ke Sesi Aktif Tab 1)",
        ],
        horizontal=True,
    )

    if sim_mode == "Runner Skenario Terstandar (Skenario 1–6)":
        with st.expander("Konfigurasi Parameter EventConfirmationEngine", expanded=False):
            p1, p2, p3, p4 = st.columns(4)
            min_frames = p1.slider("Min Confirm Frames", 1, 5, int(SIMULATION_CONFIG["min_confirm_frames"]))
            min_conf = p2.slider("Min Confidence", 0.30, 0.95, float(SIMULATION_CONFIG["min_confidence"]), 0.05)
            cooldown = p3.slider("Cooldown Frames", 0, 25, int(SIMULATION_CONFIG["cooldown_frames"]))
            max_dist = p4.slider("Max Jarak Asosiasi (px)", 60, 260, int(SIMULATION_CONFIG["max_association_distance_px"]), 10)

        engine_params = {
            "min_confirm_frames": min_frames,
            "min_confidence": min_conf,
            "cooldown_frames": cooldown,
            "max_association_distance_px": float(max_dist),
        }

        col_sel, col_b1, col_b2 = st.columns([2.2, 1.0, 1.0])
        with col_sel:
            scenario_map = {s.title: s.scenario_id for s in SCENARIO_CATALOG}
            chosen_title = st.selectbox("Pilih Skenario Pengujian", list(scenario_map.keys()))
            chosen_sid = scenario_map[chosen_title]
        with col_b1:
            st.write("")
            run_one = st.button("Jalankan Skenario Ini", type="primary", use_container_width=True)
        with col_b2:
            st.write("")
            run_all = st.button("Jalankan Semua (1–6)", use_container_width=True)

        if run_one:
            st.session_state["sim_single_result"] = run_scenario(chosen_sid, engine_params=engine_params)
            st.session_state.pop("sim_all_result", None)
        if run_all:
            st.session_state["sim_all_result"] = run_all_scenarios(engine_params=engine_params)
            st.session_state["sim_single_result"] = st.session_state["sim_all_result"]["scenarios"][chosen_sid - 1]

        # Tampilkan ringkasan semua skenario jika baru menjalankan batch 1-6
        if "sim_all_result" in st.session_state:
            all_res = st.session_state["sim_all_result"]
            summ = all_res["summary"]
            st.markdown("#### Ringkasan Evaluasi Seluruh Skenario (1–6)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rata-rata Akurasi Item", f"{summ['mean_item_accuracy']:.1%}")
            m2.metric("Association Success Rate", f"{summ['mean_association_success_rate']:.1%}")
            m3.metric("Total False Additions", summ["total_false_additions"])
            m4.metric("Total False Removals", summ["total_false_removals"])

            table_rows = [
                {
                    "ID": r["scenario_id"],
                    "Skenario": r["title"],
                    "Item Accuracy": f"{r['metrics']['item_accuracy']:.1%}",
                    "Exact Match": "YA" if r["metrics"]["exact_cart_match"] else "TIDAK",
                    "False Add": r["metrics"]["false_additions"],
                    "False Rem": r["metrics"]["false_removals"],
                    "Assoc. Rate": f"{r['metrics']['association_success_rate']:.1%}",
                    "Confirmed Take": r["metrics"]["total_confirmed_takes"],
                    "Confirmed Put": r["metrics"]["total_confirmed_puts"],
                    "Ignored Touch": r["metrics"]["total_ignored_touches"],
                }
                for r in all_res["scenarios"]
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

            if st.button("Simpan Hasil Simulasi ke `outputs/simulation/simulation_results.json`"):
                out_file = SIMULATION_OUTPUT_DIR / "simulation_results.json"
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
                st.success(f"Hasil simulasi tersimpan ke `{out_file}` dan siap tampil di Tab 5!")

        # Detail skenario tunggal
        res = st.session_state.get("sim_single_result")
        if res is not None:
            st.divider()
            st.markdown(f"### {res['title']}")
            st.write(res["description"])
            st.caption(f"Ekspektasi sistem: {res['expected_behavior']}")

            met = res["metrics"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Item Recording Accuracy", f"{met['item_accuracy']:.1%}")
            k2.metric("False Additions", met["false_additions"])
            k3.metric("False Removals", met["false_removals"])
            k4.metric("Association Success Rate", f"{met['association_success_rate']:.1%}")

            # 2D Frame Viewer + Virtual Cart
            col_vis, col_cart = st.columns([1.25, 1.0], gap="large")
            with col_vis:
                st.markdown("#### Animasi Video & Inspeksi Spasial (Rak & Tangan Pelanggan)")
                frames = res["frames"]
                decisions = res["decisions"]
                if frames:
                    if st.checkbox("Putar Animasi Video Skenario (WebM)", value=True, key=f"anim_s{res['scenario_id']}"):
                        anim_bgr = []
                        for fd, dec in zip(frames, decisions):
                            fig_a = _render_scenario_frame_plot(fd, dec, res["shelf_roi"])
                            if fig_a is not None:
                                fig_a.canvas.draw()
                                buf = np.asarray(fig_a.canvas.buffer_rgba())
                                anim_bgr.append(cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR))
                                plt.close(fig_a)
                        sc_webm = _encode_frames_to_webm_bytes(anim_bgr, fps=2.0)
                        if sc_webm:
                            st.video(sc_webm, format="video/webm")

                    f_slider = st.slider(
                        "Inspeksi Frame Manual",
                        0,
                        len(frames) - 1,
                        len(frames) - 1,
                        key=f"frame_slider_s{res['scenario_id']}",
                    )
                    fig = _render_scenario_frame_plot(frames[f_slider], decisions[f_slider], res["shelf_roi"])
                    if fig is not None:
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)

            with col_cart:
                st.markdown("#### Keranjang Virtual & Automatic Checkout")
                for rcpt in res["receipts"]:
                    st.markdown(_render_receipt_html(rcpt), unsafe_allow_html=True)

            st.markdown("#### Log Audit Konfirmasi Event (Take / Put / Touch)")
            log_rows = [
                {
                    "Frame": d["frame_idx"],
                    "Pelanggan": d["customer_id"] or "-",
                    "SKU": d["sku_id"] or "-",
                    "Raw Action": d["raw_action"].upper(),
                    "Conf": d["confidence"],
                    "Keputusan": d["confirmed_action"],
                    "Delta": f"{d['cart_delta']:+d}" if d["cart_delta"] != 0 else "0",
                    "Alasan": d["reason"],
                }
                for d in res["decisions"]
            ]
            st.dataframe(log_rows, use_container_width=True, hide_index=True)
        else:
            st.info("Klik **Jalankan Skenario Ini** atau **Jalankan Semua (1–6)** untuk memulai simulasi.")

    # ------------------------------------------------------------------
    # Sub-Mode B: Interactive Live Simulator tied to Tab 1 SQLite DB
    # ------------------------------------------------------------------
    else:
        active_sessions = qr_mgr.get_active_sessions()
        if not active_sessions:
            st.warning(
                "Belum ada sesi pelanggan aktif. Silakan lakukan **Check-In QR** pada Tab 1 terlebih dahulu."
            )
            return

        if "live_engine" not in st.session_state:
            st.session_state["live_engine"] = EventConfirmationEngine(
                db=db,
                min_confirm_frames=int(SIMULATION_CONFIG["min_confirm_frames"]),
                min_confidence=float(SIMULATION_CONFIG["min_confidence"]),
                cooldown_frames=int(SIMULATION_CONFIG["cooldown_frames"]),
            )
            st.session_state["live_frame_counter"] = 1

        engine: EventConfirmationEngine = st.session_state["live_engine"]
        engine.db = db

        sess_map = {
            f"{s['customer_name']} ({s['customer_id']}) — {s['session_id']}": s
            for s in active_sessions
        }
        chosen_sess = sess_map[st.selectbox("Pilih Sesi Pelanggan Aktif", list(sess_map.keys()))]
        sid = chosen_sess["session_id"]
        cid = chosen_sess["customer_id"]
        track_id = abs(hash(cid)) % 1000 + 100
        engine.associator.register_track(track_id, cid, sid)

        products = db.list_products()
        prod_map = {
            f"{p['sku_id']} — {p['name']} ({format_idr(p['unit_price_idr'])})": p
            for p in products
        }
        c1, c2, c3, c4 = st.columns([2.2, 1.0, 1.0, 1.1])
        with c1:
            chosen_prod = prod_map[st.selectbox("Pilih Produk Rak", list(prod_map.keys()))]
        with c2:
            action = st.selectbox("Aksi Interaksi", ["take", "put", "touch"], format_func=str.upper)
        with c3:
            conf = st.slider("Confidence", 0.30, 0.99, 0.88, 0.01, key="live_conf")
        with c4:
            n_frames = st.number_input("Durasi Frame", min_value=1, max_value=6, value=3)

        spatial_removed = st.checkbox(
            "Produk berpindah keluar dari zona rak (bukti spasial TAKE)",
            value=(action == "take"),
        )

        col_act1, col_act2 = st.columns(2)
        with col_act1:
            if st.button("Kirim Urutan Frame ke Engine", type="primary", use_container_width=True):
                last_dec = None
                for _ in range(int(n_frames)):
                    f_idx = int(st.session_state["live_frame_counter"])
                    st.session_state["live_frame_counter"] = f_idx + 1
                    last_dec = engine.process_observation(
                        InteractionObservation(
                            frame_idx=f_idx,
                            raw_action=action,
                            confidence=conf,
                            customer_track_id=track_id,
                            sku_id=chosen_prod["sku_id"],
                            meta_category=chosen_prod["meta_category"],
                            product_removed_from_shelf=spatial_removed if action == "take" else None,
                            product_returned_to_shelf=True if action == "put" else None,
                        )
                    )
                if last_dec is not None:
                    if last_dec.cart_modified:
                        st.success(f"Keputusan: **{last_dec.confirmed_action}** — {last_dec.reason}")
                    elif last_dec.confirmed_action == "ignored_touch":
                        st.warning(f"Keputusan: **{last_dec.confirmed_action}** — {last_dec.reason}")
                    else:
                        st.info(f"Keputusan: **{last_dec.confirmed_action}** — {last_dec.reason}")

        with col_act2:
            if st.button("Automatic Checkout & Terbitkan Struk", use_container_width=True):
                receipt = qr_mgr.checkout_session(sid)
                st.session_state["live_last_receipt"] = receipt
                st.rerun()

        st.divider()
        cart_col, log_col = st.columns([1.0, 1.2], gap="large")
        with cart_col:
            st.markdown("#### Keranjang Virtual Saat Ini")
            cart_summary = db.get_cart_summary(sid)
            if cart_summary["items"]:
                st.dataframe(
                    [
                        {
                            "SKU": i["sku_id"],
                            "Produk": i["name"],
                            "Qty": i["quantity"],
                            "Harga": format_idr(i["unit_price_idr"]),
                            "Subtotal": format_idr(i["subtotal_idr"]),
                        }
                        for i in cart_summary["items"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                st.metric("Total Belanja Berjalan", cart_summary["total_amount_formatted"])
            else:
                st.info("Keranjang virtual masih kosong (Rp 0).")

        with log_col:
            st.markdown("#### Log Audit Interaksi (SQLite)")
            ev_rows = db.get_interaction_events(session_id=sid, limit=100)
            if ev_rows:
                st.dataframe(
                    [
                        {
                            "Frame": e["frame_idx"],
                            "SKU": e["sku_id"] or "-",
                            "Raw": e["raw_action"].upper(),
                            "Conf": round(float(e["confidence"]), 2),
                            "Keputusan": e["confirmed_action"],
                            "Alasan": e["reason"],
                        }
                        for e in ev_rows
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Belum ada event interaksi tercatat untuk sesi ini.")

        if "live_last_receipt" in st.session_state:
            st.markdown("#### Struk Digital Automatic Checkout")
            st.markdown(_render_receipt_html(st.session_state["live_last_receipt"]), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 5: Dashboard Hasil Evaluasi Eksperimen (100% Real Artifacts, Zero Fabrication)
# ---------------------------------------------------------------------------
def render_tab_evaluation_dashboard() -> None:
    st.subheader("5. Dashboard Hasil Evaluasi Eksperimen")
    st.caption(
        "Membaca secara otomatis metrik JSON dan grafik PNG asli dari direktori "
        "`outputs/rpc/`, `outputs/retailaction/`, `outputs/simulation/`, dan `outputs/figures/`. "
        "Tidak ada angka yang direkayasa apabila artefak eksperimen belum dihasilkan."
    )

    # 1) RPC Object Detection & Tracking
    st.markdown("### A. Deteksi Produk & Object Tracking (Dataset RPC)")
    rpc_yolo_json = _read_json_safe(RPC_OUTPUT_DIR / "yolo_test_metrics.json")
    rpc_track_json = _read_json_safe(RPC_OUTPUT_DIR / "tracking_benchmark.json")

    if rpc_yolo_json is not None:
        tm = rpc_yolo_json.get("test_metrics", {})
        sp = rpc_yolo_json.get("inference_speed_gpu", {})
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("mAP@0.5", f"{tm.get('map50', 0):.4f}")
        c2.metric("mAP@0.5:0.95", f"{tm.get('map50_95', 0):.4f}")
        c3.metric("Precision", f"{tm.get('precision', 0):.4f}")
        c4.metric("Recall", f"{tm.get('recall', 0):.4f}")
        c5.metric("F1-Score", f"{tm.get('f1_score', 0):.4f}")

        if sp:
            st.caption(
                f"Model: `{rpc_yolo_json.get('model', '-')}` | "
                f"GPU: `{rpc_yolo_json.get('gpu', {}).get('device_name', '-')}` | "
                f"Kecepatan Inferensi: `{sp}`"
            )
        per_cls = rpc_yolo_json.get("per_class_test_metrics")
        if per_cls:
            with st.expander("Metrik Per-Kategori RPC (Test Split)"):
                st.dataframe(per_cls, use_container_width=True, hide_index=True)
    else:
        st.info(
            "**Deteksi Produk RPC: Belum tersedia.** "
            "File `outputs/rpc/yolo_test_metrics.json` belum ditemukan."
        )

    if rpc_track_json is not None:
        trackers = rpc_track_json.get("trackers", {})
        if trackers:
            st.markdown("#### Benchmark Tracking (ByteTrack vs BoT-SORT)")
            st.dataframe(list(trackers.values()), use_container_width=True, hide_index=True)
    else:
        st.info(
            "**Benchmark Object Tracking: Belum tersedia.** "
            "File `outputs/rpc/tracking_benchmark.json` belum ditemukan."
        )

    # 2) RetailAction HOI Classification
    st.divider()
    st.markdown("### B. Klasifikasi Interaksi Take / Put / Touch (Dataset RetailAction)")
    ra_jsons = (
        sorted(p for p in RETAILACTION_OUTPUT_DIR.glob("*.json") if p.name != "sample_clips_index.json")
        if RETAILACTION_OUTPUT_DIR.exists()
        else []
    )
    if not ra_jsons:
        st.info(
            "**Evaluasi HOI RetailAction: Belum tersedia.** "
            "Belum ada file metrik JSON di `outputs/retailaction/`."
        )
    else:
        for jp in ra_jsons:
            data = _read_json_safe(jp)
            if data is None:
                continue
            with st.expander(f"Hasil Evaluasi: `{jp.name}`", expanded=True):
                # Kasus terstruktur: perbandingan `baseline` vs `proposed` (hoi_test_metrics.json)
                if "proposed" in data and isinstance(data["proposed"], dict):
                    p_tm = data["proposed"].get("test_metrics", {})
                    b_tm = (data.get("baseline") or {}).get("test_metrics", {})
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Accuracy (Proposed)", f"{float(p_tm.get('accuracy', 0)):.2%}")
                    c2.metric(
                        "Balanced Accuracy",
                        f"{float(p_tm.get('balanced_accuracy', 0)):.2%}",
                        delta=f"{(float(p_tm.get('balanced_accuracy', 0)) - float(b_tm.get('balanced_accuracy', 0)))*100:+.2f}% vs Baseline",
                    )
                    c3.metric("Macro F1", f"{float(p_tm.get('macro_f1', 0)):.4f}")
                    c4.metric("Weighted F1", f"{float(p_tm.get('weighted_f1', 0)):.4f}")
                    put_rec_p = float(((p_tm.get("per_class") or {}).get("put") or {}).get("recall", 0))
                    put_rec_b = float(((b_tm.get("per_class") or {}).get("put") or {}).get("recall", 0))
                    c5.metric(
                        "Recall Kelas PUT",
                        f"{put_rec_p:.2%}",
                        delta=f"{(put_rec_p - put_rec_b)*100:+.2f}% vs Baseline",
                    )
                    comp_rows = []
                    for key_m, label_m in [("baseline", "Baseline R3D-18 (Single-View CE)"), ("proposed", "Proposed R(2+1)D-18 + BiGRU Pose (Dual-View)")]:
                        blk = data.get(key_m) or {}
                        tm_i = blk.get("test_metrics") or {}
                        pc_i = tm_i.get("per_class") or {}
                        if tm_i:
                            comp_rows.append(
                                {
                                    "Model": label_m,
                                    "Accuracy": f"{float(tm_i.get('accuracy', 0)):.2%}",
                                    "Balanced Acc": f"{float(tm_i.get('balanced_accuracy', 0)):.2%}",
                                    "Macro F1": round(float(tm_i.get("macro_f1", 0)), 4),
                                    "Weighted F1": round(float(tm_i.get("weighted_f1", 0)), 4),
                                    "TAKE F1": round(float((pc_i.get("take") or {}).get("f1_score", 0)), 4),
                                    "PUT Recall": f"{float((pc_i.get('put') or {}).get('recall', 0)):.2%}",
                                    "PUT F1": round(float((pc_i.get("put") or {}).get("f1_score", 0)), 4),
                                }
                            )
                    if comp_rows:
                        st.dataframe(comp_rows, use_container_width=True, hide_index=True)
                    if st.checkbox(f"Tampilkan Detail JSON Mentah ({jp.name})", value=False, key=f"raw_json_{jp.name}"):
                        st.json(data)
                else:
                    # Fallback generic top-level / test_metrics
                    metric_src = data.get("test_metrics", data)
                    headline_keys = [
                        ("accuracy", "Accuracy"),
                        ("macro_f1", "Macro F1"),
                        ("f1_macro", "Macro F1"),
                        ("weighted_f1", "Weighted F1"),
                        ("precision_macro", "Macro Precision"),
                        ("recall_macro", "Macro Recall"),
                    ]
                    shown: list[tuple[str, Any]] = []
                    seen_labels: set[str] = set()
                    for key, label in headline_keys:
                        if key in metric_src and isinstance(metric_src[key], (int, float)) and label not in seen_labels:
                            shown.append((label, metric_src[key]))
                            seen_labels.add(label)
                    if shown:
                        cols = st.columns(len(shown))
                        for col, (lbl, val) in zip(cols, shown):
                            col.metric(lbl, f"{float(val):.4f}")
                    st.json(data)

    # 3) Cashierless Supermarket Simulation Results
    st.divider()
    st.markdown("### C. Evaluasi Simulasi Keranjang Virtual (Skenario 1–6 & Integrasi Model)")
    sim_jsons = (
        sorted(p for p in SIMULATION_OUTPUT_DIR.glob("*.json") if p.name != "storytelling_manifest.json")
        if SIMULATION_OUTPUT_DIR.exists()
        else []
    )
    if not sim_jsons:
        st.info(
            "**Hasil Simulasi Tersimpan: Belum tersedia.** "
            "Jalankan semua skenario di **Tab 4** lalu klik tombol simpan, atau jalankan skrip "
            "evaluasi simulasi untuk menulis file ke `outputs/simulation/`."
        )
    else:
        for spath in sim_jsons:
            sdata = _read_json_safe(spath)
            if sdata is None:
                continue
            with st.expander(f"Artefak Simulasi: `{spath.name}`", expanded=True):
                ctrl = sdata.get("controlled_scenarios_1_to_6") if isinstance(sdata.get("controlled_scenarios_1_to_6"), dict) else sdata
                if "summary" in ctrl and isinstance(ctrl["summary"], dict):
                    st.markdown("#### 1) Skenario Terkontrol (Skenario 1–6)")
                    sm = ctrl["summary"]
                    c1, c2, c3, c4 = st.columns(4)
                    if "mean_item_accuracy" in sm:
                        c1.metric("Rata-rata Akurasi Item", f"{sm['mean_item_accuracy']:.1%}")
                    if "mean_association_success_rate" in sm:
                        c2.metric("Association Rate", f"{sm['mean_association_success_rate']:.1%}")
                    if "total_false_additions" in sm:
                        c3.metric("False Additions", sm["total_false_additions"])
                    if "total_false_removals" in sm:
                        c4.metric("False Removals", sm["total_false_removals"])
                if "scenarios" in ctrl and isinstance(ctrl["scenarios"], list):
                    rows = [
                        {
                            "Skenario": r.get("title", r.get("scenario_id")),
                            "Item Accuracy": f"{float(r.get('metrics', {}).get('item_accuracy', 0)):.1%}",
                            "False Add": r.get("metrics", {}).get("false_additions"),
                            "False Rem": r.get("metrics", {}).get("false_removals"),
                            "Assoc. Rate": f"{float(r.get('metrics', {}).get('association_success_rate', 0)):.1%}",
                        }
                        for r in ctrl["scenarios"]
                    ]
                    st.dataframe(rows, use_container_width=True, hide_index=True)

                mil = sdata.get("model_in_the_loop_integration")
                if isinstance(mil, dict) and isinstance(mil.get("metrics"), dict):
                    st.markdown("#### 2) Pengujian Integrasi Model-in-the-Loop (21 Klip Uji Nyata)")
                    mm = mil["metrics"]
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Akurasi Pencatatan", f"{float(mm.get('item_accuracy', 0)):.1%}")
                    m2.metric("Association Rate", f"{float(mm.get('association_success_rate', 0)):.1%}")
                    m3.metric("False Additions", mm.get("false_additions", 0))
                    m4.metric("False Removals", mm.get("false_removals", 0))
                    m5.metric("Missed Removals", mm.get("missed_removals", 0))
                elif "scenarios" not in ctrl:
                    st.json(sdata)

    # 4) Gallery of Real Generated Figures (`outputs/figures/`)
    st.divider()
    st.markdown("### D. Galeri Grafik & Visualisasi Evaluasi (`outputs/figures/`)")
    fig_files = (
        sorted(
            p
            for p in FIGURES_OUTPUT_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if FIGURES_OUTPUT_DIR.exists()
        else []
    )
    if not fig_files:
        st.info(
            "**Grafik Evaluasi: Belum tersedia.** "
            "Belum ada file gambar PNG/JPG di `outputs/figures/`."
        )
    else:
        for i in range(0, len(fig_files), 2):
            cols = st.columns(2)
            for col, img_path in zip(cols, fig_files[i : i + 2]):
                col.image(
                    str(img_path),
                    caption=img_path.name,
                    use_container_width=True,
                )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Cashierless Supermarket — Simulasi Computer Vision",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            .hero-box {
                background: linear-gradient(120deg, #0f172a 0%, #0f766e 100%);
                padding: 20px 26px;
                border-radius: 12px;
                color: #f8fafc;
                margin-bottom: 18px;
            }
            .hero-box h1 {
                margin: 0;
                font-size: 1.75rem;
                color: #ffffff;
            }
            .hero-box p {
                margin: 6px 0 0 0;
                font-size: 0.95rem;
                color: #cbd5e1;
            }
        </style>
        <div class="hero-box">
            <h1>Cashierless Supermarket — Simulasi Computer Vision (Konsep Supermarket Cashierless)</h1>
            <p>Integrasi Check-In QR, Deteksi Produk RPC (YOLO + ByteTrack), Pengenalan Interaksi RetailAction (Take / Put / Touch), Keranjang Virtual, dan Automatic Checkout.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    db = get_database()
    qr_mgr = get_qr_manager()

    # Sidebar: Status Kesiapan Model, Database & Artefak
    with st.sidebar:
        st.markdown("### Status Sistem & Artefak")
        yolo_ok = RPC_YOLO_WEIGHTS.exists()
        hoi_ok = RETAILACTION_WEIGHTS.exists()
        active_cnt = len(qr_mgr.get_active_sessions())
        prod_cnt = len(db.list_products())

        st.markdown(
            f"- **Model YOLO RPC**: {'Tersedia' if yolo_ok else 'Belum tersedia'}\n"
            f"- **Model HOI RetailAction**: {'Tersedia' if hoi_ok else 'Belum tersedia'}\n"
            f"- **Katalog SQLite**: {prod_cnt} produk (17 kategori RPC)\n"
            f"- **Sesi Pelanggan Aktif**: {active_cnt}"
        )

        st.divider()
        st.markdown("### Manajemen Database Demo")
        if st.button("Reset Sesi & Keranjang Demo", use_container_width=True):
            db.reset_simulation_data(keep_catalog=True)
            st.session_state.pop("live_engine", None)
            st.session_state.pop("live_last_receipt", None)
            st.session_state.pop("last_tab1_receipt", None)
            st.success("Data sesi, keranjang, dan log interaksi berhasil direset.")
            st.rerun()

        st.caption(f"SQLite DB: `{DEFAULT_DB_PATH.name}`")

    tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "0. Demo Full Workflow",
            "1. Check-In QR & Sesi Pelanggan",
            "2. Deteksi Produk (YOLO + ByteTrack)",
            "3. Pengenalan Interaksi (Take / Put / Touch)",
            "4. Simulasi Keranjang Virtual & Automatic Checkout",
            "5. Dashboard Hasil Evaluasi Eksperimen",
        ]
    )

    with tab0:
        render_tab_storytelling_demo()
    with tab1:
        render_tab_qr_checkin(db, qr_mgr)
    with tab2:
        render_tab_product_detection(db)
    with tab3:
        render_tab_interaction_hoi(db)
    with tab4:
        render_tab_virtual_cart_sim(db, qr_mgr)
    with tab5:
        render_tab_evaluation_dashboard()


if __name__ == "__main__":
    main()
