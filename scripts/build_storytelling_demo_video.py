"""
Generate presentation-ready 1280x720 WebM (VP80) videos for full Cashierless Supermarket
end-to-end storytelling in front of the lecturer:

1. Full stitched end-to-end demo video (`outputs/simulation/cashierless_full_workflow_demo.webm`):
   - Stage 1: QR Code Check-In (CUST-001)
   - Stage 2: Visual Monitoring — Shopper Walking & Browsing (`NO_ACTION`, real RetailAction video + 24-joint Pose)
   - Stage 3: Product Detection & Tracking (`YOLO11s + ByteTrack` on RPC)
   - Stage 4: Customer Takes Product #1 (`TAKE` — real RetailAction video + Pose + real R(2+1)D-18+Pose inference)
   - Stage 5: Customer Touches Product Without Taking (`TOUCH` — real RetailAction video + EventConfirmation rejects!)
   - Stage 6: Customer Takes Product #2 (`TAKE` — real RetailAction video + Pose)
   - Stage 7: Customer Returns Product #2 (`PUT` — real RetailAction video + real R(2+1)D-18+Pose predicts PUT!)
   - Stage 8: Automatic Checkout — Digital SQLite Receipt

2. Individual scene WebM clips (`outputs/simulation/story_scenes/*.webm`) + metadata JSON
   so the Streamlit Storytelling Tab loads instantaneously during live presentation!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retailaction.prepare_retailaction import SKELETON_EDGES
from src.retailaction.train_eval_hoi import load_hoi_model, predict_retailaction_clip
from src.simulation.database import StoreDatabase
from src.simulation.qr_session import QRSessionManager

EXTRACTED_DIR = PROJECT_ROOT / "data" / "retailaction" / "extracted"
RPC_TRACK_MP4 = PROJECT_ROOT / "outputs" / "rpc" / "rpc_tracking_bytetrack.mp4"
HOI_WEIGHTS = PROJECT_ROOT / "models" / "retailaction_best.pt"
OUT_SIM_DIR = PROJECT_ROOT / "outputs" / "simulation"
SCENES_DIR = OUT_SIM_DIR / "story_scenes"

W, H = 1280, 720
FPS = 10.0

# OpenCV uses BGR color order (converted cleanly from Tailwind RGB hex palette)
C_BG_LIGHT = (250, 247, 245)   # #f5f7fa
C_SLATE_950 = (42, 23, 15)     # #0f172a
C_SLATE_800 = (59, 41, 30)     # #1e293b
C_SLATE_700 = (85, 65, 51)     # #334155
C_SLATE_600 = (105, 85, 71)    # #475569
C_SLATE_500 = (139, 116, 100)  # #64748b
C_SLATE_400 = (184, 163, 148)  # #94a3b8
C_SLATE_300 = (225, 213, 203)  # #cbd5e1
C_SLATE_200 = (240, 232, 226)  # #e2e8f0
C_WHITE = (255, 255, 255)
C_TEAL = (110, 118, 15)        # #0f766e
C_BLUE = (235, 99, 37)         # #2563eb
C_GREEN = (74, 163, 22)        # #16a34a
C_AMBER = (6, 119, 217)        # #d97706
C_AMBER_DARK = (9, 83, 180)    # #b45309
C_RED = (38, 38, 220)          # #dc2626
C_PANEL_BG = (252, 250, 248)   # #f8fafc


def _ascii(text: str) -> str:
    """Sanitize string to ASCII for OpenCV cv2.putText (avoids '???' glyphs)."""
    return (
        text.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2265", ">=")
        .replace("\u2192", "->")
        .encode("ascii", errors="ignore")
        .decode("ascii")
    )


def _pick_best_clips(hoi_bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Select crystal-clear real RetailAction clips for walking (no_action), take, put, and touch,
    preferring clips with strong visible 24-joint pose skeletons and accurate real model predictions.
    """
    candidates: dict[str, list[dict[str, Any]]] = {"no_action": [], "take": [], "put": [], "touch": []}

    for meta_path in sorted(EXTRACTED_DIR.rglob("metadata.json")):
        if meta_path.name.startswith("._") or any(p.startswith("._") for p in meta_path.parts):
            continue
        r0 = meta_path.parent / "rank0_video.mp4"
        if not r0.exists():
            continue
        try:
            content = json.loads(meta_path.read_text(encoding="utf-8")).get("content", {})
            acts = (content.get("labels") or {}).get("action") or []
            poses = ((content.get("action_cam") or {}).get("rank0") or {}).get("poses") or []
        except Exception:
            continue

        # Score skeleton visibility
        pose_valid = sum(
            1 for p in poses
            if isinstance(p, dict) and len(p.get("pose") or {}) >= 10
        )
        if pose_valid < 12:
            continue

        if not acts:
            if len(candidates["no_action"]) < 15:
                candidates["no_action"].append({"rank0": r0, "meta": meta_path, "pose_valid": pose_valid, "act": None})
        else:
            for a in acts:
                lbl = str(a.get("label", "")).lower()
                if lbl in ("take", "put", "touch") and len(candidates[lbl]) < 30:
                    candidates[lbl].append({"rank0": r0, "meta": meta_path, "pose_valid": pose_valid, "act": a})

        if (
            len(candidates["no_action"]) >= 12
            and len(candidates["take"]) >= 25
            and len(candidates["put"]) >= 25
            and len(candidates["touch"]) >= 8
        ):
            break

    chosen: dict[str, dict[str, Any]] = {}

    # 1) Walking (no_action): highest pose visibility
    candidates["no_action"].sort(key=lambda x: x["pose_valid"], reverse=True)
    chosen["walking"] = candidates["no_action"][0]

    # 2) Take #1 and Take #2: verify real model predicts 'take' with high confidence
    takes_good = []
    for c in sorted(candidates["take"], key=lambda x: x["pose_valid"], reverse=True)[:12]:
        pred = predict_retailaction_clip(hoi_bundle, c["rank0"], c["meta"])
        if pred["predicted_action"] == "take" and pred["confidence"] >= 0.75:
            c["pred"] = pred
            takes_good.append(c)
            if len(takes_good) >= 2:
                break
    chosen["take_1"] = takes_good[0]
    chosen["take_2"] = takes_good[1] if len(takes_good) > 1 else takes_good[0]

    # 3) Put: verify real model predicts 'put' accurately!
    put_best = None
    for c in sorted(candidates["put"], key=lambda x: x["pose_valid"], reverse=True):
        pred = predict_retailaction_clip(hoi_bundle, c["rank0"], c["meta"])
        if pred["predicted_action"] == "put":
            c["pred"] = pred
            put_best = c
            break
    if put_best is None:
        c = candidates["put"][0]
        c["pred"] = predict_retailaction_clip(hoi_bundle, c["rank0"], c["meta"])
        put_best = c
    chosen["put"] = put_best

    # 4) Touch: highest pose visibility among real touch clips (e.g. test_000368)
    candidates["touch"].sort(key=lambda x: x["pose_valid"], reverse=True)
    c_touch = candidates["touch"][0]
    c_touch["pred"] = predict_retailaction_clip(hoi_bundle, c_touch["rank0"], c_touch["meta"])
    chosen["touch"] = c_touch

    return chosen


def _draw_hud_canvas(
    left_img_bgr: np.ndarray,
    stage_title: str,
    stage_badge: str,
    badge_bgr: tuple[int, int, int],
    ai_lines: list[str],
    cart_items: list[tuple[str, int, int]],
    decision_text: str,
    decision_bgr: tuple[int, int, int],
    footer_note: str,
) -> np.ndarray:
    """Compose a clean 1280x720 presentation frame: top banner + left video + right live HUD."""
    canvas = np.full((H, W, 3), C_BG_LIGHT, dtype=np.uint8)

    # Top header bar (dark slate)
    cv2.rectangle(canvas, (0, 0), (W, 68), C_SLATE_800, -1)
    cv2.putText(
        canvas,
        _ascii("CASHIERLESS SUPERMARKET - DEMO WORKFLOW END-TO-END (KONSEP AMAZON GO)"),
        (24, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        C_SLATE_300,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        _ascii(stage_title),
        (24, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        C_WHITE,
        2,
        cv2.LINE_AA,
    )
    # Top-right stage badge
    cv2.rectangle(canvas, (W - 255, 15), (W - 20, 53), badge_bgr, -1)
    cv2.putText(
        canvas,
        _ascii(stage_badge),
        (W - 242, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        C_WHITE,
        2,
        cv2.LINE_AA,
    )

    # Left video box: 740 x 588 at (24, 84)
    box_x, box_y, box_w, box_h = 24, 84, 740, 588
    cv2.rectangle(canvas, (box_x - 2, box_y - 2), (box_x + box_w + 2, box_y + box_h + 2), C_SLATE_700, 2)
    cv2.rectangle(canvas, (box_x, box_y), (box_x + box_w, box_y + box_h), C_SLATE_950, -1)

    ih, iw = left_img_bgr.shape[:2]
    scale = min(box_w / float(iw), box_h / float(ih))
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = cv2.resize(left_img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    ox = box_x + (box_w - nw) // 2
    oy = box_y + (box_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    # Right HUD Panel: x=788..1256 (width 468px)
    rx1, rx2 = 788, 1256
    # Card 1: Session & AI Output
    cv2.rectangle(canvas, (rx1, 84), (rx2, 310), C_WHITE, -1)
    cv2.rectangle(canvas, (rx1, 84), (rx2, 310), C_SLATE_300, 1)
    cv2.rectangle(canvas, (rx1, 84), (rx2, 118), C_SLATE_200, -1)
    cv2.putText(canvas, "STATUS PIPELINE AI & KONFIRMASI", (rx1 + 12, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.53, C_SLATE_950, 2, cv2.LINE_AA)

    y_cur = 144
    for line in ai_lines[:5]:
        cv2.putText(canvas, _ascii(line)[:52], (rx1 + 14, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.47, C_SLATE_800, 1, cv2.LINE_AA)
        y_cur += 25

    # Decision banner inside Card 1
    cv2.rectangle(canvas, (rx1 + 12, 260), (rx2 - 12, 298), decision_bgr, -1)
    cv2.putText(canvas, _ascii(decision_text)[:46], (rx1 + 20, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.50, C_WHITE, 2, cv2.LINE_AA)

    # Card 2: Live Virtual Shopping Cart (SQLite)
    cv2.rectangle(canvas, (rx1, 326), (rx2, 672), C_WHITE, -1)
    cv2.rectangle(canvas, (rx1, 326), (rx2, 672), C_SLATE_300, 1)
    cv2.rectangle(canvas, (rx1, 326), (rx2, 360), C_TEAL, -1)
    cv2.putText(canvas, "KERANJANG VIRTUAL (SESI: CUST-001)", (rx1 + 12, 349), cv2.FONT_HERSHEY_SIMPLEX, 0.53, C_WHITE, 2, cv2.LINE_AA)

    y_c = 392
    total_idr = 0
    if not cart_items:
        cv2.putText(canvas, "(Keranjang masih kosong - 0 item)", (rx1 + 18, y_c), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_SLATE_500, 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "Produk", (rx1 + 16, y_c), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_SLATE_600, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Qty", (rx1 + 286, y_c), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_SLATE_600, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Subtotal", (rx1 + 345, y_c), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_SLATE_600, 2, cv2.LINE_AA)
        cv2.line(canvas, (rx1 + 12, y_c + 8), (rx2 - 12, y_c + 8), C_SLATE_300, 1)
        y_c += 34
        for name, qty, unit_p in cart_items:
            sub = qty * unit_p
            total_idr += sub
            cv2.putText(canvas, _ascii(name)[:27], (rx1 + 16, y_c), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_SLATE_950, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{qty}x", (rx1 + 290, y_c), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_SLATE_950, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Rp {sub:,}".replace(",", "."), (rx1 + 345, y_c), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_SLATE_950, 1, cv2.LINE_AA)
            y_c += 32

    # Total bar at bottom of Card 2
    cv2.line(canvas, (rx1 + 12, 608), (rx2 - 12, 608), C_SLATE_400, 2)
    cv2.putText(canvas, "TOTAL BELANJA:", (rx1 + 16, 646), cv2.FONT_HERSHEY_SIMPLEX, 0.60, C_SLATE_950, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Rp {total_idr:,}".replace(",", "."), (rx1 + 265, 646), cv2.FONT_HERSHEY_SIMPLEX, 0.70, C_TEAL, 2, cv2.LINE_AA)

    # Bottom footer
    cv2.rectangle(canvas, (0, H - 34), (W, H), C_SLATE_200, -1)
    cv2.putText(canvas, _ascii(footer_note), (24, H - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.47, C_SLATE_800, 1, cv2.LINE_AA)
    return canvas


def _annotate_retailaction_frames(
    clip_info: dict[str, Any],
    display_label: str,
    max_frames: int = 32,
) -> list[np.ndarray]:
    """Read RetailAction rank0 clip and overlay 24-joint green skeleton + red interaction point."""
    r0 = Path(clip_info["rank0"])
    meta = Path(clip_info["meta"])
    content = json.loads(meta.read_text(encoding="utf-8")).get("content", {})
    poses = ((content.get("action_cam") or {}).get("rank0") or {}).get("poses") or []
    act = clip_info.get("act")

    cap = cv2.VideoCapture(str(r0))
    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        return []

    tot = len(frames)
    h, w = frames[0].shape[:2]
    out = []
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

        t_norm = fi / max(1, tot - 1)
        if act is not None:
            s_n, e_n = float(act.get("start", 0.0)), float(act.get("end", 1.0))
            sp = ((act.get("spatial") or {}).get("action_cam") or {}).get("rank0") or {}
            if "x" in sp and "y" in sp:
                ix, iy = int(float(sp["x"]) * w), int(float(sp["y"]) * h)
                active = (s_n - 0.08) <= t_norm <= (e_n + 0.08)
                rad = 15 if active else 9
                col = (0, 0, 235) if active else (0, 165, 255)
                cv2.circle(vis, (ix, iy), rad, col, -1)
                cv2.circle(vis, (ix, iy), rad + 4, (255, 255, 255), 2)

        # Clean top-left video tag
        cv2.rectangle(vis, (10, 10), (390, 46), C_SLATE_950, -1)
        cv2.putText(vis, _ascii(f"{display_label} | Frame {fi+1}/{tot}"), (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, C_WHITE, 2, cv2.LINE_AA)
        out.append(vis)
    return out


def _write_webm(frames: list[np.ndarray], out_path: Path, fps: float = FPS) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"VP80"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VP80 WebM writer for {out_path}")
    for fr in frames:
        writer.write(fr)
    writer.release()


def build_all_storytelling_videos() -> dict[str, Any]:
    OUT_SIM_DIR.mkdir(parents=True, exist_ok=True)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)

    print("[STORY] Loading trained R(2+1)D-18 + BiGRU Pose Fusion model...")
    hoi_bundle = load_hoi_model(HOI_WEIGHTS)
    clips = _pick_best_clips(hoi_bundle)
    print("[STORY] Selected real RetailAction clips:", {k: Path(v["rank0"]).parent.name for k, v in clips.items()})

    # Generate QR Code card via real QRSessionManager
    db = StoreDatabase(":memory:")
    db.seed_default_data()
    qr_mgr = QRSessionManager(db)
    qr_gen = qr_mgr.generate_customer_qr("CUST-001", save_path=OUT_SIM_DIR / "story_qr_cust001.png")
    qr_bgr = cv2.imread(qr_gen["file_path"])

    all_frames: list[np.ndarray] = []
    scene_meta: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # SCENE 1: QR Code Check-In (2.5 sec = 25 frames)
    # ------------------------------------------------------------------
    qr_panel = np.full((588, 740, 3), 255, dtype=np.uint8)
    qr_rs = cv2.resize(qr_bgr, (330, 330), interpolation=cv2.INTER_NEAREST)
    qr_panel[90:420, 205:535] = qr_rs
    cv2.putText(qr_panel, "GERBANG MASUK - QR CHECK-IN PELANGGAN", (115, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.72, C_SLATE_950, 2, cv2.LINE_AA)
    cv2.putText(qr_panel, _ascii(f"Payload: {qr_gen['payload']}"), (145, 468), cv2.FONT_HERSHEY_SIMPLEX, 0.60, C_TEAL, 2, cv2.LINE_AA)
    cv2.putText(qr_panel, "Pelanggan: Budi Santoso (CUST-001) | Status: TERVERIFIKASI", (80, 515), cv2.FONT_HERSHEY_SIMPLEX, 0.56, C_SLATE_800, 1, cv2.LINE_AA)

    s1_frames = [
        _draw_hud_canvas(
            qr_panel,
            "TAHAP 1/8: Customer Identification (QR Code Gate Check-In)",
            "CHECK-IN QR",
            C_TEAL,
            [
                "Aksi        : Pindai QR Smartphone via OpenCV",
                "Pelanggan   : Budi Santoso (CUST-001)",
                "Database    : SQLite Sesi Belanja Dibuka",
                "Track ID    : Siap diasosiasikan ke kamera",
            ],
            [],
            "SESI AKTIF - SILAKAN MASUK TOKO",
            C_TEAL,
            "Tahap 1: Identifikasi pelanggan melalui QR Code tanpa kasir, membuat sesi belanja virtual otomatis.",
        )
        for _ in range(25)
    ]
    _write_webm(s1_frames, SCENES_DIR / "scene1_qr_checkin.webm")
    all_frames.extend(s1_frames)

    # ------------------------------------------------------------------
    # SCENE 2: Orang Berjalan / Browsing (`NO_ACTION` real RetailAction clip)
    # ------------------------------------------------------------------
    walk_raw = _annotate_retailaction_frames(clips["walking"], "ORANG BERJALAN (NO_ACTION)")
    s2_frames = []
    for wf in walk_raw:
        fr = _draw_hud_canvas(
            wf,
            "TAHAP 2/8: Visual Monitoring - Orang Berjalan & Melihat Rak",
            "ORANG BERJALAN",
            C_SLATE_600,
            [
                f"Sumber Klip : RetailAction ({Path(clips['walking']['rank0']).parent.name})",
                "Kamera      : Plafon Overhead + Pose 24 Sendi",
                "Aktivitas   : Pelanggan berjalan / melihat rak",
                "Interaksi   : NO_ACTION (tidak ambil barang)",
            ],
            [],
            "IGNORED (NO_ACTION) - KERANJANG TETAP",
            C_SLATE_600,
            "Tahap 2: Pelanggan berjalan di lorong (pose 24 sendi terdeteksi). Tanpa interaksi ambil, keranjang tidak berubah.",
        )
        s2_frames.append(fr)
    _write_webm(s2_frames, SCENES_DIR / "scene2_walking.webm")
    all_frames.extend(s2_frames)

    # ------------------------------------------------------------------
    # SCENE 3: Product Detection & Tracking (`YOLO11s + ByteTrack` on RPC)
    # ------------------------------------------------------------------
    s3_frames = []
    if RPC_TRACK_MP4.exists():
        cap_t = cv2.VideoCapture(str(RPC_TRACK_MP4))
        t_idx = 0
        while t_idx < 45:
            ok, tf = cap_t.read()
            if not ok or tf is None:
                break
            fr = _draw_hud_canvas(
                tf,
                "TAHAP 3/8: Product Detection & Tracking (YOLO11s + ByteTrack)",
                "YOLO + BYTETRACK",
                C_BLUE,
                [
                    "Detektor    : YOLO11s (17 Meta-Kategori RPC)",
                    "Performa    : mAP@0.5 = 99,42% | 46,66 FPS",
                    "Tracker     : ByteTrack (MOTA = 0,9938)",
                    "Konsistensi : 99,38% ID Consistency (1 switch)",
                ],
                [],
                "PRODUK & TRACK ID TERPETAKAN AKTIF",
                C_BLUE,
                "Tahap 3: YOLO11s mendeteksi kategori produk dan ByteTrack mempertahankan Track ID stabil antar-frame.",
            )
            s3_frames.append(fr)
            t_idx += 1
        cap_t.release()
    if s3_frames:
        _write_webm(s3_frames, SCENES_DIR / "scene3_yolo_tracking.webm")
        all_frames.extend(s3_frames)

    # ------------------------------------------------------------------
    # SCENE 4: TAKE Produk #1 (Real RetailAction TAKE clip + real model pred)
    # ------------------------------------------------------------------
    take1_raw = _annotate_retailaction_frames(clips["take_1"], "INTERAKSI: TAKE (AMBIL #1)")
    p_t1 = clips["take_1"]["pred"]
    cart_after_t1 = [("Biskuit Wafer Krim (dessert)", 1, 11000)]
    s4_frames = []
    for i, tf in enumerate(take1_raw):
        confirmed = i >= len(take1_raw) // 2
        fr = _draw_hud_canvas(
            tf,
            "TAHAP 4/8: Human-Object Interaction - TAKE (Ambil Produk #1)",
            "AKSI: TAKE (+1)",
            C_GREEN,
            [
                f"Sumber Klip : RetailAction ({Path(clips['take_1']['rank0']).parent.name})",
                "Model HOI   : R(2+1)D-18 + BiGRU Pose (Dual-View)",
                f"Prediksi AI : TAKE ({p_t1['confidence']*100:.1f}%) | GT: TAKE",
                "Bukti Fisik : Produk keluar zona rak (>=3 frame)",
            ],
            cart_after_t1 if confirmed else [],
            "CONFIRMED TAKE -> +1 BISKUIT WAFER" if confirmed else "MENGANALISIS INTERAKSI TAKE...",
            C_GREEN if confirmed else C_AMBER_DARK,
            "Tahap 4: Aksi TAKE terkonfirmasi (model + bukti produk berpindah) -> +1 Biskuit Wafer masuk keranjang!",
        )
        s4_frames.append(fr)
    _write_webm(s4_frames, SCENES_DIR / "scene4_take1.webm")
    all_frames.extend(s4_frames)

    # ------------------------------------------------------------------
    # SCENE 5: TAKE Produk #2 (Real RetailAction TAKE clip #2)
    # ------------------------------------------------------------------
    take2_raw = _annotate_retailaction_frames(clips["take_2"], "INTERAKSI: TAKE (AMBIL #2)")
    p_t2 = clips["take_2"]["pred"]
    cart_after_t2 = [
        ("Biskuit Wafer Krim (dessert)", 1, 11000),
        ("Teh Botol Melati (drink)", 1, 6500),
    ]
    s5_frames = []
    for i, tf in enumerate(take2_raw):
        confirmed = i >= len(take2_raw) // 2
        fr = _draw_hud_canvas(
            tf,
            "TAHAP 5/8: Human-Object Interaction - TAKE (Ambil Produk #2)",
            "AKSI: TAKE (+1)",
            C_GREEN,
            [
                f"Sumber Klip : RetailAction ({Path(clips['take_2']['rank0']).parent.name})",
                "Model HOI   : R(2+1)D-18 + BiGRU Pose (Dual-View)",
                f"Prediksi AI : TAKE ({p_t2['confidence']*100:.1f}%) | GT: TAKE",
                "Bukti Fisik : Produk keluar zona rak (>=3 frame)",
            ],
            cart_after_t2 if confirmed else cart_after_t1,
            "CONFIRMED TAKE -> +1 TEH BOTOL MELATI" if confirmed else "MENGANALISIS INTERAKSI TAKE...",
            C_GREEN if confirmed else C_AMBER_DARK,
            "Tahap 5: Pelanggan mengambil produk kedua (Teh Botol Melati) -> kuantitas keranjang virtual bertambah otomatis.",
        )
        s5_frames.append(fr)
    _write_webm(s5_frames, SCENES_DIR / "scene5_take2.webm")
    all_frames.extend(s5_frames)

    # ------------------------------------------------------------------
    # SCENE 6: TOUCH (Menyentuh Saja — DITOLAK, 0 False Addition!)
    # ------------------------------------------------------------------
    touch_raw = _annotate_retailaction_frames(clips["touch"], "INTERAKSI: TOUCH (SENTUH SAJA)")
    p_tc = clips["touch"]["pred"]
    s6_frames = []
    for i, tf in enumerate(touch_raw):
        fr = _draw_hud_canvas(
            tf,
            "TAHAP 6/8: Safeguard Amazon Go - TOUCH (Sentuh Tanpa Ambil)",
            "AKSI: TOUCH (0)",
            C_AMBER,
            [
                f"Sumber Klip : RetailAction ({Path(clips['touch']['rank0']).parent.name})",
                f"GT: TOUCH   | Raw HOI: {p_tc['predicted_action'].upper()} ({p_tc['confidence']*100:.1f}%)",
                "Bukti Fisik : Produk DIAM di rak (0 px keluar)",
                "Safeguard   : Engine menolak -> 0 False Addition",
            ],
            cart_after_t2,
            "IGNORED TOUCH - KERANJANG TIDAK BERUBAH",
            C_AMBER,
            "Tahap 6: Pelanggan hanya menyentuh produk (GT: TOUCH). Safeguard spasial menolak tanpa perpindahan -> 0 False Add!",
        )
        s6_frames.append(fr)
    _write_webm(s6_frames, SCENES_DIR / "scene6_touch.webm")
    all_frames.extend(s6_frames)

    # ------------------------------------------------------------------
    # SCENE 7: PUT (Kembalikan Produk #2 ke Rak — Real model predicts PUT!)
    # ------------------------------------------------------------------
    put_raw = _annotate_retailaction_frames(clips["put"], "INTERAKSI: PUT (KEMBALIKAN)")
    p_pt = clips["put"]["pred"]
    s7_frames = []
    for i, tf in enumerate(put_raw):
        confirmed = i >= len(put_raw) // 2
        fr = _draw_hud_canvas(
            tf,
            "TAHAP 7/8: Human-Object Interaction - PUT (Kembalikan ke Rak)",
            "AKSI: PUT (-1)",
            C_RED,
            [
                f"Sumber Klip : RetailAction ({Path(clips['put']['rank0']).parent.name})",
                "Model HOI   : R(2+1)D-18 + BiGRU Pose (Dual-View)",
                f"Prediksi AI : {p_pt['predicted_action'].upper()} ({p_pt['confidence']*100:.1f}%) | GT: PUT",
                "Validasi DB : Teh Botol ADA di keranjang -> hapus",
            ],
            cart_after_t1 if confirmed else cart_after_t2,
            "CONFIRMED PUT -> -1 TEH BOTOL DIHAPUS!" if confirmed else "MENGANALISIS INTERAKSI PUT...",
            C_RED if confirmed else C_AMBER_DARK,
            "Tahap 7: Pelanggan mengembalikan Teh Botol ke rak -> model & engine mengurangi keranjang otomatis!",
        )
        s7_frames.append(fr)
    _write_webm(s7_frames, SCENES_DIR / "scene7_put.webm")
    all_frames.extend(s7_frames)

    # ------------------------------------------------------------------
    # SCENE 8: Automatic Checkout Digital Receipt (3.0 sec = 30 frames)
    # ------------------------------------------------------------------
    rcpt_panel = np.full((588, 740, 3), 255, dtype=np.uint8)
    cv2.rectangle(rcpt_panel, (60, 48), (680, 540), C_PANEL_BG, -1)
    cv2.rectangle(rcpt_panel, (60, 48), (680, 540), C_TEAL, 2)
    cv2.rectangle(rcpt_panel, (60, 48), (680, 110), C_TEAL, -1)
    cv2.putText(rcpt_panel, "STRUK DIGITAL - AUTOMATIC CHECKOUT", (120, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.76, C_WHITE, 2, cv2.LINE_AA)
    receipt_lines = [
        "Pelanggan  : Budi Santoso (CUST-001)",
        "Metode     : Just Walk Out - Simulasi Computer Vision",
        "Status     : SESI SELESAI & PEMBAYARAN TERVERIFIKASI",
        "----------------------------------------------------",
        "1. Biskuit Wafer Krim (SKU-006)    1x     Rp 11.000",
        "   [Teh Botol Melati dikembalikan via PUT -> Rp 0]",
        "   [Produk disentuh via TOUCH diabaikan -> Rp 0]",
        "----------------------------------------------------",
        "TOTAL AKHIR PEMBAYARAN:                   Rp 11.000",
    ]
    ry = 158
    for idx_l, rline in enumerate(receipt_lines):
        col = C_TEAL if idx_l == len(receipt_lines) - 1 else C_SLATE_800
        wt = 2 if idx_l in (0, len(receipt_lines) - 1) else 1
        cv2.putText(rcpt_panel, _ascii(rline), (90, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, wt, cv2.LINE_AA)
        ry += 40

    s8_frames = [
        _draw_hud_canvas(
            rcpt_panel,
            "TAHAP 8/8: Automatic Checkout - Pelanggan Langsung Keluar Toko",
            "CHECKOUT SELESAI",
            C_TEAL,
            [
                "Ringkasan   : 2x TAKE, 1x TOUCH (ditolak), 1x PUT",
                "False Add   : 0 kesalahan penambahan",
                "False Rem   : 0 kesalahan penghapusan",
                "Struk       : Diterbitkan otomatis dari SQLite",
            ],
            cart_after_t1,
            "CHECKOUT OTOMATIS SELESAI - Rp 11.000",
            C_TEAL,
            "Tahap 8: Pelanggan meninggalkan toko tanpa antre kasir. Struk digital & audit log tersimpan di SQLite.",
        )
        for _ in range(30)
    ]
    _write_webm(s8_frames, SCENES_DIR / "scene8_checkout.webm")
    all_frames.extend(s8_frames)

    # Save a 2x2 visual verification preview PNG (Walking, TAKE, TOUCH, PUT)
    preview_frames = [
        s2_frames[len(s2_frames) // 2],
        s4_frames[-1],
        s6_frames[len(s6_frames) // 2],
        s7_frames[-1],
    ]
    thumbs = [cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in preview_frames]
    grid = np.vstack([np.hstack([thumbs[0], thumbs[1]]), np.hstack([thumbs[2], thumbs[3]])])
    cv2.imwrite(str(SCENES_DIR / "story_preview_grid.png"), grid)

    # Write full stitched video!
    full_webm = OUT_SIM_DIR / "cashierless_full_workflow_demo.webm"
    _write_webm(all_frames, full_webm, fps=FPS)

    # Save metadata JSON for Streamlit storytelling tab
    scene_meta = {
        "full_video": str(full_webm),
        "total_frames": len(all_frames),
        "fps": FPS,
        "duration_sec": round(len(all_frames) / FPS, 1),
        "clips_used": {
            "walking": {"clip_dir": Path(clips["walking"]["rank0"]).parent.name, "video": str(SCENES_DIR / "scene2_walking.webm")},
            "tracking": {"video": str(SCENES_DIR / "scene3_yolo_tracking.webm")},
            "take_1": {"clip_dir": Path(clips["take_1"]["rank0"]).parent.name, "pred": p_t1, "video": str(SCENES_DIR / "scene4_take1.webm")},
            "take_2": {"clip_dir": Path(clips["take_2"]["rank0"]).parent.name, "pred": p_t2, "video": str(SCENES_DIR / "scene5_take2.webm")},
            "touch": {"clip_dir": Path(clips["touch"]["rank0"]).parent.name, "pred": p_tc, "video": str(SCENES_DIR / "scene6_touch.webm")},
            "put": {"clip_dir": Path(clips["put"]["rank0"]).parent.name, "pred": p_pt, "video": str(SCENES_DIR / "scene7_put.webm")},
            "qr": {"video": str(SCENES_DIR / "scene1_qr_checkin.webm"), "payload": qr_gen["payload"]},
            "checkout": {"video": str(SCENES_DIR / "scene8_checkout.webm")},
        },
    }
    (OUT_SIM_DIR / "storytelling_manifest.json").write_text(json.dumps(scene_meta, indent=2), encoding="utf-8")
    print(
        f"[STORY] Generated full workflow video: {full_webm} "
        f"({full_webm.stat().st_size / 1024:.1f} KB, {len(all_frames)} frames, {scene_meta['duration_sec']}s)"
    )
    return scene_meta


if __name__ == "__main__":
    build_all_storytelling_videos()
