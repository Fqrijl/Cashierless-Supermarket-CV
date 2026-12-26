"""Standardized Cashierless Supermarket Simulation Scenarios (Scenarios 1-6).

Each scenario executes end-to-end through the real `StoreDatabase`,
`QRSessionManager`, `CustomerProductAssociator`, `EventConfirmationEngine`,
and `evaluate_cart_predictions` pipeline without fabricated metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from src.simulation.cart_engine import (
    BBox,
    CustomerDetection,
    CustomerProductAssociator,
    EventConfirmationEngine,
    InteractionObservation,
    ProductDetection,
    evaluate_cart_predictions,
)
from src.simulation.database import StoreDatabase
from src.simulation.qr_session import QRSessionManager
from src.utils.config import SIMULATION_CONFIG


SHELF_ROI: BBox = (40.0, 40.0, 600.0, 200.0)


@dataclass(frozen=True)
class ScenarioMeta:
    scenario_id: int
    code: str
    title: str
    description: str
    expected_behavior: str


SCENARIO_CATALOG: list[ScenarioMeta] = [
    ScenarioMeta(
        scenario_id=1,
        code="scenario_1_single_take",
        title="Skenario 1: Single Customer — Ambil 1 Produk (Take Single)",
        description=(
            "Pelanggan CUST-001 melakukan check-in QR lalu mengambil 1 botol "
            "Teh Botol Melati (SKU-007) dari rak pendingin menuju keranjang."
        ),
        expected_behavior=(
            "Interaksi TAKE terkonfirmasi setelah stabilitas temporal & perpindahan "
            "keluar rak -> +1 SKU-007 dan struk otomatis Rp 6.500."
        ),
    ),
    ScenarioMeta(
        scenario_id=2,
        code="scenario_2_multi_take",
        title="Skenario 2: Single Customer — Ambil Beberapa Produk (Multi-Item)",
        description=(
            "Pelanggan CUST-002 mengambil 4 unit dari 3 kategori RPC berbeda: "
            "2x Indomie Mi Goreng (SKU-005), 1x Teh Botol (SKU-007), dan "
            "1x SilverQueen Cokelat (SKU-011)."
        ),
        expected_behavior=(
            "Seluruh 4 unit tercatat akurat tanpa duplikasi antar frame -> "
            "3 SKU (4 unit) dengan total Rp 32.000."
        ),
    ),
    ScenarioMeta(
        scenario_id=3,
        code="scenario_3_touch_only",
        title="Skenario 3: Single Customer — Sentuh Saja Tanpa Membeli (Touch Only)",
        description=(
            "Pelanggan CUST-003 hanya menyentuh/memeriksa Chitato (SKU-001) dan "
            "Permen Buah (SKU-013), disertai noise prediksi TAKE saat produk "
            "tetap diam di rak."
        ),
        expected_behavior=(
            "Semua TOUCH ditolak (ignored_touch) dan TAKE tanpa perpindahan rak "
            "ditolak -> keranjang tetap kosong (Rp 0), false_additions = 0."
        ),
    ),
    ScenarioMeta(
        scenario_id=4,
        code="scenario_4_take_and_put",
        title="Skenario 4: Single Customer — Ambil Lalu Kembalikan (Take & Put Back)",
        description=(
            "Pelanggan CUST-004 mengambil Susu UHT (SKU-009) dan Tisu Wajah (SKU-016), "
            "kemudian mengembalikan Tisu Wajah ke rak (PUT), serta memicu sinyal PUT "
            "pada Permen Karet (SKU-012) yang tidak pernah diambil."
        ),
        expected_behavior=(
            "SKU-016 dihapus dari keranjang via PUT valid, PUT SKU-012 ditolak "
            "(rejected_not_in_cart) -> keranjang akhir hanya 1x SKU-009 (Rp 7.500)."
        ),
    ),
    ScenarioMeta(
        scenario_id=5,
        code="scenario_5_multi_customer",
        title="Skenario 5: Multi-Customer Belanja Bersamaan",
        description=(
            "Pelanggan CUST-001 dan CUST-002 check-in bersamaan di area rak berbeda. "
            "CUST-001 mengambil Teh Botol (SKU-007) & Chitato (SKU-001), sedangkan "
            "CUST-002 mengambil Kopi Instan (SKU-004) dan menyentuh Cokelat (SKU-011)."
        ),
        expected_behavior=(
            "Asosiasi tangan-produk memisahkan keranjang kedua pelanggan dengan "
            "tepat (association_success_rate = 100%) dan menerbitkan 2 struk terpisah."
        ),
    ),
    ScenarioMeta(
        scenario_id=6,
        code="scenario_6_occlusion_noise",
        title="Skenario 6: Stress Test Oklusi, Noise Deteksi & Gerakan Cepat",
        description=(
            "Pelanggan CUST-005 menghadapi frame glitch 1-frame, deteksi ber-confidence "
            "rendah (<0.60), pengambilan Sarden Kaleng (SKU-010) yang langsung teroklusi "
            "di dalam tas, serta pengambilan cepat Kecap Manis (SKU-014) dengan frame trailing."
        ),
        expected_behavior=(
            "Noise & frame cooldown tersaring, produk teroklusi terdeteksi lewat "
            "persistensi menghilang dari rak -> 2 SKU valid (Rp 33.500), 0 false additions."
        ),
    ),
]


def _make_box(cx: float, cy: float, w: float, h: float) -> BBox:
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def _build_engine(
    db: StoreDatabase,
    engine_params: Optional[dict[str, Any]] = None,
) -> tuple[CustomerProductAssociator, EventConfirmationEngine]:
    params = {**SIMULATION_CONFIG, **(engine_params or {})}
    associator = CustomerProductAssociator(
        max_distance_px=float(params["max_association_distance_px"]),
        min_iou=float(params["min_iou_association"]),
        ambiguity_margin_px=float(params["ambiguity_margin_px"]),
    )
    engine = EventConfirmationEngine(
        db=db,
        associator=associator,
        min_confirm_frames=int(params["min_confirm_frames"]),
        window_size=int(params["window_size"]),
        min_confidence=float(params["min_confidence"]),
        cooldown_frames=int(params["cooldown_frames"]),
        shelf_exit_displacement_px=float(params["shelf_exit_displacement_px"]),
        product_disappear_frames=int(params["product_disappear_frames"]),
    )
    return associator, engine


def _check_in_customers(
    qr_mgr: QRSessionManager,
    associator: CustomerProductAssociator,
    customer_tracks: list[tuple[str, int]],
) -> dict[str, dict[str, Any]]:
    sessions_by_cust: dict[str, dict[str, Any]] = {}
    for cust_id, track_id in customer_tracks:
        cust = qr_mgr.db.get_customer(cust_id)
        assert cust is not None, f"Customer {cust_id} tidak ditemukan."
        payload = qr_mgr.build_payload(cust["customer_id"], cust["qr_token"])
        res = qr_mgr.check_in_by_payload(payload, reuse_active=False)
        assert res["ok"] and res["session"] is not None, res["message"]
        session = res["session"]
        associator.register_track(track_id, cust_id, session["session_id"])
        sessions_by_cust[cust_id] = {
            "customer": cust,
            "session": session,
            "track_id": track_id,
        }
    return sessions_by_cust


def _build_scenario_observations(
    scenario_id: int,
    sessions_by_cust: dict[str, dict[str, Any]],
) -> tuple[list[InteractionObservation], list[dict[str, Any]]]:
    """Construct frame-by-frame observations and ground-truth events for Scenarios 1-6."""
    obs_list: list[InteractionObservation] = []
    gt_events: list[dict[str, Any]] = []

    def _cust(cid: str, cx: float, cy: float, hx: float, hy: float) -> CustomerDetection:
        info = sessions_by_cust[cid]
        return CustomerDetection(
            track_id=info["track_id"],
            bbox=_make_box(cx, cy, 90.0, 140.0),
            hand_point=(hx, hy),
            customer_id=cid,
            session_id=info["session"]["session_id"],
        )

    def _prod(
        tid: int,
        sku: str,
        cat: str,
        px: float,
        py: float,
        in_shelf: bool = True,
    ) -> ProductDetection:
        return ProductDetection(
            track_id=tid,
            sku_id=sku,
            meta_category=cat,
            bbox=_make_box(px, py, 44.0, 56.0),
            in_shelf_zone=in_shelf,
        )

    # ------------------------------------------------------------------
    # Scenario 1: Single Customer — Take Single Product
    # ------------------------------------------------------------------
    if scenario_id == 1:
        gt_events = [{"customer_id": "CUST-001", "sku_id": "SKU-007", "action": "take"}]
        trajectory = [
            (1, "no_action", 0.92, (160, 290), (160, 220), (150, 120), True),
            (2, "take", 0.81, (158, 270), (154, 145), (152, 132), True),
            (3, "take", 0.86, (156, 265), (156, 175), (155, 168), True),
            (4, "take", 0.91, (158, 275), (160, 225), (159, 222), False),
            (5, "take", 0.89, (162, 285), (165, 250), (164, 248), False),
        ]
        for frame_idx, act, conf, c_pos, h_pos, p_pos, in_shelf in trajectory:
            obs_list.append(
                InteractionObservation(
                    frame_idx=frame_idx,
                    raw_action=act,
                    confidence=conf,
                    customers=[_cust("CUST-001", c_pos[0], c_pos[1], h_pos[0], h_pos[1])],
                    products=[_prod(201, "SKU-007", "drink", p_pos[0], p_pos[1], in_shelf)],
                    shelf_roi=SHELF_ROI,
                )
            )

    # ------------------------------------------------------------------
    # Scenario 2: Single Customer — Take Multiple Products (3 SKUs, 4 units)
    # ------------------------------------------------------------------
    elif scenario_id == 2:
        gt_events = [
            {"customer_id": "CUST-002", "sku_id": "SKU-005", "action": "take"},
            {"customer_id": "CUST-002", "sku_id": "SKU-005", "action": "take"},
            {"customer_id": "CUST-002", "sku_id": "SKU-007", "action": "take"},
            {"customer_id": "CUST-002", "sku_id": "SKU-011", "action": "take"},
        ]
        takes_spec = [
            (1, 202, "SKU-005", "instant_noodles", 140.0),
            (18, 203, "SKU-005", "instant_noodles", 165.0),
            (34, 204, "SKU-007", "drink", 310.0),
            (50, 205, "SKU-011", "chocolate", 470.0),
        ]
        for start_f, ptid, sku, cat, x_pos in takes_spec:
            steps = [
                (0, 0.80, 125.0, 138.0, True),
                (1, 0.86, 162.0, 168.0, True),
                (2, 0.92, 224.0, 228.0, False),
                (3, 0.89, 252.0, 256.0, False),
            ]
            for offset, conf, py, hy, in_shelf in steps:
                obs_list.append(
                    InteractionObservation(
                        frame_idx=start_f + offset,
                        raw_action="take",
                        confidence=conf,
                        customers=[_cust("CUST-002", x_pos, 290.0, x_pos, hy)],
                        products=[_prod(ptid, sku, cat, x_pos, py, in_shelf)],
                        shelf_roi=SHELF_ROI,
                    )
                )

    # ------------------------------------------------------------------
    # Scenario 3: Single Customer — Touch Only (No Purchase + Noisy Take)
    # ------------------------------------------------------------------
    elif scenario_id == 3:
        gt_events = [
            {"customer_id": "CUST-003", "sku_id": "SKU-001", "action": "touch"},
            {"customer_id": "CUST-003", "sku_id": "SKU-013", "action": "touch"},
        ]
        # 1) Pure TOUCH sequence on SKU-001 (Chitato)
        for f_idx, conf in [(1, 0.86), (2, 0.90), (3, 0.88), (4, 0.84)]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=f_idx,
                    raw_action="touch",
                    confidence=conf,
                    customers=[_cust("CUST-003", 170.0, 280.0, 168.0, 132.0)],
                    products=[_prod(206, "SKU-001", "puffed_food", 165.0, 122.0, True)],
                    shelf_roi=SHELF_ROI,
                )
            )
        # 2) TOUCH sequence on SKU-013 (Permen) + 3 noisy TAKE predictions with stationary item
        for f_idx, act, conf, dy in [
            (10, "touch", 0.85, 0.0),
            (11, "touch", 0.87, 1.0),
            (12, "touch", 0.83, 0.0),
            (13, "take", 0.74, 3.0),
            (14, "take", 0.72, 4.0),
            (15, "take", 0.71, 2.0),
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=f_idx,
                    raw_action=act,
                    confidence=conf,
                    customers=[_cust("CUST-003", 390.0, 280.0, 392.0, 135.0)],
                    products=[_prod(207, "SKU-013", "candy", 390.0, 120.0 + dy, True)],
                    shelf_roi=SHELF_ROI,
                )
            )

    # ------------------------------------------------------------------
    # Scenario 4: Single Customer — Take then Put Back (Cancellation)
    # ------------------------------------------------------------------
    elif scenario_id == 4:
        gt_events = [
            {"customer_id": "CUST-004", "sku_id": "SKU-009", "action": "take"},
            {"customer_id": "CUST-004", "sku_id": "SKU-016", "action": "take"},
            {"customer_id": "CUST-004", "sku_id": "SKU-016", "action": "put"},
        ]
        # Take SKU-009 (Susu UHT)
        for offset, conf, py, hy, in_shelf in [
            (0, 0.84, 125.0, 140.0, True),
            (1, 0.88, 165.0, 172.0, True),
            (2, 0.92, 225.0, 232.0, False),
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=1 + offset,
                    raw_action="take",
                    confidence=conf,
                    customers=[_cust("CUST-004", 180.0, 290.0, 180.0, hy)],
                    products=[_prod(208, "SKU-009", "milk", 180.0, py, in_shelf)],
                    shelf_roi=SHELF_ROI,
                )
            )
        # Take SKU-016 (Tisu Wajah)
        for offset, conf, py, hy, in_shelf in [
            (0, 0.82, 122.0, 138.0, True),
            (1, 0.87, 168.0, 174.0, True),
            (2, 0.90, 228.0, 235.0, False),
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=16 + offset,
                    raw_action="take",
                    confidence=conf,
                    customers=[_cust("CUST-004", 350.0, 290.0, 350.0, hy)],
                    products=[_prod(209, "SKU-016", "tissue", 350.0, py, in_shelf)],
                    shelf_roi=SHELF_ROI,
                )
            )
        # Put back SKU-016 (returns from hand to shelf ROI)
        for offset, conf, py, hy, in_shelf in [
            (0, 0.83, 215.0, 218.0, False),
            (1, 0.88, 160.0, 166.0, True),
            (2, 0.91, 124.0, 132.0, True),
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=32 + offset,
                    raw_action="put",
                    confidence=conf,
                    customers=[_cust("CUST-004", 350.0, 285.0, 350.0, hy)],
                    products=[_prod(209, "SKU-016", "tissue", 350.0, py, in_shelf)],
                    shelf_roi=SHELF_ROI,
                    product_returned_to_shelf=in_shelf,
                )
            )
        # Spurious PUT on SKU-012 (Permen Karet) NOT in cart -> must be rejected!
        for offset, conf in [(0, 0.78), (1, 0.80), (2, 0.82)]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=48 + offset,
                    raw_action="put",
                    confidence=conf,
                    customers=[_cust("CUST-004", 495.0, 285.0, 495.0, 145.0)],
                    products=[_prod(210, "SKU-012", "gum", 495.0, 128.0, True)],
                    shelf_roi=SHELF_ROI,
                    product_returned_to_shelf=True,
                )
            )

    # ------------------------------------------------------------------
    # Scenario 5: Multi-Customer Simultaneous Shopping
    # ------------------------------------------------------------------
    elif scenario_id == 5:
        gt_events = [
            {"customer_id": "CUST-001", "sku_id": "SKU-007", "action": "take"},
            {"customer_id": "CUST-002", "sku_id": "SKU-004", "action": "take"},
            {"customer_id": "CUST-001", "sku_id": "SKU-001", "action": "take"},
            {"customer_id": "CUST-002", "sku_id": "SKU-011", "action": "touch"},
        ]
        # Notice: customer_track_id is intentionally omitted (None) so
        # CustomerProductAssociator MUST resolve ownership via spatial hand proximity!
        # Step A: CUST-001 (left, x=150) takes SKU-007 while CUST-002 stands at right (x=470)
        for offset, conf, py, hy, in_shelf in [
            (0, 0.82, 122.0, 138.0, True),
            (1, 0.88, 168.0, 174.0, True),
            (2, 0.93, 226.0, 232.0, False),
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=1 + offset,
                    raw_action="take",
                    confidence=conf,
                    product_track_id=211,
                    customers=[
                        _cust("CUST-001", 150.0, 290.0, 152.0, hy),
                        _cust("CUST-002", 470.0, 300.0, 470.0, 240.0),
                    ],
                    products=[
                        _prod(211, "SKU-007", "drink", 150.0, py, in_shelf),
                        _prod(212, "SKU-004", "instant_drink", 468.0, 122.0, True),
                    ],
                    shelf_roi=SHELF_ROI,
                )
            )

        # Step B: CUST-002 (right, x=470) takes SKU-004 while CUST-001 moves to x=220
        for offset, conf, py, hy, in_shelf in [
            (0, 0.83, 124.0, 140.0, True),
            (1, 0.89, 170.0, 176.0, True),
            (2, 0.91, 228.0, 234.0, False),
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=12 + offset,
                    raw_action="take",
                    confidence=conf,
                    product_track_id=212,
                    customers=[
                        _cust("CUST-001", 220.0, 295.0, 220.0, 245.0),
                        _cust("CUST-002", 470.0, 290.0, 468.0, hy),
                    ],
                    products=[
                        _prod(212, "SKU-004", "instant_drink", 468.0, py, in_shelf),
                        _prod(213, "SKU-001", "puffed_food", 220.0, 122.0, True),
                    ],
                    shelf_roi=SHELF_ROI,
                )
            )

        # Step C: CUST-001 (x=220) takes SKU-001 while CUST-002 browses near x=520
        for offset, conf, py, hy, in_shelf in [
            (0, 0.85, 125.0, 140.0, True),
            (1, 0.88, 172.0, 178.0, True),
            (2, 0.92, 230.0, 236.0, False),
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=24 + offset,
                    raw_action="take",
                    confidence=conf,
                    product_track_id=213,
                    customers=[
                        _cust("CUST-001", 220.0, 290.0, 220.0, hy),
                        _cust("CUST-002", 520.0, 295.0, 520.0, 220.0),
                    ],
                    products=[
                        _prod(213, "SKU-001", "puffed_food", 220.0, py, in_shelf),
                        _prod(214, "SKU-011", "chocolate", 522.0, 122.0, True),
                    ],
                    shelf_roi=SHELF_ROI,
                )
            )

        # Step D: CUST-002 (x=520) only TOUCHES SKU-011 (chocolate)
        for offset, conf in [(0, 0.87), (1, 0.90), (2, 0.88)]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=34 + offset,
                    raw_action="touch",
                    confidence=conf,
                    product_track_id=214,
                    customers=[
                        _cust("CUST-001", 220.0, 310.0, 220.0, 265.0),
                        _cust("CUST-002", 520.0, 285.0, 522.0, 134.0),
                    ],
                    products=[
                        _prod(214, "SKU-011", "chocolate", 522.0, 122.0, True),
                    ],
                    shelf_roi=SHELF_ROI,
                )
            )

    # ------------------------------------------------------------------
    # Scenario 6: Occlusion, Noisy Detection & Rapid Motion Stress Test
    # ------------------------------------------------------------------
    elif scenario_id == 6:
        gt_events = [
            {"customer_id": "CUST-005", "sku_id": "SKU-010", "action": "take"},
            {"customer_id": "CUST-005", "sku_id": "SKU-014", "action": "take"},
        ]
        # 1) Single-frame high-confidence glitch on SKU-017 -> must remain pending (not added)
        obs_list.append(
            InteractionObservation(
                frame_idx=1,
                raw_action="take",
                confidence=0.88,
                customers=[_cust("CUST-005", 130.0, 280.0, 132.0, 145.0)],
                products=[_prod(217, "SKU-017", "stationery", 130.0, 122.0, True)],
                shelf_roi=SHELF_ROI,
            )
        )
        # 2) Low-confidence noisy burst (<0.60) on SKU-017 -> rejected_low_confidence
        for f_idx, conf in [(4, 0.44), (5, 0.49), (6, 0.41)]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=f_idx,
                    raw_action="take",
                    confidence=conf,
                    customers=[_cust("CUST-005", 130.0, 280.0, 132.0, 145.0)],
                    products=[_prod(217, "SKU-017", "stationery", 130.0, 124.0, True)],
                    shelf_roi=SHELF_ROI,
                )
            )
        # 3) Valid TAKE under occlusion: SKU-010 seen on shelf at frames 15-16, then
        # occluded/disappears from shelf detections during frames 17-19 while HOI = take!
        for f_idx in (15, 16):
            obs_list.append(
                InteractionObservation(
                    frame_idx=f_idx,
                    raw_action="no_action",
                    confidence=0.90,
                    customers=[_cust("CUST-005", 280.0, 290.0, 280.0, 170.0)],
                    products=[_prod(215, "SKU-010", "canned_food", 280.0, 125.0, True)],
                    shelf_roi=SHELF_ROI,
                )
            )
        for f_idx, conf in [(17, 0.83), (18, 0.87), (19, 0.91)]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=f_idx,
                    raw_action="take",
                    confidence=conf,
                    customer_track_id=105,
                    product_track_id=215,
                    sku_id="SKU-010",
                    meta_category="canned_food",
                    customers=[_cust("CUST-005", 280.0, 285.0, 280.0, 200.0)],
                    products=[],  # Occluded inside shopping bag!
                    shelf_roi=SHELF_ROI,
                )
            )
        # 4) Valid rapid-motion TAKE on SKU-014 + trailing frames blocked by cooldown
        for f_idx, conf, py, hy, in_shelf in [
            (32, 0.84, 126.0, 140.0, True),
            (33, 0.88, 175.0, 180.0, True),
            (34, 0.92, 232.0, 236.0, False),
            (35, 0.90, 255.0, 258.0, False),  # trailing -> rejected_cooldown
            (36, 0.87, 268.0, 270.0, False),  # trailing -> rejected_cooldown
        ]:
            obs_list.append(
                InteractionObservation(
                    frame_idx=f_idx,
                    raw_action="take",
                    confidence=conf,
                    customers=[_cust("CUST-005", 455.0, 290.0, 455.0, hy)],
                    products=[_prod(216, "SKU-014", "seasoner", 455.0, py, in_shelf)],
                    shelf_roi=SHELF_ROI,
                )
            )
    else:
        raise ValueError(f"Scenario ID tidak dikenal: {scenario_id} (harus 1..6).")

    return obs_list, gt_events


def run_scenario(
    scenario_id: int,
    engine_params: Optional[dict[str, Any]] = None,
    db: Optional[StoreDatabase] = None,
) -> dict[str, Any]:
    """Execute one standardized scenario (1..6) and return full carts, logs, receipts, and metrics."""
    meta = next((s for s in SCENARIO_CATALOG if s.scenario_id == scenario_id), None)
    if meta is None:
        raise ValueError(f"Scenario ID tidak valid: {scenario_id} (harus 1..6).")

    owns_db = db is None
    sim_db = db if db is not None else StoreDatabase(":memory:", auto_init=True, auto_seed=True)
    try:
        qr_mgr = QRSessionManager(sim_db)
        associator, engine = _build_engine(sim_db, engine_params)

        scenario_customers: dict[int, list[tuple[str, int]]] = {
            1: [("CUST-001", 101)],
            2: [("CUST-002", 102)],
            3: [("CUST-003", 103)],
            4: [("CUST-004", 104)],
            5: [("CUST-001", 101), ("CUST-002", 102)],
            6: [("CUST-005", 105)],
        }
        sessions_by_cust = _check_in_customers(
            qr_mgr, associator, scenario_customers[scenario_id]
        )

        observations, gt_events = _build_scenario_observations(
            scenario_id, sessions_by_cust
        )
        decisions = engine.process_sequence(observations)

        # Collect predicted virtual carts & checkout receipts
        predicted_cart: dict[str, dict[str, int]] = {}
        receipts: list[dict[str, Any]] = []
        session_summaries: list[dict[str, Any]] = []

        for cust_id, info in sessions_by_cust.items():
            sid = info["session"]["session_id"]
            cart_dict = sim_db.get_cart_dict(sid)
            if cart_dict:
                predicted_cart[cust_id] = cart_dict
            receipt = qr_mgr.checkout_session(sid)
            receipts.append(receipt)
            session_summaries.append(
                {
                    "customer_id": cust_id,
                    "customer_name": info["customer"]["name"],
                    "track_id": info["track_id"],
                    "session_id": sid,
                    "cart": cart_dict,
                    "total_amount_idr": receipt["total_amount_idr"],
                    "total_items": receipt["total_items"],
                }
            )

        metrics = evaluate_cart_predictions(
            ground_truth_events=gt_events,
            predicted_cart=predicted_cart,
            predicted_events=decisions,
        )

        # Build compact frame snapshots for 2D layout visualization in Streamlit
        frames_preview = [
            {
                "frame_idx": obs.frame_idx,
                "raw_action": obs.raw_action,
                "confidence": obs.confidence,
                "customers": [
                    {
                        "customer_id": c.customer_id,
                        "track_id": c.track_id,
                        "bbox": c.bbox,
                        "hand_point": c.hand_point,
                    }
                    for c in obs.customers
                ],
                "products": [
                    {
                        "sku_id": p.sku_id,
                        "meta_category": p.meta_category,
                        "track_id": p.track_id,
                        "bbox": p.bbox,
                        "in_shelf_zone": p.in_shelf_zone,
                    }
                    for p in obs.products
                ],
            }
            for obs in observations
        ]

        return {
            "scenario_id": meta.scenario_id,
            "code": meta.code,
            "title": meta.title,
            "description": meta.description,
            "expected_behavior": meta.expected_behavior,
            "shelf_roi": SHELF_ROI,
            "sessions": session_summaries,
            "ground_truth_events": gt_events,
            "decisions": [d.to_dict() for d in decisions],
            "receipts": receipts,
            "metrics": metrics,
            "frames": frames_preview,
        }
    finally:
        if owns_db:
            sim_db.close()


def run_all_scenarios(
    engine_params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run all 6 scenarios and compute aggregate evaluation metrics."""
    results = [run_scenario(meta.scenario_id, engine_params=engine_params) for meta in SCENARIO_CATALOG]

    mean_item_acc = sum(r["metrics"]["item_accuracy"] for r in results) / len(results)
    mean_assoc = sum(r["metrics"]["association_success_rate"] for r in results) / len(results)
    total_false_add = sum(r["metrics"]["false_additions"] for r in results)
    total_false_rem = sum(r["metrics"]["false_removals"] for r in results)
    exact_matches = sum(1 for r in results if r["metrics"]["exact_cart_match"])

    return {
        "summary": {
            "total_scenarios": len(results),
            "exact_cart_matches": exact_matches,
            "mean_item_accuracy": round(mean_item_acc, 4),
            "mean_association_success_rate": round(mean_assoc, 4),
            "total_false_additions": total_false_add,
            "total_false_removals": total_false_rem,
        },
        "scenarios": results,
    }
