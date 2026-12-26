"""Amazon Go-style Customer-Product Association & Event Confirmation Engine.

Implements multi-evidence virtual shopping cart logic:
1. `CustomerProductAssociator`: links tracked customer bounding boxes / hand
   keypoints to tracked product bounding boxes via Euclidean distance + IoU
   proximity + active QR session binding, including multi-customer conflict
   resolution.
2. `EventConfirmationEngine`: confirms `TAKE` and `PUT` events through a
   sliding temporal buffer, confidence gating, cooldown anti-duplication,
   spatial/persistence verification, virtual-cart state validation, and
   explicit `TOUCH` rejection (so touching an item NEVER modifies the cart).
3. `evaluate_cart_predictions`: computes exact simulation evaluation metrics
   (`item_accuracy`, `false_additions`, `false_removals`,
   `association_success_rate`).
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from src.simulation.database import StoreDatabase
from src.utils.config import META_CATEGORY_DEFAULT_SKU, SIMULATION_CONFIG


BBox = tuple[float, float, float, float]
Point2D = tuple[float, float]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class CustomerDetection:
    """Tracked customer bounding box and optional hand/wrist keypoint `(x, y)`."""

    track_id: int
    bbox: BBox
    hand_point: Optional[Point2D] = None
    customer_id: Optional[str] = None
    session_id: Optional[str] = None
    confidence: float = 1.0


@dataclass
class ProductDetection:
    """Tracked shelf/checkout product bounding box and catalog identity."""

    track_id: int
    sku_id: str
    meta_category: str
    bbox: BBox
    confidence: float = 1.0
    in_shelf_zone: bool = True
    shelf_zone: Optional[str] = None


@dataclass
class InteractionObservation:
    """Single frame observation fed into `EventConfirmationEngine`."""

    frame_idx: int
    raw_action: str
    confidence: float
    customer_track_id: Optional[int] = None
    product_track_id: Optional[int] = None
    sku_id: Optional[str] = None
    meta_category: Optional[str] = None
    action_probs: Optional[dict[str, float]] = None
    customers: list[CustomerDetection] = field(default_factory=list)
    products: list[ProductDetection] = field(default_factory=list)
    shelf_roi: Optional[BBox] = None
    product_removed_from_shelf: Optional[bool] = None
    product_entered_hand_zone: Optional[bool] = None
    product_returned_to_shelf: Optional[bool] = None


@dataclass
class AssociationResult:
    """Result of linking a tracked customer (active session) to a tracked product."""

    associated: bool
    customer_track_id: Optional[int] = None
    customer_id: Optional[str] = None
    session_id: Optional[str] = None
    product_track_id: Optional[int] = None
    sku_id: Optional[str] = None
    meta_category: Optional[str] = None
    distance_px: float = float("inf")
    iou: float = 0.0
    score: float = 0.0
    ambiguous: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not math.isfinite(data["distance_px"]):
            data["distance_px"] = None
        return data


@dataclass
class ConfirmationDecision:
    """Structured output of `EventConfirmationEngine.process_observation`."""

    frame_idx: int
    session_id: Optional[str]
    customer_id: Optional[str]
    customer_track_id: Optional[int]
    product_track_id: Optional[int]
    sku_id: Optional[str]
    raw_action: str
    confidence: float
    confirmed_action: str
    cart_modified: bool
    cart_delta: int
    reason: str
    association: Optional[AssociationResult] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "session_id": self.session_id,
            "customer_id": self.customer_id,
            "customer_track_id": self.customer_track_id,
            "product_track_id": self.product_track_id,
            "sku_id": self.sku_id,
            "raw_action": self.raw_action,
            "confidence": round(float(self.confidence), 4),
            "confirmed_action": self.confirmed_action,
            "cart_modified": self.cart_modified,
            "cart_delta": self.cart_delta,
            "reason": self.reason,
            "association": self.association.to_dict() if self.association else None,
        }


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------
def bbox_center(box: BBox) -> Point2D:
    x1, y1, x2, y2 = box
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def euclidean_distance(pt_a: Point2D, pt_b: Point2D) -> float:
    return math.hypot(pt_a[0] - pt_b[0], pt_a[1] - pt_b[1])


def point_to_bbox_distance(point: Point2D, box: BBox) -> float:
    """Shortest Euclidean distance from a 2D point to a bbox (0.0 if inside)."""
    px, py = point
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def point_inside_bbox(point: Point2D, box: BBox) -> bool:
    px, py = point
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Intersection-over-Union between two `(x1, y1, x2, y2)` bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


# ---------------------------------------------------------------------------
# Customer-Product Associator
# ---------------------------------------------------------------------------
class CustomerProductAssociator:
    """Associates tracked customers (active QR sessions) with tracked products.

    Uses nearest hand-to-product Euclidean distance combined with bounding-box
    IoU proximity and multi-customer ambiguity thresholding.
    """

    def __init__(
        self,
        max_distance_px: float = float(SIMULATION_CONFIG["max_association_distance_px"]),
        min_iou: float = float(SIMULATION_CONFIG["min_iou_association"]),
        ambiguity_margin_px: float = float(SIMULATION_CONFIG["ambiguity_margin_px"]),
    ) -> None:
        self.max_distance_px = float(max_distance_px)
        self.min_iou = float(min_iou)
        self.ambiguity_margin_px = float(ambiguity_margin_px)
        # customer_track_id -> {"customer_id": ..., "session_id": ...}
        self._track_sessions: dict[int, dict[str, str]] = {}

    def register_track(
        self,
        customer_track_id: int,
        customer_id: str,
        session_id: str,
    ) -> None:
        """Bind a tracker ID to a checked-in customer session."""
        self._track_sessions[int(customer_track_id)] = {
            "customer_id": customer_id,
            "session_id": session_id,
        }

    def unregister_track(self, customer_track_id: int) -> None:
        self._track_sessions.pop(int(customer_track_id), None)

    def clear_tracks(self) -> None:
        self._track_sessions.clear()

    def get_session_for_track(
        self, customer_track_id: Optional[int]
    ) -> Optional[dict[str, str]]:
        if customer_track_id is None:
            return None
        return self._track_sessions.get(int(customer_track_id))

    def _resolve_customer_identity(
        self, det: CustomerDetection
    ) -> tuple[Optional[str], Optional[str]]:
        if det.session_id and det.customer_id:
            return det.customer_id, det.session_id
        mapped = self._track_sessions.get(int(det.track_id))
        if mapped:
            return (
                det.customer_id or mapped["customer_id"],
                det.session_id or mapped["session_id"],
            )
        return det.customer_id, det.session_id

    def _score_pair(
        self,
        customer: CustomerDetection,
        product: ProductDetection,
    ) -> tuple[bool, float, float, float]:
        hand_pt = customer.hand_point or bbox_center(customer.bbox)
        prod_center = bbox_center(product.bbox)
        dist = euclidean_distance(hand_pt, prod_center)
        edge_dist = point_to_bbox_distance(hand_pt, product.bbox)
        iou = compute_iou(customer.bbox, product.bbox)

        within_proximity = (
            dist <= self.max_distance_px
            or edge_dist <= self.max_distance_px * 0.6
            or iou >= self.min_iou
        )
        dist_score = max(0.0, 1.0 - (dist / max(self.max_distance_px, 1.0)))
        edge_bonus = 0.25 if edge_dist <= 12.0 else 0.0
        score = dist_score + 0.65 * iou + edge_bonus
        return within_proximity, dist, iou, score

    def associate(
        self,
        customers: list[CustomerDetection],
        products: list[ProductDetection],
        target_customer_track_id: Optional[int] = None,
        target_product_track_id: Optional[int] = None,
        fallback_sku_id: Optional[str] = None,
        fallback_meta_category: Optional[str] = None,
    ) -> AssociationResult:
        """Link an interaction to the most probable active customer and product."""
        # Case A: Clip-level / direct track association when bounding boxes are absent
        if not customers or not products:
            mapped = self.get_session_for_track(target_customer_track_id)
            if mapped is None and customers:
                for cust in customers:
                    if (
                        target_customer_track_id is None
                        or cust.track_id == target_customer_track_id
                    ):
                        cid, sid = self._resolve_customer_identity(cust)
                        if sid:
                            mapped = {"customer_id": cid or "", "session_id": sid}
                            target_customer_track_id = cust.track_id
                            break

            sku = fallback_sku_id
            meta = fallback_meta_category
            prod_tid = target_product_track_id
            if products:
                chosen_prod = next(
                    (
                        p
                        for p in products
                        if target_product_track_id is not None
                        and p.track_id == target_product_track_id
                    ),
                    products[0],
                )
                sku = sku or chosen_prod.sku_id
                meta = meta or chosen_prod.meta_category
                prod_tid = chosen_prod.track_id
            elif sku is None and meta:
                sku = META_CATEGORY_DEFAULT_SKU.get(meta)

            if mapped and mapped.get("session_id") and sku:
                return AssociationResult(
                    associated=True,
                    customer_track_id=target_customer_track_id,
                    customer_id=mapped.get("customer_id"),
                    session_id=mapped.get("session_id"),
                    product_track_id=prod_tid,
                    sku_id=sku,
                    meta_category=meta,
                    distance_px=0.0,
                    iou=0.0,
                    score=1.0,
                    ambiguous=False,
                    reason="Asosiasi langsung berbasis sesi aktif & ID produk.",
                )
            return AssociationResult(
                associated=False,
                customer_track_id=target_customer_track_id,
                product_track_id=prod_tid,
                sku_id=sku,
                meta_category=meta,
                reason="Tidak ditemukan pasangan sesi pelanggan aktif dan produk.",
            )

        # Case B: Full spatial proximity matching (Euclidean hand distance + IoU)
        active_customers: list[tuple[CustomerDetection, str, str]] = []
        for cust in customers:
            cid, sid = self._resolve_customer_identity(cust)
            if sid and cid:
                active_customers.append((cust, cid, sid))

        if not active_customers:
            return AssociationResult(
                associated=False,
                reason="Tidak ada pelanggan terdeteksi yang memiliki sesi check-in QR aktif.",
            )

        candidate_products = [
            p
            for p in products
            if target_product_track_id is None or p.track_id == target_product_track_id
        ]
        if not candidate_products:
            candidate_products = products

        # Build candidate scored pairs
        scored_pairs: list[dict[str, Any]] = []
        for cust, cid, sid in active_customers:
            if (
                target_customer_track_id is not None
                and cust.track_id != target_customer_track_id
            ):
                continue
            for prod in candidate_products:
                valid, dist, iou, score = self._score_pair(cust, prod)
                if valid:
                    scored_pairs.append(
                        {
                            "customer": cust,
                            "customer_id": cid,
                            "session_id": sid,
                            "product": prod,
                            "distance_px": dist,
                            "iou": iou,
                            "score": score,
                        }
                    )

        if not scored_pairs:
            return AssociationResult(
                associated=False,
                customer_track_id=target_customer_track_id,
                product_track_id=target_product_track_id,
                sku_id=fallback_sku_id,
                reason=(
                    f"Tidak ada pasangan tangan pelanggan-produk dalam jarak "
                    f"<= {self.max_distance_px:.0f} px atau IoU >= {self.min_iou:.2f}."
                ),
            )

        # Pick highest proximity score (tie-break by smallest Euclidean distance)
        scored_pairs.sort(key=lambda item: (-item["score"], item["distance_px"]))
        best = scored_pairs[0]
        chosen_prod = best["product"]

        # Multi-customer conflict check on the SAME product when customer is not pre-isolated
        if target_customer_track_id is None and len(active_customers) > 1:
            competitors: list[tuple[float, float, str]] = []
            for cust, cid, sid in active_customers:
                valid, dist, iou, score = self._score_pair(cust, chosen_prod)
                if valid:
                    competitors.append((dist, score, sid))
            competitors.sort(key=lambda c: (c[0], -c[1]))
            if len(competitors) >= 2:
                dist_1, score_1, sid_1 = competitors[0]
                dist_2, score_2, sid_2 = competitors[1]
                if (
                    sid_1 != sid_2
                    and abs(dist_2 - dist_1) < self.ambiguity_margin_px
                    and abs(score_1 - score_2) < 0.08
                ):
                    return AssociationResult(
                        associated=False,
                        customer_track_id=best["customer"].track_id,
                        customer_id=best["customer_id"],
                        session_id=best["session_id"],
                        product_track_id=chosen_prod.track_id,
                        sku_id=chosen_prod.sku_id,
                        meta_category=chosen_prod.meta_category,
                        distance_px=best["distance_px"],
                        iou=best["iou"],
                        score=best["score"],
                        ambiguous=True,
                        reason=(
                            f"Konflik asosiasi multi-pelanggan pada {chosen_prod.sku_id}: "
                            f"selisih jarak tangan {abs(dist_2 - dist_1):.1f} px "
                            f"< ambang {self.ambiguity_margin_px:.1f} px."
                        ),
                    )

        return AssociationResult(
            associated=True,
            customer_track_id=best["customer"].track_id,
            customer_id=best["customer_id"],
            session_id=best["session_id"],
            product_track_id=chosen_prod.track_id,
            sku_id=chosen_prod.sku_id,
            meta_category=chosen_prod.meta_category,
            distance_px=best["distance_px"],
            iou=best["iou"],
            score=best["score"],
            ambiguous=False,
            reason=(
                f"Terhubung ke {best['customer_id']} "
                f"(jarak={best['distance_px']:.1f}px, IoU={best['iou']:.2f})."
            ),
        )


# ---------------------------------------------------------------------------
# Event Confirmation Engine (Amazon Go Virtual Cart Logic)
# ---------------------------------------------------------------------------
@dataclass
class _ProductTrackState:
    sku_id: str
    shelf_anchor: Point2D
    last_center: Point2D
    last_seen_frame: int
    ever_in_shelf: bool
    last_in_shelf: bool
    max_displacement_px: float = 0.0


class EventConfirmationEngine:
    """Multi-frame temporal & spatial confirmation engine for virtual shopping carts.

    Key Amazon Go safeguards:
    - Never adds an item on a single noisy frame (requires sliding temporal agreement).
    - Explicitly rejects `TOUCH` interactions (`ignored_touch`) without mutating cart.
    - Requires spatial/persistence evidence for `TAKE` (product leaves shelf zone,
      moves beyond displacement threshold, enters hand zone, or disappears from shelf).
    - Requires the item to exist in the customer's virtual cart before honoring `PUT`
      (prevents false removals and negative quantities).
    - Applies per-(session, product, action) cooldown to prevent duplicate counting.
    """

    def __init__(
        self,
        db: Optional[StoreDatabase] = None,
        associator: Optional[CustomerProductAssociator] = None,
        min_confirm_frames: int = int(SIMULATION_CONFIG["min_confirm_frames"]),
        window_size: int = int(SIMULATION_CONFIG["window_size"]),
        min_confidence: float = float(SIMULATION_CONFIG["min_confidence"]),
        cooldown_frames: int = int(SIMULATION_CONFIG["cooldown_frames"]),
        shelf_exit_displacement_px: float = float(
            SIMULATION_CONFIG["shelf_exit_displacement_px"]
        ),
        product_disappear_frames: int = int(
            SIMULATION_CONFIG["product_disappear_frames"]
        ),
    ) -> None:
        self.db = db
        self.associator = associator or CustomerProductAssociator()
        self.min_confirm_frames = max(1, int(min_confirm_frames))
        self.window_size = max(self.min_confirm_frames, int(window_size))
        self.min_confidence = float(min_confidence)
        self.cooldown_frames = max(0, int(cooldown_frames))
        self.shelf_exit_displacement_px = float(shelf_exit_displacement_px)
        self.product_disappear_frames = max(1, int(product_disappear_frames))

        # (session_id, product_key) -> deque[(frame_idx, action, confidence)]
        self._temporal_buffers: dict[tuple[str, str], deque[tuple[int, str, float]]] = (
            defaultdict(lambda: deque(maxlen=self.window_size))
        )
        # (session_id, product_key, action) -> last confirmed frame_idx
        self._last_confirmed: dict[tuple[str, str, str], int] = {}
        # product_track_id -> _ProductTrackState
        self._product_states: dict[int, _ProductTrackState] = {}
        # In-memory cart fallback when db is None: session_id -> {sku_id: qty}
        self._memory_carts: dict[str, dict[str, int]] = defaultdict(dict)
        self.history: list[ConfirmationDecision] = []

    def reset_state(self) -> None:
        """Reset all temporal buffers, cooldown timers, and spatial track histories."""
        self._temporal_buffers.clear()
        self._last_confirmed.clear()
        self._product_states.clear()
        self._memory_carts.clear()
        self.history.clear()

    def _update_product_states(self, obs: InteractionObservation) -> None:
        for prod in obs.products:
            center = bbox_center(prod.bbox)
            in_shelf = prod.in_shelf_zone
            if obs.shelf_roi is not None:
                in_shelf = point_inside_bbox(center, obs.shelf_roi)

            state = self._product_states.get(prod.track_id)
            if state is None:
                self._product_states[prod.track_id] = _ProductTrackState(
                    sku_id=prod.sku_id,
                    shelf_anchor=center,
                    last_center=center,
                    last_seen_frame=obs.frame_idx,
                    ever_in_shelf=in_shelf,
                    last_in_shelf=in_shelf,
                    max_displacement_px=0.0,
                )
            else:
                disp = euclidean_distance(state.shelf_anchor, center)
                state.last_center = center
                state.last_seen_frame = obs.frame_idx
                state.ever_in_shelf = state.ever_in_shelf or in_shelf
                state.last_in_shelf = in_shelf
                state.max_displacement_px = max(state.max_displacement_px, disp)

    def _has_take_spatial_evidence(
        self,
        obs: InteractionObservation,
        assoc: AssociationResult,
    ) -> tuple[bool, str]:
        """Verify physical evidence that the product actually left the shelf."""
        if obs.product_removed_from_shelf is True:
            return True, "produk terverifikasi keluar dari zona rak"
        if obs.product_entered_hand_zone is True:
            return True, "produk terverifikasi masuk ke zona tangan/keranjang pelanggan"
        if obs.product_removed_from_shelf is False and obs.product_entered_hand_zone is not True:
            return False, "produk terdeteksi masih diam di rak (tidak ada perpindahan)"

        prod_tid = assoc.product_track_id
        visible_tids = {p.track_id for p in obs.products}

        if prod_tid is not None and prod_tid in self._product_states:
            state = self._product_states[prod_tid]
            # 1) Product disappeared from shelf detections for >= product_disappear_frames
            frames_missing = obs.frame_idx - state.last_seen_frame
            if prod_tid not in visible_tids and frames_missing >= self.product_disappear_frames:
                return (
                    True,
                    f"produk menghilang dari rak selama {frames_missing} frame (diambil/masuk tas)",
                )
            # 2) Product left shelf zone
            if not state.last_in_shelf:
                return True, "produk keluar dari zona rak (in_shelf_zone=False)"
            # 3) Product displaced significantly from initial shelf anchor
            if state.max_displacement_px >= self.shelf_exit_displacement_px:
                return (
                    True,
                    f"produk berpindah {state.max_displacement_px:.1f} px dari posisi rak awal",
                )
            return (
                False,
                (
                    f"produk masih di rak dengan perpindahan hanya "
                    f"{state.max_displacement_px:.1f} px (< {self.shelf_exit_displacement_px:.1f} px)"
                ),
            )

        # If no product tracks exist in this frame (e.g., already occluded / disappeared from shelf)
        if not obs.products and obs.product_removed_from_shelf is not False:
            return True, "produk tidak lagi terlihat di rak (persistensi menghilang)"

        return False, "bukti spasial pengambilan produk belum terpenuhi"

    def _get_cart_qty(self, session_id: str, sku_id: str) -> int:
        if self.db is not None:
            return self.db.get_cart_item_quantity(session_id, sku_id)
        return self._memory_carts[session_id].get(sku_id, 0)

    def _increment_cart(self, session_id: str, sku_id: str) -> None:
        if self.db is not None:
            self.db.add_or_increment_cart_item(session_id, sku_id, delta=1)
        self._memory_carts[session_id][sku_id] = (
            self._memory_carts[session_id].get(sku_id, 0) + 1
        )

    def _decrement_cart(self, session_id: str, sku_id: str) -> bool:
        if self.db is not None:
            modified, remaining = self.db.decrement_or_remove_cart_item(
                session_id, sku_id, delta=1
            )
            if remaining <= 0:
                self._memory_carts[session_id].pop(sku_id, None)
            else:
                self._memory_carts[session_id][sku_id] = remaining
            return modified

        cur = self._memory_carts[session_id].get(sku_id, 0)
        if cur <= 0:
            return False
        if cur == 1:
            self._memory_carts[session_id].pop(sku_id, None)
        else:
            self._memory_carts[session_id][sku_id] = cur - 1
        return True

    def get_cart_snapshot(self, session_id: str) -> dict[str, int]:
        if self.db is not None:
            return self.db.get_cart_dict(session_id)
        return dict(self._memory_carts.get(session_id, {}))

    def _finalize_decision(
        self,
        decision: ConfirmationDecision,
        log_to_db: bool = True,
    ) -> ConfirmationDecision:
        self.history.append(decision)
        if log_to_db and self.db is not None and decision.session_id is not None:
            self.db.log_interaction_event(
                session_id=decision.session_id,
                customer_track_id=decision.customer_track_id,
                product_track_id=decision.product_track_id,
                sku_id=decision.sku_id,
                raw_action=decision.raw_action,
                confidence=decision.confidence,
                confirmed_action=decision.confirmed_action,
                reason=decision.reason,
                frame_idx=decision.frame_idx,
            )
        return decision

    def process_observation(self, obs: InteractionObservation) -> ConfirmationDecision:
        """Process a single frame observation and return a structured confirmation decision."""
        raw_action = (obs.raw_action or "no_action").strip().lower()
        confidence = float(obs.confidence)

        # 1) Update product spatial trajectories
        self._update_product_states(obs)

        # 2) Resolve customer-product association
        assoc = self.associator.associate(
            customers=obs.customers,
            products=obs.products,
            target_customer_track_id=obs.customer_track_id,
            target_product_track_id=obs.product_track_id,
            fallback_sku_id=obs.sku_id,
            fallback_meta_category=obs.meta_category,
        )

        # 3) Handle `no_action` cleanly (do not spam DB unless desired)
        if raw_action == "no_action":
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=assoc.session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=assoc.sku_id,
                    raw_action=raw_action,
                    confidence=confidence,
                    confirmed_action="ignored_no_action",
                    cart_modified=False,
                    cart_delta=0,
                    reason="Tidak ada interaksi pelanggan-produk pada frame ini.",
                    association=assoc,
                ),
                log_to_db=False,
            )

        # 4) EXPLICIT `TOUCH` REJECTION — NEVER modifies the virtual cart!
        if raw_action == "touch":
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=assoc.session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=assoc.sku_id,
                    raw_action=raw_action,
                    confidence=confidence,
                    confirmed_action="ignored_touch",
                    cart_modified=False,
                    cart_delta=0,
                    reason=(
                        "Interaksi TOUCH diabaikan: pelanggan hanya menyentuh/memeriksa "
                        "produk tanpa mengambil; keranjang virtual tidak berubah."
                    ),
                    association=assoc,
                ),
                log_to_db=assoc.session_id is not None,
            )

        # 5) Validate association (active session + SKU + unambiguous customer)
        if not assoc.associated or assoc.session_id is None or assoc.sku_id is None:
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=assoc.session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=assoc.sku_id,
                    raw_action=raw_action,
                    confidence=confidence,
                    confirmed_action="rejected_unassociated",
                    cart_modified=False,
                    cart_delta=0,
                    reason=assoc.reason or "Asosiasi pelanggan-produk tidak valid.",
                    association=assoc,
                ),
                log_to_db=assoc.session_id is not None,
            )

        session_id = assoc.session_id
        sku_id = assoc.sku_id
        prod_key = (
            f"trk:{assoc.product_track_id}"
            if assoc.product_track_id is not None
            else f"sku:{sku_id}"
        )

        # 6) Confidence threshold gating
        if confidence < self.min_confidence:
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=sku_id,
                    raw_action=raw_action,
                    confidence=confidence,
                    confirmed_action="rejected_low_confidence",
                    cart_modified=False,
                    cart_delta=0,
                    reason=(
                        f"Confidence {confidence:.2f} < ambang batas "
                        f"{self.min_confidence:.2f}; diabaikan sebagai noise."
                    ),
                    association=assoc,
                )
            )

        # 7) Cooldown anti-duplication check
        cooldown_key = (session_id, prod_key, raw_action)
        last_frame = self._last_confirmed.get(cooldown_key)
        if last_frame is not None and (obs.frame_idx - last_frame) <= self.cooldown_frames:
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=sku_id,
                    raw_action=raw_action,
                    confidence=confidence,
                    confirmed_action="rejected_cooldown",
                    cart_modified=False,
                    cart_delta=0,
                    reason=(
                        f"Dalam masa cooldown ({obs.frame_idx - last_frame}/"
                        f"{self.cooldown_frames} frame) untuk mencegah pencatatan ganda."
                    ),
                    association=assoc,
                )
            )

        # 8) Sliding temporal confirmation buffer
        buf_key = (session_id, prod_key)
        buf = self._temporal_buffers[buf_key]
        buf.append((obs.frame_idx, raw_action, confidence))

        max_span = max(self.window_size * 2, self.min_confirm_frames * 2)
        recent_votes = [
            (f_idx, act, conf)
            for (f_idx, act, conf) in buf
            if (obs.frame_idx - f_idx) <= max_span
            and act == raw_action
            and conf >= self.min_confidence
        ]

        if len(recent_votes) < self.min_confirm_frames:
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=sku_id,
                    raw_action=raw_action,
                    confidence=confidence,
                    confirmed_action="pending_temporal",
                    cart_modified=False,
                    cart_delta=0,
                    reason=(
                        f"Menunggu stabilitas temporal '{raw_action.upper()}' "
                        f"({len(recent_votes)}/{self.min_confirm_frames} frame)."
                    ),
                    association=assoc,
                )
            )

        avg_conf = sum(c for _, _, c in recent_votes) / len(recent_votes)

        # 9) Action-specific physical & cart-state verification
        if raw_action == "take":
            spatial_ok, spatial_reason = self._has_take_spatial_evidence(obs, assoc)
            if not spatial_ok:
                return self._finalize_decision(
                    ConfirmationDecision(
                        frame_idx=obs.frame_idx,
                        session_id=session_id,
                        customer_id=assoc.customer_id,
                        customer_track_id=assoc.customer_track_id,
                        product_track_id=assoc.product_track_id,
                        sku_id=sku_id,
                        raw_action=raw_action,
                        confidence=avg_conf,
                        confirmed_action="rejected_no_spatial_evidence",
                        cart_modified=False,
                        cart_delta=0,
                        reason=f"TAKE ditolak: {spatial_reason}.",
                        association=assoc,
                    )
                )

            self._increment_cart(session_id, sku_id)
            self._last_confirmed[cooldown_key] = obs.frame_idx
            buf.clear()
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=sku_id,
                    raw_action=raw_action,
                    confidence=avg_conf,
                    confirmed_action="confirmed_take",
                    cart_modified=True,
                    cart_delta=1,
                    reason=(
                        f"TAKE terkonfirmasi ({len(recent_votes)} frame, conf={avg_conf:.2f}; "
                        f"{spatial_reason}) -> +1 {sku_id} ke keranjang virtual."
                    ),
                    association=assoc,
                )
            )

        if raw_action == "put":
            current_qty = self._get_cart_qty(session_id, sku_id)
            if current_qty <= 0:
                buf.clear()
                return self._finalize_decision(
                    ConfirmationDecision(
                        frame_idx=obs.frame_idx,
                        session_id=session_id,
                        customer_id=assoc.customer_id,
                        customer_track_id=assoc.customer_track_id,
                        product_track_id=assoc.product_track_id,
                        sku_id=sku_id,
                        raw_action=raw_action,
                        confidence=avg_conf,
                        confirmed_action="rejected_not_in_cart",
                        cart_modified=False,
                        cart_delta=0,
                        reason=(
                            f"PUT ditolak: produk {sku_id} tidak ada di keranjang virtual "
                            f"pelanggan {assoc.customer_id} (mencegah pengurangan palsu)."
                        ),
                        association=assoc,
                    )
                )

            if obs.product_returned_to_shelf is False:
                return self._finalize_decision(
                    ConfirmationDecision(
                        frame_idx=obs.frame_idx,
                        session_id=session_id,
                        customer_id=assoc.customer_id,
                        customer_track_id=assoc.customer_track_id,
                        product_track_id=assoc.product_track_id,
                        sku_id=sku_id,
                        raw_action=raw_action,
                        confidence=avg_conf,
                        confirmed_action="rejected_no_spatial_evidence",
                        cart_modified=False,
                        cart_delta=0,
                        reason="PUT ditolak: produk belum terdeteksi kembali ke zona rak.",
                        association=assoc,
                    )
                )

            self._decrement_cart(session_id, sku_id)
            self._last_confirmed[cooldown_key] = obs.frame_idx
            buf.clear()
            return self._finalize_decision(
                ConfirmationDecision(
                    frame_idx=obs.frame_idx,
                    session_id=session_id,
                    customer_id=assoc.customer_id,
                    customer_track_id=assoc.customer_track_id,
                    product_track_id=assoc.product_track_id,
                    sku_id=sku_id,
                    raw_action=raw_action,
                    confidence=avg_conf,
                    confirmed_action="confirmed_put",
                    cart_modified=True,
                    cart_delta=-1,
                    reason=(
                        f"PUT terkonfirmasi ({len(recent_votes)} frame, conf={avg_conf:.2f}) "
                        f"-> -1 {sku_id} dari keranjang virtual."
                    ),
                    association=assoc,
                )
            )

        # Unknown action label fallback
        return self._finalize_decision(
            ConfirmationDecision(
                frame_idx=obs.frame_idx,
                session_id=session_id,
                customer_id=assoc.customer_id,
                customer_track_id=assoc.customer_track_id,
                product_track_id=assoc.product_track_id,
                sku_id=sku_id,
                raw_action=raw_action,
                confidence=confidence,
                confirmed_action="rejected_unknown_action",
                cart_modified=False,
                cart_delta=0,
                reason=f"Aksi '{raw_action}' tidak dikenal.",
                association=assoc,
            )
        )

    def process_sequence(
        self, observations: list[InteractionObservation]
    ) -> list[ConfirmationDecision]:
        """Process an ordered stream of frame observations."""
        return [self.process_observation(obs) for obs in observations]


# ---------------------------------------------------------------------------
# Simulation Scenario Evaluator
# ---------------------------------------------------------------------------
def _normalize_predicted_cart(
    predicted_cart: dict[str, Any],
    default_customer_id: str,
) -> dict[tuple[str, str], int]:
    """Normalize single-customer `{sku: qty}` or multi-customer `{cust: {sku: qty}}`."""
    counts: dict[tuple[str, str], int] = {}
    if not predicted_cart:
        return counts
    first_val = next(iter(predicted_cart.values()))
    if isinstance(first_val, dict):
        for cust_id, sku_map in predicted_cart.items():
            for sku_id, qty in sku_map.items():
                if int(qty) > 0:
                    counts[(str(cust_id), str(sku_id))] = int(qty)
    else:
        for sku_id, qty in predicted_cart.items():
            if int(qty) > 0:
                counts[(default_customer_id, str(sku_id))] = int(qty)
    return counts


def _event_to_dict(ev: ConfirmationDecision | dict[str, Any]) -> dict[str, Any]:
    if isinstance(ev, ConfirmationDecision):
        return ev.to_dict()
    return dict(ev)


def evaluate_cart_predictions(
    ground_truth_events: list[dict[str, Any]],
    predicted_cart: dict[str, Any],
    predicted_events: list[ConfirmationDecision | dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate virtual-cart predictions against ground-truth shopping events.

    Computes the exact metrics required for Cashierless Supermarket validation:
    - `item_accuracy`: Item Recording Accuracy (0.0 .. 1.0)
    - `false_additions`: items added to cart that were NOT actually taken
    - `false_removals`: items removed from cart that were NOT actually returned
    - `association_success_rate`: fraction of ground-truth interactions correctly
      attributed to `(customer_id, sku_id)` with matching confirmation outcome.
    """
    default_cust = (
        str(ground_truth_events[0].get("customer_id", "CUST-001"))
        if ground_truth_events
        else "CUST-001"
    )

    # 1) Build expected final cart and ground-truth event counts
    expected_counts: dict[tuple[str, str], int] = defaultdict(int)
    gt_takes: dict[tuple[str, str], int] = defaultdict(int)
    gt_puts: dict[tuple[str, str], int] = defaultdict(int)
    gt_touches: dict[tuple[str, str], int] = defaultdict(int)

    for ev in ground_truth_events:
        cust_id = str(ev.get("customer_id", default_cust))
        sku_id = str(ev["sku_id"])
        action = str(ev.get("action", "")).strip().lower()
        key = (cust_id, sku_id)

        if action == "take":
            expected_counts[key] += 1
            gt_takes[key] += 1
        elif action == "put":
            if expected_counts[key] > 0:
                expected_counts[key] -= 1
                gt_puts[key] += 1
        elif action == "touch":
            gt_touches[key] += 1

    expected_clean = {k: v for k, v in expected_counts.items() if v > 0}
    predicted_clean = _normalize_predicted_cart(predicted_cart, default_cust)

    # 2) Item Recording Accuracy
    all_cart_keys = set(expected_clean.keys()) | set(predicted_clean.keys())
    matched_items = sum(
        min(expected_clean.get(k, 0), predicted_clean.get(k, 0)) for k in all_cart_keys
    )
    total_ref_items = sum(
        max(expected_clean.get(k, 0), predicted_clean.get(k, 0)) for k in all_cart_keys
    )
    item_accuracy = 1.0 if total_ref_items == 0 else matched_items / total_ref_items
    exact_cart_match = expected_clean == predicted_clean

    # 3) Event-level accounting for false additions, false removals, & association
    pred_dicts = [_event_to_dict(e) for e in predicted_events]
    pred_takes: dict[tuple[str, str], int] = defaultdict(int)
    pred_puts: dict[tuple[str, str], int] = defaultdict(int)
    pred_touch_keys: set[tuple[str, str]] = set()

    total_confirmed_takes = 0
    total_confirmed_puts = 0
    total_ignored_touches = 0
    total_rejected_events = 0

    for pe in pred_dicts:
        conf_act = str(pe.get("confirmed_action", "")).lower()
        cust_id = str(pe.get("customer_id") or default_cust)
        sku_id = str(pe.get("sku_id") or "")
        key = (cust_id, sku_id)

        if conf_act == "confirmed_take":
            total_confirmed_takes += 1
            pred_takes[key] += 1
        elif conf_act == "confirmed_put":
            total_confirmed_puts += 1
            pred_puts[key] += 1
        elif conf_act == "ignored_touch":
            total_ignored_touches += 1
            if sku_id:
                pred_touch_keys.add(key)
        elif conf_act.startswith("rejected_"):
            total_rejected_events += 1

    # False additions & false removals
    if pred_dicts:
        all_take_keys = set(gt_takes.keys()) | set(pred_takes.keys())
        false_additions = sum(
            max(0, pred_takes.get(k, 0) - gt_takes.get(k, 0)) for k in all_take_keys
        )
        missed_additions = sum(
            max(0, gt_takes.get(k, 0) - pred_takes.get(k, 0)) for k in all_take_keys
        )

        all_put_keys = set(gt_puts.keys()) | set(pred_puts.keys())
        false_removals = sum(
            max(0, pred_puts.get(k, 0) - gt_puts.get(k, 0)) for k in all_put_keys
        )
        missed_removals = sum(
            max(0, gt_puts.get(k, 0) - pred_puts.get(k, 0)) for k in all_put_keys
        )
    else:
        false_additions = sum(
            max(0, predicted_clean.get(k, 0) - expected_clean.get(k, 0))
            for k in all_cart_keys
        )
        false_removals = sum(
            max(0, expected_clean.get(k, 0) - predicted_clean.get(k, 0))
            for k in all_cart_keys
        )
        missed_additions = 0
        missed_removals = 0

    # 4) Association Success Rate (correct customer + SKU attribution across GT events)
    remaining_pred_takes = dict(pred_takes)
    remaining_pred_puts = dict(pred_puts)
    evaluable_gt = 0
    correctly_associated = 0

    for ev in ground_truth_events:
        action = str(ev.get("action", "")).strip().lower()
        if action not in ("take", "put", "touch"):
            continue
        evaluable_gt += 1
        key = (str(ev.get("customer_id", default_cust)), str(ev["sku_id"]))
        if action == "take":
            if remaining_pred_takes.get(key, 0) > 0:
                remaining_pred_takes[key] -= 1
                correctly_associated += 1
        elif action == "put":
            if remaining_pred_puts.get(key, 0) > 0:
                remaining_pred_puts[key] -= 1
                correctly_associated += 1
        elif action == "touch":
            # A touch is successfully handled if attributed as ignored_touch and NOT falsely added
            if key in pred_touch_keys and pred_takes.get(key, 0) <= gt_takes.get(key, 0):
                correctly_associated += 1

    association_success_rate = (
        1.0 if evaluable_gt == 0 else correctly_associated / evaluable_gt
    )

    def _nest_cart(flat: dict[tuple[str, str], int]) -> dict[str, dict[str, int]]:
        nested: dict[str, dict[str, int]] = {}
        for (cid, sid), qty in sorted(flat.items()):
            nested.setdefault(cid, {})[sid] = qty
        return nested

    return {
        "item_accuracy": round(float(item_accuracy), 4),
        "exact_cart_match": exact_cart_match,
        "false_additions": int(false_additions),
        "false_removals": int(false_removals),
        "missed_additions": int(missed_additions),
        "missed_removals": int(missed_removals),
        "association_success_rate": round(float(association_success_rate), 4),
        "expected_cart": _nest_cart(expected_clean),
        "predicted_cart": _nest_cart(predicted_clean),
        "total_gt_events": len(ground_truth_events),
        "total_confirmed_takes": total_confirmed_takes,
        "total_confirmed_puts": total_confirmed_puts,
        "total_ignored_touches": total_ignored_touches,
        "total_rejected_events": total_rejected_events,
    }
