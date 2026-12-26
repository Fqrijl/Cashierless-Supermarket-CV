"""Cashierless Supermarket Simulation Engine (Database, QR Check-In, Virtual Cart & Scenarios)."""

from __future__ import annotations

from src.simulation.cart_engine import (
    AssociationResult,
    ConfirmationDecision,
    CustomerDetection,
    CustomerProductAssociator,
    EventConfirmationEngine,
    InteractionObservation,
    ProductDetection,
    bbox_center,
    compute_iou,
    euclidean_distance,
    evaluate_cart_predictions,
)
from src.simulation.database import StoreDatabase
from src.simulation.qr_session import QRSessionManager
from src.simulation.scenarios import (
    SCENARIO_CATALOG,
    SHELF_ROI,
    ScenarioMeta,
    run_all_scenarios,
    run_scenario,
)

__all__ = [
    "AssociationResult",
    "ConfirmationDecision",
    "CustomerDetection",
    "CustomerProductAssociator",
    "EventConfirmationEngine",
    "InteractionObservation",
    "ProductDetection",
    "QRSessionManager",
    "SCENARIO_CATALOG",
    "SHELF_ROI",
    "ScenarioMeta",
    "StoreDatabase",
    "bbox_center",
    "compute_iou",
    "euclidean_distance",
    "evaluate_cart_predictions",
    "run_all_scenarios",
    "run_scenario",
]
