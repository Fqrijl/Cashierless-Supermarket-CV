"""Centralized configuration for the Cashierless Supermarket Computer Vision project.

All filesystem paths derive cleanly from the repository root using a portable
relative resolution (`Path(__file__).resolve().parents[2]`) with an optional
`CASHIERLESS_PROJECT_ROOT` environment override. All ML/library caches are
directed into `<PROJECT_ROOT>/.cache/` so no large artifacts spill onto the
system drive.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Resolve the repository root portably (works locally and on GitHub clones)."""
    env_override = os.environ.get("CASHIERLESS_PROJECT_ROOT")
    if env_override:
        return Path(env_override).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Core Directories & Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = get_project_root()
CACHE_DIR: Path = PROJECT_ROOT / ".cache"

DATA_DIR: Path = PROJECT_ROOT / "data"
RPC_DATA_DIR: Path = DATA_DIR / "rpc"
RPC_RAW_DIR: Path = RPC_DATA_DIR / "raw"
RPC_PROCESSED_DIR: Path = RPC_DATA_DIR / "processed"
RPC_YOLO_DIR: Path = RPC_DATA_DIR / "yolo_dataset"

RETAILACTION_DATA_DIR: Path = DATA_DIR / "retailaction"
RETAILACTION_RAW_DIR: Path = RETAILACTION_DATA_DIR / "raw"
RETAILACTION_EXTRACTED_DIR: Path = RETAILACTION_DATA_DIR / "extracted"

MODELS_DIR: Path = PROJECT_ROOT / "models"
RPC_YOLO_WEIGHTS: Path = MODELS_DIR / "rpc_yolo_best.pt"
RETAILACTION_WEIGHTS: Path = MODELS_DIR / "retailaction_best.pt"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
RPC_OUTPUT_DIR: Path = OUTPUTS_DIR / "rpc"
RETAILACTION_OUTPUT_DIR: Path = OUTPUTS_DIR / "retailaction"
SIMULATION_OUTPUT_DIR: Path = OUTPUTS_DIR / "simulation"
FIGURES_OUTPUT_DIR: Path = OUTPUTS_DIR / "figures"
QR_OUTPUT_DIR: Path = SIMULATION_OUTPUT_DIR / "qr_codes"

DEFAULT_DB_PATH: Path = SIMULATION_OUTPUT_DIR / "cashierless_store.db"
REPORT_DIR: Path = PROJECT_ROOT / "report"


def configure_cache_env(
    create_dirs: bool = True,
    overwrite: bool = True,
) -> dict[str, str]:
    """Point all common ML, Python, and plotting caches inside `<PROJECT_ROOT>/.cache/`."""
    cache_map: dict[str, Path] = {
        "XDG_CACHE_HOME": CACHE_DIR,
        "HF_HOME": CACHE_DIR / "huggingface",
        "HF_DATASETS_CACHE": CACHE_DIR / "huggingface" / "datasets",
        "HUGGINGFACE_HUB_CACHE": CACHE_DIR / "huggingface" / "hub",
        "TORCH_HOME": CACHE_DIR / "torch",
        "ULTRALYTICS_CONFIG_DIR": CACHE_DIR / "ultralytics",
        "YOLO_CONFIG_DIR": CACHE_DIR / "ultralytics",
        "MPLCONFIGDIR": CACHE_DIR / "matplotlib",
        "PIP_CACHE_DIR": CACHE_DIR / "pip",
        "UV_CACHE_DIR": CACHE_DIR / "uv",
    }
    applied: dict[str, str] = {}
    for env_key, target_path in cache_map.items():
        if create_dirs:
            target_path.mkdir(parents=True, exist_ok=True)
        path_str = str(target_path)
        if overwrite or env_key not in os.environ:
            os.environ[env_key] = path_str
        applied[env_key] = os.environ[env_key]
    return applied


def ensure_directories() -> None:
    """Create standard output, model, and cache directories if they do not exist."""
    for directory in (
        CACHE_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        RPC_OUTPUT_DIR,
        RETAILACTION_OUTPUT_DIR,
        SIMULATION_OUTPUT_DIR,
        FIGURES_OUTPUT_DIR,
        QR_OUTPUT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# Configure cache environment variables on module import without failing on read-only FS.
try:
    configure_cache_env(create_dirs=False)
except OSError:
    pass


# ---------------------------------------------------------------------------
# Retail Product Checkout (RPC) — 17 Standard Meta-Categories
# ---------------------------------------------------------------------------
RPC_META_CATEGORIES: list[str] = [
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

RPC_META_CATEGORY_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(RPC_META_CATEGORIES)
}
RPC_ID_TO_META_CATEGORY: dict[int, str] = {
    idx: name for idx, name in enumerate(RPC_META_CATEGORIES)
}

RPC_META_CATEGORY_LABELS_ID: dict[str, str] = {
    "puffed_food": "Makanan Ringan (Snack)",
    "dried_fruit": "Buah Kering & Kacang",
    "dried_food": "Makanan Kering",
    "instant_drink": "Minuman Instan",
    "instant_noodles": "Mi Instan",
    "dessert": "Biskuit & Dessert",
    "drink": "Minuman Kemasan",
    "alcohol": "Minuman Beralkohol (21+)",
    "milk": "Susu & Produk Olahan",
    "canned_food": "Makanan Kaleng",
    "chocolate": "Cokelat",
    "gum": "Permen Karet",
    "candy": "Permen",
    "seasoner": "Bumbu & Saus",
    "personal_hygiene": "Perawatan Diri",
    "tissue": "Tisu & Kertas",
    "stationery": "Alat Tulis",
}


# ---------------------------------------------------------------------------
# Realistic Supermarket Catalog (IDR) Covering All 17 RPC Meta-Categories
# ---------------------------------------------------------------------------
DEFAULT_PRODUCT_CATALOG: list[dict[str, Any]] = [
    {
        "sku_id": "SKU-001",
        "name": "Chitato Sapi Panggang 68g",
        "meta_category": "puffed_food",
        "unit_price_idr": 12500,
        "shelf_zone": "A1-Snack",
    },
    {
        "sku_id": "SKU-002",
        "name": "Kismis & Kacang Almond Panggang 100g",
        "meta_category": "dried_fruit",
        "unit_price_idr": 28000,
        "shelf_zone": "A2-DriedFruit",
    },
    {
        "sku_id": "SKU-003",
        "name": "Abon Sapi Gurih Kemasan 100g",
        "meta_category": "dried_food",
        "unit_price_idr": 32000,
        "shelf_zone": "A3-DriedFood",
    },
    {
        "sku_id": "SKU-004",
        "name": "Kopi Instan Cappuccino 5 Sachet",
        "meta_category": "instant_drink",
        "unit_price_idr": 14500,
        "shelf_zone": "B1-InstantDrink",
    },
    {
        "sku_id": "SKU-005",
        "name": "Indomie Mi Goreng Spesial 85g",
        "meta_category": "instant_noodles",
        "unit_price_idr": 3500,
        "shelf_zone": "B2-Noodles",
    },
    {
        "sku_id": "SKU-006",
        "name": "Biskuit Wafer Krim Vanila 140g",
        "meta_category": "dessert",
        "unit_price_idr": 11000,
        "shelf_zone": "A4-Dessert",
    },
    {
        "sku_id": "SKU-007",
        "name": "Teh Botol Melati Dingin 450ml",
        "meta_category": "drink",
        "unit_price_idr": 6500,
        "shelf_zone": "C1-Chiller",
    },
    {
        "sku_id": "SKU-008",
        "name": "Bir Lager Kaleng 330ml (21+)",
        "meta_category": "alcohol",
        "unit_price_idr": 26000,
        "shelf_zone": "C4-Restricted",
    },
    {
        "sku_id": "SKU-009",
        "name": "Susu UHT Full Cream 250ml",
        "meta_category": "milk",
        "unit_price_idr": 7500,
        "shelf_zone": "C2-Dairy",
    },
    {
        "sku_id": "SKU-010",
        "name": "Sarden Saus Tomat Kaleng 155g",
        "meta_category": "canned_food",
        "unit_price_idr": 16500,
        "shelf_zone": "B3-Canned",
    },
    {
        "sku_id": "SKU-011",
        "name": "SilverQueen Cokelat Kacang Mete 58g",
        "meta_category": "chocolate",
        "unit_price_idr": 18500,
        "shelf_zone": "A5-Confectionery",
    },
    {
        "sku_id": "SKU-012",
        "name": "Permen Karet Mint Bebas Gula",
        "meta_category": "gum",
        "unit_price_idr": 9000,
        "shelf_zone": "A5-Confectionery",
    },
    {
        "sku_id": "SKU-013",
        "name": "Permen Buah Aneka Rasa 120g",
        "meta_category": "candy",
        "unit_price_idr": 8500,
        "shelf_zone": "A5-Confectionery",
    },
    {
        "sku_id": "SKU-014",
        "name": "Kecap Manis Botol 275ml",
        "meta_category": "seasoner",
        "unit_price_idr": 17000,
        "shelf_zone": "B4-Seasoning",
    },
    {
        "sku_id": "SKU-015",
        "name": "Sabun Mandi Cair Antiseptik 250ml",
        "meta_category": "personal_hygiene",
        "unit_price_idr": 24500,
        "shelf_zone": "D1-PersonalCare",
    },
    {
        "sku_id": "SKU-016",
        "name": "Tisu Wajah Lembut 250 Sheet",
        "meta_category": "tissue",
        "unit_price_idr": 15500,
        "shelf_zone": "D2-Household",
    },
    {
        "sku_id": "SKU-017",
        "name": "Pulpen Gel Hitam 0.5mm (Isi 2)",
        "meta_category": "stationery",
        "unit_price_idr": 13000,
        "shelf_zone": "E1-Stationery",
    },
    # Secondary SKUs for multi-item diversity in supermarket scenarios
    {
        "sku_id": "SKU-018",
        "name": "Air Mineral Kemasan 600ml",
        "meta_category": "drink",
        "unit_price_idr": 4500,
        "shelf_zone": "C1-Chiller",
    },
    {
        "sku_id": "SKU-019",
        "name": "Keripik Singkong Balado 75g",
        "meta_category": "puffed_food",
        "unit_price_idr": 10500,
        "shelf_zone": "A1-Snack",
    },
    {
        "sku_id": "SKU-020",
        "name": "Saus Sambal Ekstra Pedas 135ml",
        "meta_category": "seasoner",
        "unit_price_idr": 11500,
        "shelf_zone": "B4-Seasoning",
    },
]

# Maps each of the 17 RPC meta-categories to its primary representative SKU
META_CATEGORY_DEFAULT_SKU: dict[str, str] = {}
for _item in DEFAULT_PRODUCT_CATALOG:
    META_CATEGORY_DEFAULT_SKU.setdefault(_item["meta_category"], _item["sku_id"])


DEFAULT_CUSTOMERS: list[dict[str, str]] = [
    {
        "customer_id": "CUST-001",
        "name": "Budi Santoso",
        "qr_token": "TK01-8F3A9C21",
    },
    {
        "customer_id": "CUST-002",
        "name": "Siti Rahmawati",
        "qr_token": "TK02-4B7E1D56",
    },
    {
        "customer_id": "CUST-003",
        "name": "Andi Pratama",
        "qr_token": "TK03-9C2F6A84",
    },
    {
        "customer_id": "CUST-004",
        "name": "Dewi Lestari",
        "qr_token": "TK04-3D5A8E19",
    },
    {
        "customer_id": "CUST-005",
        "name": "Reza Mahendra",
        "qr_token": "TK05-7E1B4C92",
    },
]


# ---------------------------------------------------------------------------
# RetailAction — Action & Interaction Classes
# ---------------------------------------------------------------------------
RETAILACTION_CLASSES_4: list[str] = ["no_action", "take", "put", "touch"]
RETAILACTION_INTERACTION_CLASSES: list[str] = ["take", "put", "touch"]

ACTION_TO_ID_4: dict[str, int] = {
    name: idx for idx, name in enumerate(RETAILACTION_CLASSES_4)
}
ID_TO_ACTION_4: dict[int, str] = {
    idx: name for idx, name in enumerate(RETAILACTION_CLASSES_4)
}
INTERACTION_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(RETAILACTION_INTERACTION_CLASSES)
}
ID_TO_INTERACTION: dict[int, str] = {
    idx: name for idx, name in enumerate(RETAILACTION_INTERACTION_CLASSES)
}


# ---------------------------------------------------------------------------
# GPU Training Hyperparameters (NVIDIA RTX 3050 — 4 GB VRAM, FP16 AMP)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class YOLOTrainingConfig:
    """Hyperparameters tuned for RTX 3050 (4 GB VRAM) with FP16 AMP."""

    model_name: str = "yolo11n.pt"
    imgsz: int = 640
    batch: int = 8
    epochs: int = 30
    amp: bool = True
    device: str = "0"
    workers: int = 2
    patience: int = 10
    cache: bool = False
    optimizer: str = "AdamW"
    lr0: float = 0.001
    lrf: float = 0.01
    weight_decay: float = 0.0005
    cos_lr: bool = True
    mosaic: float = 0.8
    close_mosaic: int = 5
    seed: int = 42
    tracker: str = "bytetrack.yaml"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HOITrainingConfig:
    """RetailAction temporal HOI classifier config tuned for RTX 3050 (4 GB VRAM)."""

    backbone: str = "resnet18"
    num_frames: int = 8
    img_size: int = 224
    batch_size: int = 8
    grad_accum_steps: int = 2
    epochs: int = 20
    lr: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.3
    amp: bool = True
    device: str = "cuda"
    num_workers: int = 2
    num_classes_all: int = 4
    num_classes_interaction: int = 3
    label_smoothing: float = 0.05
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulationEngineConfig:
    """Default Amazon Go-style virtual cart confirmation parameters."""

    min_confirm_frames: int = 3
    window_size: int = 5
    min_confidence: float = 0.60
    cooldown_frames: int = 10
    max_association_distance_px: float = 160.0
    min_iou_association: float = 0.05
    ambiguity_margin_px: float = 15.0
    shelf_exit_displacement_px: float = 28.0
    product_disappear_frames: int = 2
    currency: str = "IDR"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RTX3050_YOLO_CONFIG: dict[str, Any] = YOLOTrainingConfig().to_dict()
RTX3050_HOI_CONFIG: dict[str, Any] = HOITrainingConfig().to_dict()
SIMULATION_CONFIG: dict[str, Any] = SimulationEngineConfig().to_dict()


def format_idr(amount: int | float) -> str:
    """Format an integer/float amount into Indonesian Rupiah string (e.g. 'Rp 12.500')."""
    value = int(round(amount))
    sign = "-" if value < 0 else ""
    formatted = f"{abs(value):,}".replace(",", ".")
    return f"{sign}Rp {formatted}"
