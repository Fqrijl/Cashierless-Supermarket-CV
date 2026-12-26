"""QR Code check-in and customer shopping session management.

Generates customer gate QR codes (`CUSTOMER:<customer_id>:<token>`), decodes QR
codes from uploaded images or OpenCV video frames using `cv2.QRCodeDetector`,
and orchestrates active shopping sessions backed by `StoreDatabase`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional, Union

from src.simulation.database import StoreDatabase
from src.utils.config import QR_OUTPUT_DIR

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional in bare system python check
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

try:
    import qrcode
    from qrcode.constants import ERROR_CORRECT_M
except ImportError:  # pragma: no cover
    qrcode = None  # type: ignore[assignment]
    ERROR_CORRECT_M = 0


QR_PREFIX = "CUSTOMER"


class QRSessionManager:
    """Manages QR generation, OpenCV decoding, and database-backed customer sessions."""

    def __init__(
        self,
        db: StoreDatabase,
        qr_output_dir: str | Path = QR_OUTPUT_DIR,
    ) -> None:
        self.db = db
        self.qr_output_dir = Path(qr_output_dir)

    # ------------------------------------------------------------------
    # Payload Formatting & Validation
    # ------------------------------------------------------------------
    @staticmethod
    def build_payload(customer_id: str, qr_token: str) -> str:
        """Build canonical gate check-in QR payload `CUSTOMER:<customer_id>:<token>`."""
        return f"{QR_PREFIX}:{customer_id.strip()}:{qr_token.strip()}"

    @staticmethod
    def parse_payload(payload: str) -> Optional[dict[str, str]]:
        """Parse and validate `CUSTOMER:<customer_id>:<token>` payload string."""
        cleaned = (payload or "").strip()
        parts = cleaned.split(":")
        if len(parts) != 3:
            return None
        prefix, customer_id, qr_token = (p.strip() for p in parts)
        if prefix != QR_PREFIX or not customer_id or not qr_token:
            return None
        return {
            "customer_id": customer_id,
            "qr_token": qr_token,
            "raw_payload": cleaned,
        }

    # ------------------------------------------------------------------
    # QR Code Image Generation
    # ------------------------------------------------------------------
    def generate_customer_qr(
        self,
        customer_id: str,
        save_path: Optional[str | Path] = None,
        box_size: int = 8,
        border: int = 4,
    ) -> dict[str, Any]:
        """Generate a PNG QR code for a registered customer and save it to disk."""
        if qrcode is None or Image is None:
            raise RuntimeError(
                "Library `qrcode` dan `Pillow` diperlukan untuk membuat gambar QR Code."
            )

        customer = self.db.get_customer(customer_id)
        if customer is None:
            raise ValueError(f"Pelanggan '{customer_id}' tidak terdaftar di database.")

        payload = self.build_payload(customer["customer_id"], customer["qr_token"])
        qr = qrcode.QRCode(
            version=None,
            error_correction=ERROR_CORRECT_M,
            box_size=box_size,
            border=border,
        )
        qr.add_data(payload)
        qr.make(fit=True)
        pil_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")

        output_path = (
            Path(save_path)
            if save_path is not None
            else self.qr_output_dir / f"{customer['customer_id']}.png"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pil_img.save(output_path, format="PNG")

        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        png_bytes = buffer.getvalue()

        return {
            "customer": customer,
            "payload": payload,
            "file_path": str(output_path),
            "png_bytes": png_bytes,
            "image": pil_img,
        }

    # ------------------------------------------------------------------
    # OpenCV QR Code Decoding
    # ------------------------------------------------------------------
    def decode_qr_from_frame(self, frame: Any) -> list[dict[str, Any]]:
        """Decode one or more QR codes from an OpenCV BGR/grayscale image array."""
        if cv2 is None or np is None:
            raise RuntimeError(
                "Library `opencv-python` dan `numpy` diperlukan untuk membaca QR Code."
            )
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        detector = cv2.QRCodeDetector()
        results: list[dict[str, Any]] = []
        seen_payloads: set[str] = set()

        def _extract_from_img(img: Any) -> None:
            # 1) Try multi-QR decoding first
            try:
                ok, decoded_info, points, _ = detector.detectAndDecodeMulti(img)
            except cv2.error:
                ok, decoded_info, points = False, (), None

            if ok and decoded_info:
                for idx, raw_text in enumerate(decoded_info):
                    text = (raw_text or "").strip()
                    if not text or text in seen_payloads:
                        continue
                    seen_payloads.add(text)
                    bbox: Optional[list[int]] = None
                    poly_list: Optional[list[list[float]]] = None
                    if points is not None and idx < len(points):
                        pts = points[idx].reshape(-1, 2)
                        x1, y1 = pts.min(axis=0)
                        x2, y2 = pts.max(axis=0)
                        bbox = [int(x1), int(y1), int(x2), int(y2)]
                        poly_list = pts.tolist()
                    results.append(
                        {
                            "payload": text,
                            "parsed": self.parse_payload(text),
                            "bbox": bbox,
                            "polygon": poly_list,
                        }
                    )

            # 2) Fallback to single-QR detector (sometimes more tolerant on tight crops)
            if not results:
                try:
                    raw_text, single_pts, _ = detector.detectAndDecode(img)
                except cv2.error:
                    raw_text, single_pts = "", None
                text = (raw_text or "").strip()
                if text and text not in seen_payloads:
                    seen_payloads.add(text)
                    bbox = None
                    poly_list = None
                    if single_pts is not None:
                        pts = single_pts.reshape(-1, 2)
                        x1, y1 = pts.min(axis=0)
                        x2, y2 = pts.max(axis=0)
                        bbox = [int(x1), int(y1), int(x2), int(y2)]
                        poly_list = pts.tolist()
                    results.append(
                        {
                            "payload": text,
                            "parsed": self.parse_payload(text),
                            "bbox": bbox,
                            "polygon": poly_list,
                        }
                    )

        _extract_from_img(frame)

        # Retry with padded grayscale/upscaled image when quiet zone is tight or low-res
        if not results:
            gray = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if len(frame.shape) == 3
                else frame
            )
            padded = cv2.copyMakeBorder(
                gray, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255
            )
            _extract_from_img(padded)
            if not results and min(padded.shape[:2]) < 400:
                upscaled = cv2.resize(
                    padded, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST
                )
                _extract_from_img(upscaled)

        return results

    def decode_qr_from_image(
        self,
        image_source: Union[str, Path, bytes, bytearray, Any],
    ) -> list[dict[str, Any]]:
        """Decode QR codes from a file path, raw bytes, PIL Image, or OpenCV array."""
        if cv2 is None or np is None:
            raise RuntimeError(
                "Library `opencv-python` dan `numpy` diperlukan untuk decoding QR."
            )

        frame: Any = None
        if isinstance(image_source, (str, Path)):
            path = Path(image_source)
            if not path.exists():
                raise FileNotFoundError(f"File gambar QR tidak ditemukan: {path}")
            # Read via bytes + imdecode so non-ASCII Windows paths work safely
            raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        elif isinstance(image_source, (bytes, bytearray)):
            raw = np.frombuffer(bytes(image_source), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        elif Image is not None and isinstance(image_source, Image.Image):
            rgb = np.array(image_source.convert("RGB"))
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image_source, np.ndarray):
            frame = image_source
        else:
            raise TypeError(
                f"Tipe sumber gambar QR tidak didukung: {type(image_source).__name__}"
            )

        if frame is None:
            return []
        return self.decode_qr_from_frame(frame)

    # ------------------------------------------------------------------
    # Gate Check-In & Session Lifecycle
    # ------------------------------------------------------------------
    def check_in_by_payload(
        self,
        payload: str,
        reuse_active: bool = True,
    ) -> dict[str, Any]:
        """Validate a decoded QR payload and start (or resume) a customer session."""
        parsed = self.parse_payload(payload)
        if parsed is None:
            return {
                "ok": False,
                "message": (
                    "Format QR Code tidak valid. Format yang diharapkan: "
                    "CUSTOMER:<customer_id>:<token>"
                ),
                "decoded_payload": payload,
                "customer": None,
                "session": None,
                "reused": False,
            }

        customer = self.db.get_customer(parsed["customer_id"])
        if customer is None:
            return {
                "ok": False,
                "message": f"Pelanggan '{parsed['customer_id']}' tidak terdaftar.",
                "decoded_payload": payload,
                "customer": None,
                "session": None,
                "reused": False,
            }

        if customer["qr_token"] != parsed["qr_token"]:
            return {
                "ok": False,
                "message": (
                    f"Token QR untuk pelanggan '{parsed['customer_id']}' tidak cocok "
                    "(akses gerbang ditolak)."
                ),
                "decoded_payload": payload,
                "customer": customer,
                "session": None,
                "reused": False,
            }

        if reuse_active:
            existing = self.db.get_active_session_for_customer(customer["customer_id"])
            if existing is not None:
                return {
                    "ok": True,
                    "message": (
                        f"Sesi aktif pelanggan {customer['name']} ({customer['customer_id']}) "
                        f"dilanjutkan: {existing['session_id']}."
                    ),
                    "decoded_payload": parsed["raw_payload"],
                    "customer": customer,
                    "session": existing,
                    "reused": True,
                }

        session = self.db.create_session(customer["customer_id"])
        return {
            "ok": True,
            "message": (
                f"Check-in berhasil untuk {customer['name']} ({customer['customer_id']}). "
                f"Sesi dimulai: {session['session_id']}."
            ),
            "decoded_payload": parsed["raw_payload"],
            "customer": customer,
            "session": session,
            "reused": False,
        }

    def check_in_by_image(
        self,
        image_source: Union[str, Path, bytes, bytearray, Any],
        reuse_active: bool = True,
    ) -> dict[str, Any]:
        """Decode QR code from an image/frame and execute customer check-in."""
        decoded_list = self.decode_qr_from_image(image_source)
        if not decoded_list:
            return {
                "ok": False,
                "message": "Tidak ada QR Code yang terdeteksi pada gambar/frame.",
                "decoded_payload": None,
                "customer": None,
                "session": None,
                "reused": False,
            }

        # Prefer the first QR code that matches our CUSTOMER:<id>:<token> schema
        selected = next(
            (item for item in decoded_list if item["parsed"] is not None),
            decoded_list[0],
        )
        result = self.check_in_by_payload(selected["payload"], reuse_active=reuse_active)
        result["bbox"] = selected.get("bbox")
        result["all_decoded"] = decoded_list
        return result

    def check_in_by_customer_id(
        self,
        customer_id: str,
        reuse_active: bool = True,
    ) -> dict[str, Any]:
        """Convenience check-in for an existing customer using their stored QR token."""
        customer = self.db.get_customer(customer_id)
        if customer is None:
            return {
                "ok": False,
                "message": f"Pelanggan '{customer_id}' tidak ditemukan.",
                "decoded_payload": None,
                "customer": None,
                "session": None,
                "reused": False,
            }
        payload = self.build_payload(customer["customer_id"], customer["qr_token"])
        return self.check_in_by_payload(payload, reuse_active=reuse_active)

    def get_active_sessions(self) -> list[dict[str, Any]]:
        return self.db.list_sessions(status="active")

    def get_active_session(self, customer_id: str) -> Optional[dict[str, Any]]:
        return self.db.get_active_session_for_customer(customer_id)

    def checkout_session(self, session_id: str) -> dict[str, Any]:
        return self.db.checkout_session(session_id)

    def checkout_customer(self, customer_id: str) -> dict[str, Any]:
        active = self.db.get_active_session_for_customer(customer_id)
        if active is None:
            raise ValueError(
                f"Tidak ada sesi belanja aktif untuk pelanggan '{customer_id}'."
            )
        return self.db.checkout_session(active["session_id"])
