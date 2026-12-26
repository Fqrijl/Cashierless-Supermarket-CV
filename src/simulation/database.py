"""SQLite database layer for the Cashierless Supermarket simulation.

Manages customers, product catalog (17 RPC meta-categories with realistic IDR
pricing), customer shopping sessions, virtual shopping carts, interaction audit
logs, and automatic checkout receipt generation.
"""

from __future__ import annotations

import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from src.utils.config import (
    DEFAULT_CUSTOMERS,
    DEFAULT_DB_PATH,
    DEFAULT_PRODUCT_CATALOG,
    META_CATEGORY_DEFAULT_SKU,
    format_idr,
)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


class StoreDatabase:
    """Thread-safe SQLite manager for Cashierless Supermarket operations."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        auto_init: bool = True,
        auto_seed: bool = True,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path: str | Path = ":memory:" if self._is_memory else Path(db_path)
        self._memory_conn: Optional[sqlite3.Connection] = None

        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
            self._memory_conn.execute("PRAGMA foreign_keys = ON;")

        if auto_init:
            self.init_schema()
        if auto_seed:
            self.seed_default_data()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            assert self._memory_conn is not None
            try:
                yield self._memory_conn
                self._memory_conn.commit()
            except Exception:
                self._memory_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def close(self) -> None:
        """Close persistent in-memory connection if present."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    # ------------------------------------------------------------------
    # Schema & Seeding
    # ------------------------------------------------------------------
    def init_schema(self) -> None:
        """Create all required tables and indices idempotently."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY,
                    name        TEXT NOT NULL,
                    qr_token    TEXT NOT NULL UNIQUE,
                    created_at  TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS products (
                    sku_id         TEXT PRIMARY KEY,
                    name           TEXT NOT NULL,
                    meta_category  TEXT NOT NULL,
                    unit_price_idr INTEGER NOT NULL CHECK(unit_price_idr >= 0),
                    shelf_zone     TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id       TEXT PRIMARY KEY,
                    customer_id      TEXT NOT NULL,
                    status           TEXT NOT NULL CHECK(status IN ('active', 'completed', 'cancelled')),
                    started_at       TEXT NOT NULL,
                    ended_at         TEXT,
                    total_amount_idr INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
                );

                CREATE TABLE IF NOT EXISTS cart_items (
                    session_id     TEXT NOT NULL,
                    sku_id         TEXT NOT NULL,
                    quantity       INTEGER NOT NULL CHECK(quantity > 0),
                    unit_price_idr INTEGER NOT NULL CHECK(unit_price_idr >= 0),
                    updated_at     TEXT NOT NULL,
                    PRIMARY KEY (session_id, sku_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
                    FOREIGN KEY (sku_id) REFERENCES products(sku_id)
                );

                CREATE TABLE IF NOT EXISTS interaction_events (
                    event_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id        TEXT NOT NULL,
                    customer_track_id INTEGER,
                    product_track_id  INTEGER,
                    sku_id            TEXT,
                    raw_action        TEXT NOT NULL,
                    confidence        REAL NOT NULL,
                    confirmed_action  TEXT NOT NULL,
                    reason            TEXT NOT NULL,
                    frame_idx         INTEGER NOT NULL,
                    timestamp         TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_customer_status
                    ON sessions(customer_id, status);
                CREATE INDEX IF NOT EXISTS idx_products_meta_category
                    ON products(meta_category);
                CREATE INDEX IF NOT EXISTS idx_events_session_frame
                    ON interaction_events(session_id, frame_idx);
                """
            )

    def seed_default_data(self) -> dict[str, int]:
        """Seed default customers (CUST-001..CUST-005) and 17-category RPC product catalog."""
        now = _utc_now_iso()
        inserted_customers = 0
        inserted_products = 0
        with self._connect() as conn:
            for cust in DEFAULT_CUSTOMERS:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO customers (customer_id, name, qr_token, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cust["customer_id"], cust["name"], cust["qr_token"], now),
                )
                inserted_customers += cur.rowcount

            for prod in DEFAULT_PRODUCT_CATALOG:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO products
                        (sku_id, name, meta_category, unit_price_idr, shelf_zone)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        prod["sku_id"],
                        prod["name"],
                        prod["meta_category"],
                        int(prod["unit_price_idr"]),
                        prod["shelf_zone"],
                    ),
                )
                inserted_products += cur.rowcount

        return {
            "customers_inserted": inserted_customers,
            "products_inserted": inserted_products,
        }

    def reset_simulation_data(self, keep_catalog: bool = True) -> None:
        """Clear transactional session/cart/event tables for a fresh demo run."""
        with self._connect() as conn:
            conn.execute("DELETE FROM interaction_events;")
            conn.execute("DELETE FROM cart_items;")
            conn.execute("DELETE FROM sessions;")
            if not keep_catalog:
                conn.execute("DELETE FROM products;")
                conn.execute("DELETE FROM customers;")
        if not keep_catalog:
            self.seed_default_data()

    # ------------------------------------------------------------------
    # Customer CRUD
    # ------------------------------------------------------------------
    def create_customer(
        self,
        name: str,
        customer_id: Optional[str] = None,
        qr_token: Optional[str] = None,
    ) -> dict[str, Any]:
        """Register a new supermarket customer with a unique QR token."""
        cid = (customer_id or f"CUST-{uuid.uuid4().hex[:6].upper()}").strip()
        token = (qr_token or f"TK-{secrets.token_hex(5).upper()}").strip()
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO customers (customer_id, name, qr_token, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cid, name.strip(), token, now),
            )
        return {
            "customer_id": cid,
            "name": name.strip(),
            "qr_token": token,
            "created_at": now,
        }

    def get_customer(self, customer_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?",
                (customer_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_customer_by_qr_token(self, qr_token: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE qr_token = ?",
                (qr_token,),
            ).fetchone()
        return dict(row) if row else None

    def list_customers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM customers ORDER BY customer_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_customer(
        self,
        customer_id: str,
        name: Optional[str] = None,
        qr_token: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        existing = self.get_customer(customer_id)
        if existing is None:
            return None
        new_name = name.strip() if name is not None else existing["name"]
        new_token = qr_token.strip() if qr_token is not None else existing["qr_token"]
        with self._connect() as conn:
            conn.execute(
                "UPDATE customers SET name = ?, qr_token = ? WHERE customer_id = ?",
                (new_name, new_token, customer_id),
            )
        return self.get_customer(customer_id)

    def delete_customer(self, customer_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM customers WHERE customer_id = ?",
                (customer_id,),
            )
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Product CRUD
    # ------------------------------------------------------------------
    def upsert_product(
        self,
        sku_id: str,
        name: str,
        meta_category: str,
        unit_price_idr: int,
        shelf_zone: str = "A1-General",
    ) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO products (sku_id, name, meta_category, unit_price_idr, shelf_zone)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(sku_id) DO UPDATE SET
                    name = excluded.name,
                    meta_category = excluded.meta_category,
                    unit_price_idr = excluded.unit_price_idr,
                    shelf_zone = excluded.shelf_zone
                """,
                (sku_id, name, meta_category, int(unit_price_idr), shelf_zone),
            )
        return self.get_product(sku_id) or {}

    def get_product(self, sku_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM products WHERE sku_id = ?",
                (sku_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_product_by_meta_category(
        self, meta_category: str
    ) -> Optional[dict[str, Any]]:
        """Resolve a representative SKU for a given RPC meta-category."""
        default_sku = META_CATEGORY_DEFAULT_SKU.get(meta_category)
        if default_sku:
            product = self.get_product(default_sku)
            if product:
                return product
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM products WHERE meta_category = ? ORDER BY sku_id ASC LIMIT 1",
                (meta_category,),
            ).fetchone()
        return dict(row) if row else None

    def list_products(
        self, meta_category: Optional[str] = None
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if meta_category:
                rows = conn.execute(
                    "SELECT * FROM products WHERE meta_category = ? ORDER BY sku_id ASC",
                    (meta_category,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM products ORDER BY sku_id ASC"
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_product(self, sku_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM products WHERE sku_id = ?", (sku_id,))
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Shopping Session CRUD
    # ------------------------------------------------------------------
    def create_session(
        self,
        customer_id: str,
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if self.get_customer(customer_id) is None:
            raise ValueError(f"Pelanggan '{customer_id}' tidak ditemukan di database.")
        sid = session_id or f"SES-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions
                    (session_id, customer_id, status, started_at, ended_at, total_amount_idr)
                VALUES (?, ?, 'active', ?, NULL, 0)
                """,
                (sid, customer_id, now),
            )
        return self.get_session(sid) or {}

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, c.name AS customer_name, c.qr_token AS customer_qr_token
                FROM sessions s
                JOIN customers c ON c.customer_id = s.customer_id
                WHERE s.session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_active_session_for_customer(
        self, customer_id: str
    ) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, c.name AS customer_name, c.qr_token AS customer_qr_token
                FROM sessions s
                JOIN customers c ON c.customer_id = s.customer_id
                WHERE s.customer_id = ? AND s.status = 'active'
                ORDER BY s.started_at DESC
                LIMIT 1
                """,
                (customer_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_sessions(
        self,
        status: Optional[str] = None,
        customer_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("s.status = ?")
            params.append(status)
        if customer_id:
            clauses.append("s.customer_id = ?")
            params.append(customer_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT s.*, c.name AS customer_name, c.qr_token AS customer_qr_token
            FROM sessions s
            JOIN customers c ON c.customer_id = s.customer_id
            {where_sql}
            ORDER BY s.started_at DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def update_session_total(self, session_id: str) -> int:
        """Recompute and persist the running cart total on the session record."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(quantity * unit_price_idr), 0) AS total
                FROM cart_items
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            total = int(row["total"]) if row else 0
            conn.execute(
                "UPDATE sessions SET total_amount_idr = ? WHERE session_id = ?",
                (total, session_id),
            )
        return total

    def cancel_session(self, session_id: str) -> Optional[dict[str, Any]]:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET status = 'cancelled', ended_at = ?
                WHERE session_id = ? AND status = 'active'
                """,
                (now, session_id),
            )
        return self.get_session(session_id)

    # ------------------------------------------------------------------
    # Virtual Shopping Cart CRUD
    # ------------------------------------------------------------------
    def add_or_increment_cart_item(
        self,
        session_id: str,
        sku_id: str,
        delta: int = 1,
    ) -> dict[str, Any]:
        """Add SKU to virtual cart or increment quantity by `delta` (> 0)."""
        if delta <= 0:
            raise ValueError("delta harus bernilai positif untuk penambahan keranjang.")
        product = self.get_product(sku_id)
        if product is None:
            raise ValueError(f"Produk SKU '{sku_id}' tidak ditemukan di katalog.")
        now = _utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT quantity FROM cart_items
                WHERE session_id = ? AND sku_id = ?
                """,
                (session_id, sku_id),
            ).fetchone()
            if existing:
                new_qty = int(existing["quantity"]) + int(delta)
                conn.execute(
                    """
                    UPDATE cart_items
                    SET quantity = ?, unit_price_idr = ?, updated_at = ?
                    WHERE session_id = ? AND sku_id = ?
                    """,
                    (new_qty, int(product["unit_price_idr"]), now, session_id, sku_id),
                )
            else:
                new_qty = int(delta)
                conn.execute(
                    """
                    INSERT INTO cart_items
                        (session_id, sku_id, quantity, unit_price_idr, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (session_id, sku_id, new_qty, int(product["unit_price_idr"]), now),
                )
        total = self.update_session_total(session_id)
        return {
            "session_id": session_id,
            "sku_id": sku_id,
            "name": product["name"],
            "quantity": new_qty,
            "unit_price_idr": int(product["unit_price_idr"]),
            "session_total_idr": total,
        }

    def decrement_or_remove_cart_item(
        self,
        session_id: str,
        sku_id: str,
        delta: int = 1,
    ) -> tuple[bool, int]:
        """Decrement SKU quantity by `delta` or remove row when reaching 0.

        Returns `(modified, remaining_quantity)`. Never allows negative quantities.
        """
        if delta <= 0:
            raise ValueError("delta harus bernilai positif untuk pengurangan keranjang.")
        now = _utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT quantity FROM cart_items
                WHERE session_id = ? AND sku_id = ?
                """,
                (session_id, sku_id),
            ).fetchone()
            if existing is None or int(existing["quantity"]) <= 0:
                return False, 0

            new_qty = int(existing["quantity"]) - int(delta)
            if new_qty <= 0:
                conn.execute(
                    "DELETE FROM cart_items WHERE session_id = ? AND sku_id = ?",
                    (session_id, sku_id),
                )
                remaining = 0
            else:
                conn.execute(
                    """
                    UPDATE cart_items
                    SET quantity = ?, updated_at = ?
                    WHERE session_id = ? AND sku_id = ?
                    """,
                    (new_qty, now, session_id, sku_id),
                )
                remaining = new_qty

        self.update_session_total(session_id)
        return True, remaining

    def get_cart_item_quantity(self, session_id: str, sku_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT quantity FROM cart_items WHERE session_id = ? AND sku_id = ?",
                (session_id, sku_id),
            ).fetchone()
        return int(row["quantity"]) if row else 0

    def has_cart_item(self, session_id: str, sku_id: str) -> bool:
        return self.get_cart_item_quantity(session_id, sku_id) > 0

    def get_cart_items(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    ci.session_id,
                    ci.sku_id,
                    p.name,
                    p.meta_category,
                    p.shelf_zone,
                    ci.quantity,
                    ci.unit_price_idr,
                    (ci.quantity * ci.unit_price_idr) AS subtotal_idr,
                    ci.updated_at
                FROM cart_items ci
                JOIN products p ON p.sku_id = ci.sku_id
                WHERE ci.session_id = ?
                ORDER BY ci.updated_at ASC, ci.sku_id ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_cart_dict(self, session_id: str) -> dict[str, int]:
        """Return compact `{sku_id: quantity}` mapping for a session."""
        return {item["sku_id"]: int(item["quantity"]) for item in self.get_cart_items(session_id)}

    def get_cart_summary(self, session_id: str) -> dict[str, Any]:
        items = self.get_cart_items(session_id)
        total_items = sum(int(i["quantity"]) for i in items)
        total_amount = sum(int(i["subtotal_idr"]) for i in items)
        return {
            "session_id": session_id,
            "items": items,
            "total_unique_skus": len(items),
            "total_items": total_items,
            "total_amount_idr": total_amount,
            "total_amount_formatted": format_idr(total_amount),
        }

    def clear_cart(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM cart_items WHERE session_id = ?", (session_id,))
        self.update_session_total(session_id)

    # ------------------------------------------------------------------
    # Interaction Event Audit Log
    # ------------------------------------------------------------------
    def log_interaction_event(
        self,
        session_id: str,
        raw_action: str,
        confidence: float,
        confirmed_action: str,
        reason: str,
        frame_idx: int,
        customer_track_id: Optional[int] = None,
        product_track_id: Optional[int] = None,
        sku_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> int:
        ts = timestamp or _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO interaction_events (
                    session_id, customer_track_id, product_track_id, sku_id,
                    raw_action, confidence, confirmed_action, reason, frame_idx, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    customer_track_id,
                    product_track_id,
                    sku_id,
                    raw_action,
                    float(confidence),
                    confirmed_action,
                    reason,
                    int(frame_idx),
                    ts,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_interaction_events(
        self,
        session_id: Optional[str] = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT ie.*, p.name AS product_name, p.meta_category
                    FROM interaction_events ie
                    LEFT JOIN products p ON p.sku_id = ie.sku_id
                    WHERE ie.session_id = ?
                    ORDER BY ie.frame_idx ASC, ie.event_id ASC
                    LIMIT ?
                    """,
                    (session_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ie.*, p.name AS product_name, p.meta_category
                    FROM interaction_events ie
                    LEFT JOIN products p ON p.sku_id = ie.sku_id
                    ORDER BY ie.event_id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Automatic Checkout & Digital Receipt Generator
    # ------------------------------------------------------------------
    def checkout_session(self, session_id: str) -> dict[str, Any]:
        """Finalize an active shopping session and generate an itemized IDR receipt."""
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Sesi '{session_id}' tidak ditemukan.")

        already_completed = session["status"] == "completed"
        items = self.get_cart_items(session_id)
        total_amount = sum(int(i["subtotal_idr"]) for i in items)
        total_items = sum(int(i["quantity"]) for i in items)
        ended_at = session["ended_at"] if already_completed and session["ended_at"] else _utc_now_iso()

        if not already_completed:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE sessions
                    SET status = 'completed', ended_at = ?, total_amount_idr = ?
                    WHERE session_id = ?
                    """,
                    (ended_at, total_amount, session_id),
                )

        events = self.get_interaction_events(session_id=session_id, limit=2000)
        event_summary: dict[str, int] = {}
        for ev in events:
            key = str(ev["confirmed_action"])
            event_summary[key] = event_summary.get(key, 0) + 1

        start_dt = _parse_iso(session["started_at"])
        end_dt = _parse_iso(ended_at)
        duration_sec = (
            max(0, int((end_dt - start_dt).total_seconds()))
            if start_dt and end_dt
            else 0
        )

        receipt_items = [
            {
                "sku_id": item["sku_id"],
                "name": item["name"],
                "meta_category": item["meta_category"],
                "quantity": int(item["quantity"]),
                "unit_price_idr": int(item["unit_price_idr"]),
                "unit_price_formatted": format_idr(item["unit_price_idr"]),
                "subtotal_idr": int(item["subtotal_idr"]),
                "subtotal_formatted": format_idr(item["subtotal_idr"]),
            }
            for item in items
        ]

        return {
            "receipt_id": f"RCPT-{session_id}",
            "store_name": "Cashierless Supermarket (Simulasi Amazon Go)",
            "session_id": session_id,
            "customer_id": session["customer_id"],
            "customer_name": session["customer_name"],
            "status": "completed",
            "already_completed": already_completed,
            "started_at": session["started_at"],
            "ended_at": ended_at,
            "duration_seconds": duration_sec,
            "items": receipt_items,
            "total_unique_skus": len(receipt_items),
            "total_items": total_items,
            "total_amount_idr": total_amount,
            "total_amount_formatted": format_idr(total_amount),
            "currency": "IDR",
            "payment_method": "Auto-Debit Akun Pelanggan (Just Walk Out)",
            "event_summary": event_summary,
        }
