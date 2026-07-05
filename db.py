"""Simple async SQLite layer for remembering customers and their past orders."""

import json
from datetime import datetime, timezone

import aiosqlite

from config import DB_PATH


async def init_db() -> None:
    """Create tables if they don't exist yet. Call once at agent startup."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS customers (
                id   INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER NOT NULL,
                items_json  TEXT NOT NULL,
                total       INTEGER NOT NULL,
                created_at  TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers (id)
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS face_embeddings (
                customer_id    INTEGER PRIMARY KEY,
                embedding_json TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers (id)
            )
            """
        )
        await db.commit()


async def get_or_create_customer(name: str) -> int:
    """Look up a customer by name, creating them if they're new. Returns customer id."""
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute("SELECT id FROM customers WHERE name = ?", (name,))
        row = await cursor.fetchone()
        if row:
            return row[0]

        cursor = await db.execute("INSERT INTO customers (name) VALUES (?)", (name,))
        await db.commit()
        return cursor.lastrowid


async def get_last_order(customer_id: int) -> dict | None:
    """Return the customer's most recent order, or None if they have no history."""
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            """
            SELECT items_json, total, created_at
            FROM orders
            WHERE customer_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (customer_id,),
        )
        row = await cursor.fetchone()
        if not row:
            return None
        items_json, total, created_at = row
        return {"items": json.loads(items_json), "total": total, "created_at": created_at}


async def save_face_embedding(customer_id: int, embedding: list[float]) -> None:
    """Store (or overwrite) a customer's face embedding."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO face_embeddings (customer_id, embedding_json) VALUES (?, ?)
            ON CONFLICT(customer_id) DO UPDATE SET embedding_json = excluded.embedding_json
            """,
            (customer_id, json.dumps(embedding)),
        )
        await db.commit()


async def get_all_face_embeddings() -> list[tuple[int, str, list[float]]]:
    """Return every (customer_id, name, embedding) row for matching against a new face."""
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            """
            SELECT c.id, c.name, f.embedding_json
            FROM face_embeddings f
            JOIN customers c ON c.id = f.customer_id
            """
        )
        rows = await cursor.fetchall()
        return [(cid, name, json.loads(emb)) for cid, name, emb in rows]


async def save_order(customer_id: int, items: list[tuple[str, int]], total: int) -> None:
    """Persist a completed order for a customer."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO orders (customer_id, items_json, total, created_at) VALUES (?, ?, ?, ?)",
            (customer_id, json.dumps(items), total, datetime.now(timezone.utc).isoformat()),
        )
        await db.commit()