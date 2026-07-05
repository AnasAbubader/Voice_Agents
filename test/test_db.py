"""Tests for db.py. Each test uses a fresh temp SQLite file, so tests never
touch or depend on the real cafe.db."""

import pytest

import db


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Point db.DB_PATH at a throwaway file for the duration of each test."""
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test_cafe.db"))


@pytest.mark.asyncio
async def test_new_customer_has_no_order_history():
    await db.init_db()
    customer_id = await db.get_or_create_customer("Anas")

    assert isinstance(customer_id, int)
    assert await db.get_last_order(customer_id) is None


@pytest.mark.asyncio
async def test_same_name_returns_same_customer_id():
    await db.init_db()
    first_id = await db.get_or_create_customer("Anas")
    second_id = await db.get_or_create_customer("Anas")

    assert first_id == second_id


@pytest.mark.asyncio
async def test_save_and_retrieve_last_order():
    await db.init_db()
    customer_id = await db.get_or_create_customer("Anas")

    items = [("قهوة عربية", 2), ("كرواسون", 1)]
    await db.save_order(customer_id, items, total=28)

    last_order = await db.get_last_order(customer_id)
    assert last_order is not None
    assert last_order["total"] == 28
    assert last_order["items"] == [["قهوة عربية", 2], ["كرواسون", 1]]


@pytest.mark.asyncio
async def test_get_last_order_returns_most_recent():
    await db.init_db()
    customer_id = await db.get_or_create_customer("Anas")

    await db.save_order(customer_id, [("شاي أخضر", 1)], total=9)
    await db.save_order(customer_id, [("لاتيه", 1)], total=15)

    last_order = await db.get_last_order(customer_id)
    assert last_order["total"] == 15


@pytest.mark.asyncio
async def test_face_embedding_round_trip():
    await db.init_db()
    customer_id = await db.get_or_create_customer("Anas")

    embedding = [0.1, 0.2, 0.3]
    await db.save_face_embedding(customer_id, embedding)

    known = await db.get_all_face_embeddings()
    assert (customer_id, "Anas", embedding) in known