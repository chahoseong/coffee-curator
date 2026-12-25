"""Store and read complete, consistent product sets in PostgreSQL."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg

from .models import (
    CoffeeComponent,
    CoffeeProduct,
    Curation,
    Origin,
    Roastery,
    RoastingProfile,
    SensoryProfile,
    Source,
)

_SCHEMA = Path(__file__).with_name("schema.sql")
_INSERT_PRODUCT = """
    INSERT INTO coffee_curator.coffee_products (
        product_no, code, company, name, category, is_decaffeinated,
        cup_notes, acidity, body, fermentation, roast_level, agtron_number,
        headline, description, story, snapshot_id, source_path, source_index,
        source_url, page_url
    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
"""
_INSERT_COMPONENT = """
    INSERT INTO coffee_curator.coffee_components (
        product_no, code, position, composition_text, country, region,
        farm, processing_station, altitude, varieties, processing_method, ratio
    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
"""


class StorageError(Exception):
    def __init__(
        self,
        stage: str,
        code: str,
        source: Source | None = None,
        constraint: str | None = None,
        table: str | None = None,
        column: str | None = None,
    ) -> None:
        super().__init__(code)
        self.stage = stage
        self.code = code
        self.source = source
        self.constraint = constraint
        self.table = table
        self.column = column


def _insert_product(
    cursor: psycopg.Cursor[tuple[Any, ...]], product: CoffeeProduct
) -> None:
    source = product.source
    sensory, roasting, curation = product.sensory, product.roasting, product.curation
    cursor.execute(
        _INSERT_PRODUCT,
        (
            source.product_no,
            source.code,
            product.roastery.company,
            product.name,
            product.category,
            product.is_decaffeinated,
            list(sensory.cup_notes) if sensory and sensory.cup_notes else None,
            sensory.acidity if sensory else None,
            sensory.body if sensory else None,
            sensory.fermentation if sensory else None,
            roasting.roast_level if roasting else None,
            roasting.agtron_number if roasting else None,
            list(curation.headline) if curation else None,
            list(curation.description) if curation else None,
            list(curation.story) if curation else None,
            source.snapshot_id,
            source.path,
            source.index,
            source.url,
            source.page_url,
        ),
    )
    for position, component in enumerate(product.components, start=1):
        origin = component.origin
        cursor.execute(
            _INSERT_COMPONENT,
            (
                source.product_no,
                source.code,
                position,
                component.composition_text,
                origin.country if origin else None,
                origin.region if origin else None,
                origin.farm if origin else None,
                origin.processing_station if origin else None,
                origin.altitude if origin else None,
                list(component.varieties) or None,
                component.processing_method,
                component.ratio,
            ),
        )


def connect() -> psycopg.Connection[tuple[Any, ...]]:
    return psycopg.connect(
        host=os.getenv("PGHOST", "127.0.0.1"),
        port=os.getenv("PGPORT", "55432"),
        dbname=os.getenv("PGDATABASE", "coffee_curator"),
        user=os.getenv("PGUSER", "coffee_curator"),
        connect_timeout=5,
    )


def replace(products: list[CoffeeProduct]) -> None:
    if not products:
        raise StorageError("validate", "empty_replacement")
    stage = "connect"
    current: Source | None = None
    try:
        with (
            connect() as connection,
            connection.cursor() as cursor,
        ):
            stage = "initialize"
            cursor.execute("SELECT to_regclass('coffee_curator.coffee_products')")
            if cursor.fetchone() == (None,):
                cursor.execute(_SCHEMA.read_text(encoding="utf-8"))
            stage = "replace"
            cursor.execute(
                "LOCK TABLE coffee_curator.coffee_products IN SHARE ROW EXCLUSIVE MODE"
            )
            cursor.execute("DELETE FROM coffee_curator.coffee_components")
            cursor.execute("DELETE FROM coffee_curator.coffee_products")
            cursor.execute("DELETE FROM coffee_curator.roasteries")
            saved: set[str] = set()
            for product in products:
                current = product.source
                roastery = product.roastery
                if roastery.company not in saved:
                    stage = "insert_roastery"
                    cursor.execute(
                        "INSERT INTO coffee_curator.roasteries (company, name) VALUES (%s,%s)",
                        (roastery.company, roastery.name),
                    )
                    saved.add(roastery.company)
                stage = "insert_product_and_components"
                _insert_product(cursor, product)
            current = None
            stage = "commit"
    except psycopg.Error as exc:
        raise StorageError(
            stage,
            exc.sqlstate or type(exc).__name__,
            current,
            exc.diag.constraint_name,
            exc.diag.table_name,
            exc.diag.column_name,
        ) from exc
    except (OSError, ValueError) as exc:
        raise StorageError(stage, type(exc).__name__, current) from exc


def _component(row: dict[str, Any]) -> CoffeeComponent:
    origin = (
        Origin(
            row["country"],
            row["region"],
            row["farm"],
            row["processing_station"],
            row["altitude"],
        )
        if any(
            row[k] is not None
            for k in ("country", "region", "farm", "processing_station", "altitude")
        )
        else None
    )
    return CoffeeComponent(
        origin,
        row["composition_text"],
        tuple(row["varieties"] or ()),
        row["processing_method"],
        row["ratio"],
    )


def _product(row: dict[str, Any], components: list[CoffeeComponent]) -> CoffeeProduct:
    source = Source(
        row["snapshot_id"],
        row["source_path"],
        row["source_index"],
        row["source_url"],
        row["product_no"],
        row["code"],
        row["page_url"],
    )
    sensory = (
        SensoryProfile(
            tuple(row["cup_notes"] or ()),
            row["acidity"],
            row["body"],
            row["fermentation"],
        )
        if any(
            row[k] is not None for k in ("cup_notes", "acidity", "body", "fermentation")
        )
        else None
    )
    roasting = (
        RoastingProfile(row["roast_level"], row["agtron_number"])
        if any(row[k] is not None for k in ("roast_level", "agtron_number"))
        else None
    )
    curation = (
        Curation(
            tuple(row["headline"] or ()),
            tuple(row["description"] or ()),
            tuple(row["story"] or ()),
        )
        if any(row[k] is not None for k in ("headline", "description", "story"))
        else None
    )
    return CoffeeProduct(
        source,
        Roastery(row["company"], row["roastery_name"]),
        row["name"],
        row["category"],
        row["is_decaffeinated"],
        tuple(components),
        sensory,
        roasting,
        curation,
    )


def _read_products(
    connection: psycopg.Connection[tuple[Any, ...]],
) -> list[CoffeeProduct]:
    with (
        connection.transaction(),
        connection.cursor(row_factory=psycopg.rows.dict_row) as cursor,
    ):
        cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        groups: dict[tuple[int, str], list[CoffeeComponent]] = {}
        cursor.execute("""
            SELECT * FROM coffee_curator.coffee_components
            ORDER BY product_no,code,position
        """)
        for row in cursor:
            groups.setdefault((row["product_no"], row["code"]), []).append(
                _component(row)
            )
        cursor.execute("""
            SELECT p.*,r.name AS roastery_name
            FROM coffee_curator.coffee_products p
            LEFT JOIN coffee_curator.roasteries r USING (company)
            ORDER BY p.product_no,p.code
        """)
        products = []
        for row in cursor:
            if not row["roastery_name"]:
                raise StorageError("read", "missing_roastery")
            products.append(
                _product(row, groups.pop((row["product_no"], row["code"]), []))
            )
        if groups:
            raise StorageError("read", "orphan_components")
        return products


@contextmanager
def index_input() -> Iterator[list[CoffeeProduct]]:
    """Hold the session lock for one build, but finish the read transaction before HTTP."""
    try:
        connection = connect()
    except (OSError, ValueError) as error:
        raise StorageError("connect", type(error).__name__) from error
    except psycopg.Error as error:
        raise StorageError("connect", error.sqlstate or type(error).__name__) from error
    try:
        try:
            connection.autocommit = True
            lock = connection.execute(
                "SELECT pg_try_advisory_lock(hashtextextended('coffee_curator.index',0))"
            ).fetchone()
            if not lock or not lock[0]:
                raise StorageError("lock", "index_already_running")
            products = _read_products(connection)
        except psycopg.Error as error:
            raise StorageError(
                "read", error.sqlstate or type(error).__name__
            ) from error
        yield products
    finally:
        connection.close()
