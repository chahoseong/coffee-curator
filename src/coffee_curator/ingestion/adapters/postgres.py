"""Store and read the normalized coffee product catalog in PostgreSQL."""

import os
from pathlib import Path
from typing import Any

import psycopg
import psycopg.rows

from ..models import (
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
    def __init__(self, stage: str, code: str, source: Source | None = None) -> None:
        super().__init__(code)
        self.stage = stage
        self.code = code
        self.source = source


def connect() -> psycopg.Connection[tuple[Any, ...]]:
    return psycopg.connect(
        host=os.getenv("PGHOST", "127.0.0.1"),
        port=os.getenv("PGPORT", "55432"),
        dbname=os.getenv("PGDATABASE", "coffee_curator"),
        user=os.getenv("PGUSER", "coffee_curator"),
        connect_timeout=5,
    )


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


def replace(products: list[CoffeeProduct]) -> None:
    if not products:
        raise StorageError("validate", "empty_replacement")
    stage = "connect"
    current: Source | None = None
    try:
        with connect() as connection, connection.cursor() as cursor:
            stage = "initialize"
            cursor.execute("SELECT to_regclass('coffee_curator.coffee_products')")
            if cursor.fetchone() == (None,):
                cursor.execute(_SCHEMA.read_text(encoding="utf-8"))
            stage = "replace"
            cursor.execute("DELETE FROM coffee_curator.coffee_components")
            cursor.execute("DELETE FROM coffee_curator.coffee_products")
            cursor.execute("DELETE FROM coffee_curator.roasteries")
            saved_roasteries: set[str] = set()
            for product in products:
                current = product.source
                if product.roastery.company not in saved_roasteries:
                    cursor.execute(
                        "INSERT INTO coffee_curator.roasteries (company, name) VALUES (%s,%s)",
                        (product.roastery.company, product.roastery.name),
                    )
                    saved_roasteries.add(product.roastery.company)
                _insert_product(cursor, product)
            current = None
    except psycopg.Error as exc:
        raise StorageError(stage, exc.sqlstate or type(exc).__name__, current) from exc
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


def read_products() -> list[CoffeeProduct]:
    stage = "connect"
    try:
        with (
            connect() as connection,
            connection.cursor(row_factory=psycopg.rows.dict_row) as cursor,
        ):
            stage = "read"
            groups: dict[tuple[int, str], list[CoffeeComponent]] = {}
            cursor.execute("""
                SELECT * FROM coffee_curator.coffee_components
                ORDER BY product_no, code, position
            """)
            for row in cursor:
                groups.setdefault((row["product_no"], row["code"]), []).append(
                    _component(row)
                )
            cursor.execute("""
                SELECT p.*, r.name AS roastery_name
                FROM coffee_curator.coffee_products p
                JOIN coffee_curator.roasteries r USING (company)
                ORDER BY p.product_no, p.code
            """)
            return [
                _product(row, groups.pop((row["product_no"], row["code"]), []))
                for row in cursor
            ]
    except psycopg.Error as exc:
        raise StorageError(stage, exc.sqlstate or type(exc).__name__) from exc
    except (OSError, ValueError) as exc:
        raise StorageError(stage, type(exc).__name__) from exc
