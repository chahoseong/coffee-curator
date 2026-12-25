"""Replace the current product database in a single PostgreSQL transaction."""

import os
from pathlib import Path
from typing import Any

import psycopg

from .models import CoffeeProduct, Source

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


def replace(products: list[CoffeeProduct]) -> None:
    if not products:
        raise StorageError("validate", "empty_replacement")
    stage = "connect"
    current: Source | None = None
    try:
        with (
            psycopg.connect(
                host="127.0.0.1",
                port=os.getenv("PGPORT", "5432"),
                dbname="coffee_curator",
                user="coffee_curator",
                connect_timeout=5,
            ) as connection,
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
