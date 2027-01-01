import json
from decimal import Decimal
from pathlib import Path

from coffee_curator import cli
from coffee_curator.ingestion import models as m
from coffee_curator.ingestion import transform
from coffee_curator.ingestion.adapters import postgres
from tests.fixtures.http_source import BLEND, CATALOG
from tests.fixtures.postgres import Database, stored_rows
from tests.fixtures.snapshots import SnapshotFactory, listing_title


def store_existing_single_origin(
    snapshot_factory: SnapshotFactory, database: Database
) -> dict[str, list[tuple[object, ...]]]:
    original = snapshot_factory(
        [{"detail": {"specs": [{"label": "국가", "value": "Brazil"}]}}]
    )
    assert transform.run(original, snapshot_factory.root).replaced
    before = stored_rows(database)
    assert len(before["products"]) == 1
    assert len(before["roasteries"]) == 1
    assert len(before["components"]) == 1
    return before


def test_sold_out_beans_keep_their_source_while_drip_bags_and_goods_are_excluded(
    tmp_path: Path, snapshot_factory: SnapshotFactory, database: Database
) -> None:
    snapshot_id = snapshot_factory(
        [
            {"category": "single-origin", "name": "Bean 0", "code": "no0"},
            {"category": "goods", "name": "Gift set"},
            {"category": "easy", "name": "Drip bag"},
            {"category": "blend", "name": "A", "availability": {"available": False}},
        ]
    )

    result = transform.run(snapshot_id, tmp_path)

    assert result.replaced
    assert (result.total, result.excluded, result.transformed) == (4, 2, 2)
    rows = database.execute(
        "SELECT name, code FROM coffee_curator.coffee_products ORDER BY code"
    ).fetchall()
    assert rows == [("Bean 0", "no0"), ("A", "no3")]
    assert database.execute(
        """SELECT snapshot_id, source_path, source_index, source_url, page_url
        FROM coffee_curator.coffee_products WHERE code='no3'"""
    ).fetchone() == (
        snapshot_id,
        "categories/004.json",
        0,
        BLEND,
        "https://unspecialty.com/product/detail.html?product_no=41",
    )


def test_same_product_code_on_two_sales_pages_keeps_each_roaster_and_its_own_detail(
    tmp_path: Path, snapshot_factory: SnapshotFactory, database: Database
) -> None:
    sales = [
        {
            "productNo": 41,
            "company": "A",
            "title": listing_title("First Roaster"),
            "pageUrl": "https://unspecialty.com/product/detail.html?product_no=41",
        },
        {
            "productNo": 42,
            "company": "B",
            "title": listing_title("Second Roaster"),
            "pageUrl": "https://unspecialty.com/product/detail.html?product_no=42",
        },
    ]
    catalog = [
        {
            **sale,
            "categories": [{"slug": "blend", "count": 1, "file": BLEND}],
            "products": [{"code": "no1", "category": "blend", "name": name}],
        }
        for sale, name in zip(sales, ["First", "Second"], strict=True)
    ]
    details = [
        {"productNo": 42, "code": "no1", "category": "blend", "name": "Second"},
        {"productNo": 41, "code": "no1", "category": "blend", "name": "First"},
    ]
    snapshot_factory.http.replies[CATALOG] = json.dumps({"sources": catalog}).encode()
    snapshot_factory.http.replies[BLEND] = json.dumps(
        {"category": "blend", "products": details}
    ).encode()
    snapshot_id = snapshot_factory.publish()

    result = transform.run(snapshot_id, tmp_path)

    assert result.replaced, result.failures
    assert database.execute("""
        SELECT product_no, code, p.name, r.name, page_url, source_path, source_index
        FROM coffee_curator.coffee_products p JOIN coffee_curator.roasteries r USING (company)
        ORDER BY product_no
    """).fetchall() == [
        (
            41,
            "no1",
            "First",
            "First Roaster",
            sales[0]["pageUrl"],
            "categories/001.json",
            1,
        ),
        (
            42,
            "no1",
            "Second",
            "Second Roaster",
            sales[1]["pageUrl"],
            "categories/001.json",
            0,
        ),
    ]


def test_normalization_failure_preserves_existing_database_rows(
    tmp_path: Path, snapshot_factory: SnapshotFactory, database: Database
) -> None:
    before = store_existing_single_origin(snapshot_factory, database)

    invalid = snapshot_factory(
        [
            {"detail": {"gauges": [{"label": "산미", "value": 6}]}},
            {},
            {"name": ""},
            {
                "category": "blend",
                "detail": {"specs": [{"label": "구성", "value": "Lot A 50%/"}]},
            },
        ]
    )
    failed = transform.run(invalid, tmp_path)
    assert not failed.replaced
    assert len(failed.failures) == 3
    assert any(issue.reason == "empty_component" for issue in failed.failures)
    assert failed.transformed == 1
    assert stored_rows(database) == before


def test_failed_insertion_rolls_back_every_table_and_allows_retry(
    tmp_path: Path,
    snapshot_factory: SnapshotFactory,
    database: Database,
    isolated_database: tuple[str, str],
    diagnostics: Path,
) -> None:
    before = store_existing_single_origin(snapshot_factory, database)

    database.execute(
        "ALTER TABLE coffee_curator.coffee_products ADD CONSTRAINT fixture_rejection CHECK (code <> 'no1')"
    )
    rejected = snapshot_factory(
        [{"title": "Inserted first"}, {"title": "Rejected second"}]
    )
    status = cli.main(["transform", rejected, "--snapshot-root", str(tmp_path)])

    assert status == 1
    assert stored_rows(database) == before
    report = diagnostics.read_text(encoding="utf-8")
    problem = json.loads(report)
    assert problem["reason"] == "23514"
    assert (problem["code"], problem["index"]) == ("no1", 1)
    _, password = isolated_database
    assert password not in report

    database.execute(
        "ALTER TABLE coffee_curator.coffee_products DROP CONSTRAINT fixture_rejection"
    )
    retried = transform.run(rejected, tmp_path)

    assert retried.replaced
    assert database.execute(
        "SELECT code, name FROM coffee_curator.coffee_products ORDER BY code"
    ).fetchall() == [("no0", "Inserted first"), ("no1", "Rejected second")]


def test_postgres_roundtrip_preserves_every_field_and_separates_same_code_products(
    database: Database,
) -> None:
    def origin(number: int) -> m.Source:
        return m.Source(
            "batch",
            "categories/002.json",
            number,
            "https://example.org/detail",
            number,
            "no1",
            f"https://example.org/{number}",
        )

    roaster = m.Roastery("company", "Example")
    sparse = m.CoffeeProduct(
        origin(41), roaster, "Sparse", "single-origin", None, (), None, None, None
    )
    lots = (
        m.CoffeeComponent(m.Origin("Brazil"), "Brazil A 75%", ratio=Decimal(75)),
        m.CoffeeComponent(m.Origin("Brazil"), "Brazil B 25%", ratio=Decimal(25)),
    )
    blend = m.CoffeeProduct(
        origin(42),
        roaster,
        "Full",
        "blend",
        False,
        lots,
        m.SensoryProfile(("Citrus", "Pear"), 1, 2, 5),
        m.RoastingProfile("Light", Decimal("99.5")),
        m.Curation(("headline",), ("A", "B"), ("story", "A", "B")),
    )
    postgres.replace([blend, sparse])

    assert postgres.read_products() == [sparse, blend]
