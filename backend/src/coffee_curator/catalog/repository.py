"""Read one immutable snapshot and attach its sale options to PostgreSQL beans."""

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, PositiveInt, StrictBool

from ..ingestion.adapters import postgres, snapshots
from ..ingestion.models import CoffeeProduct
from ..ingestion.unspecialty.normalize import coffee_product, page_url


class Offer(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    label: str
    grams: PositiveInt
    price: PositiveInt


class Variant(BaseModel):
    model_config = ConfigDict(strict=True)
    option: str
    price: PositiveInt
    selling: StrictBool
    available: StrictBool


class Availability(BaseModel):
    model_config = ConfigDict(strict=True)
    listed: bool
    available: bool
    variants: list[Variant]


def offers(raw: object) -> list[Offer]:
    av = Availability.model_validate(raw)
    result = []
    if av.listed and av.available:
        for variant in av.variants:
            if variant.selling and variant.available:
                m = re.fullmatch(
                    r"(\d+)\s*(kg|g)", variant.option.strip(), re.IGNORECASE
                )
                if not m:
                    raise ValueError("invalid_size")
                grams = int(m[1]) * (1000 if m[2].lower() == "kg" else 1)
                result.append(
                    Offer(label=variant.option, grams=grams, price=variant.price)
                )
    return result


def compact(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


@dataclass(frozen=True)
class Bean:
    product: CoffeeProduct
    sale_name: str
    english: str
    fetched_at: str
    offers: list[Offer]
    specs: dict[str, str]

    @property
    def id(self) -> str:
        s = self.product.source
        return f"{s.product_no}:{s.code}"

    @property
    def roaster_aliases(self) -> set[str]:
        roaster = self.product.roastery
        name = roaster.name.casefold().strip()
        short = name.removesuffix(" 커피").removesuffix(" coffee")
        return {compact(n) for n in (name, short, roaster.company)} - {""}

    @property
    def paragraphs(self) -> dict[str, str]:
        c = self.product.curation
        if not c:
            return {}
        return {
            f"{field}{i}": v
            for field, values in (
                ("H", c.headline),
                ("D", c.description),
                ("S", c.story),
            )
            for i, v in enumerate(values, 1)
        }

    @property
    def facts(self) -> dict[str, str]:
        p = self.product
        values = {
            f"F{i}": f"{key} · {v}" for i, (key, v) in enumerate(self.specs.items(), 1)
        }
        if p.sensory:
            for key, label in (
                ("acidity", "산미"),
                ("body", "바디감"),
                ("fermentation", "발효도"),
            ):
                if value := getattr(p.sensory, key):
                    values[key] = f"{label} {value}/5"
        if p.is_decaffeinated is not None:
            values["decaf"] = "디카페인" if p.is_decaffeinated else "일반 원두"
        return values

    def evidence(self) -> dict[str, object]:
        return {
            "name": self.sale_name,
            "roastery": self.product.roastery.name,
            "facts": self.facts,
            "source": self.paragraphs,
        }


type Catalog = dict[str, Bean]


def attach(p: CoffeeProduct, raw: dict[str, Any], time: str) -> Bean:
    s = p.source
    if (raw["productNo"], raw["code"]) != (s.product_no, s.code) or coffee_product(
        s, p.roastery, raw
    ) != p:
        raise ValueError("snapshot_product_mismatch")
    page_url({"pageUrl": s.page_url}, s.product_no)
    datetime.fromisoformat(time)
    specs = {
        v["label"]: str(v["value"])
        for v in (raw.get("detail") or {}).get("specs", [])
        if v.get("value")
    }
    return Bean(
        p,
        raw["name"],
        raw.get("nameEnglish") or "",
        time,
        offers(raw.get("availability")),
        specs,
    )


def load_catalog(root: Path = snapshots.DEFAULT_ROOT) -> Catalog:
    products = postgres.read_products()
    versions = {p.source.snapshot_id for p in products}
    if len(versions) != 1:
        raise ValueError("empty_or_mixed_catalog")
    version = versions.pop()
    info = snapshots.inspect(root, version)
    if info.status != "complete":
        raise ValueError("snapshot_unavailable")
    folder = root / version
    manifest = json.loads((folder / "manifest.json").read_bytes())
    # Legacy manifests include checksums. Collect v1 records paths and times only.
    hashes = {
        c["resource"]["path"]: c["resource"]["sha256"]
        for c in manifest["categories"]
        if "sha256" in c["resource"]
    }
    resources = {}
    for _, resource, body in snapshots.read_categories(folder, info):
        if resource.path in hashes and (
            hashlib.sha256((folder / resource.path).read_bytes()).hexdigest()
            != hashes[resource.path]
        ):
            raise ValueError("snapshot_changed")
        resources[resource.path] = (body["products"], resource.fetched_at)
    catalog: Catalog = {}
    for p in products:
        rows, time = resources[p.source.path]
        if not isinstance(rows, list) or not 0 <= p.source.index < len(rows):
            raise ValueError("invalid_product_source")
        b = attach(p, rows[p.source.index], time)
        if b.id in catalog:
            raise ValueError("duplicate_product")
        catalog[b.id] = b
    return catalog
