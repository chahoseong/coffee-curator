"""Coffee products and their provenance in the current source snapshot."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Roastery:
    company: str
    name: str


@dataclass(frozen=True)
class Source:
    snapshot_id: str
    path: str
    index: int
    url: str
    product_no: int
    code: str
    page_url: str


@dataclass(frozen=True)
class Origin:
    country: str | None = None
    region: str | None = None
    farm: str | None = None
    processing_station: str | None = None
    altitude: str | None = None


@dataclass(frozen=True)
class CoffeeComponent:
    origin: Origin | None
    composition_text: str | None = None
    varieties: tuple[str, ...] = ()
    processing_method: str | None = None
    ratio: Decimal | None = None


@dataclass(frozen=True)
class SensoryProfile:
    cup_notes: tuple[str, ...]
    acidity: int | None
    body: int | None
    fermentation: int | None


@dataclass(frozen=True)
class RoastingProfile:
    roast_level: str | None
    agtron_number: Decimal | None


@dataclass(frozen=True)
class Curation:
    headline: tuple[str, ...]
    description: tuple[str, ...]
    story: tuple[str, ...]


@dataclass(frozen=True)
class CoffeeProduct:
    source: Source
    roastery: Roastery
    name: str
    category: str
    is_decaffeinated: bool | None
    components: tuple[CoffeeComponent, ...]
    sensory: SensoryProfile | None
    roasting: RoastingProfile | None
    curation: Curation | None
