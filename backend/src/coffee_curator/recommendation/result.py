from typing import Literal

from pydantic import BaseModel, Field

from ..catalog.repository import Bean, Offer


class Product(BaseModel):
    id: str
    name: str
    roastery: str
    url: str
    snapshot: str
    fetched_at: str
    offers: list[Offer]
    specs: dict[str, str]
    source: dict[str, str]

    @classmethod
    def from_bean(cls, b: Bean) -> Product:
        p = b.product
        return cls(
            id=b.id,
            name=b.sale_name,
            roastery=p.roastery.name,
            url=p.source.page_url,
            snapshot=p.source.snapshot_id,
            fetched_at=b.fetched_at,
            offers=b.offers,
            specs=b.facts,
            source=b.paragraphs,
        )


class Card(BaseModel):
    product: Product
    matching: list[Offer]
    title: str
    comparison: str
    reason: str
    experience: str
    caution: str
    evidence: dict[str, str]
    knowledge: list[str]


class Result(BaseModel):
    run_id: str
    mode: Literal["clarify", "none", "pick", "peers"]
    summary: str
    notices: list[str] = Field(default_factory=list)
    cards: list[Card] = Field(default_factory=list)

    def plain(self) -> str:
        lines = [self.summary, *self.notices]
        for card in self.cards:
            p = card.product
            options = " / ".join(f"{o.label} {o.price:,}원" for o in card.matching)
            lines.extend(
                [
                    f"\n{p.roastery} · {p.name}",
                    card.title,
                    card.comparison,
                    card.reason,
                    card.experience,
                    card.caution,
                    *card.evidence.values(),
                    options,
                    p.fetched_at,
                    p.url,
                ]
            )
        return "\n".join(filter(None, lines))
