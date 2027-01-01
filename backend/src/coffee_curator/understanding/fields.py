"""Structured fields attached to a single request-understanding claim."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class Conditions(Contract):
    decaf: bool | None = None
    grams: PositiveInt | None = None
    max_price: PositiveInt | None = None
    per_grams: PositiveInt | None = None
    roast: list[str] = []
    kind: Literal["single", "blend"] | None = None
    roaster: str = ""
    country: str = ""
    process: str = ""
    variety: str = ""
    acidity_max: int | None = Field(default=None, ge=1, le=5)
    body_min: int | None = Field(default=None, ge=1, le=5)


class Signals(Contract):
    experience: str = ""
    keywords: list[str] = []
    acidity: Literal["low", "high", "lower", "higher", ""] = ""
    body: Literal["low", "high", "lower", "higher", ""] = ""
    fermentation: Literal["low", "high", ""] = ""
    like_reference: bool = False


class Reference(Contract):
    name: str = Field(min_length=1)
    policy: Literal["include", "exclude", "neutral"]
