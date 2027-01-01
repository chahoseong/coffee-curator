"""Domain models and errors for coffee bean recommendation."""

from dataclasses import dataclass
from typing import Literal

type ErrorKind = Literal["input", "data", "external_dependency", "internal"]


@dataclass(frozen=True)
class RetrievedBean:
    product_no: int
    code: str
    snapshot_id: str
    page_url: str
    text: str
    distance: float | None = None

    @property
    def display_name(self) -> str:
        first_line = self.text.splitlines()[0] if self.text else ""
        if first_line.startswith("상품명:"):
            name = first_line.removeprefix("상품명:").strip()
            if name:
                return name
        return f"{self.product_no}/{self.code}"


@dataclass(frozen=True)
class RecommendationResult:
    query: str
    answer: str
    candidates: tuple[RetrievedBean, ...]


class RecommendationError(Exception):
    """Structured failure raised across the Recommendation boundary."""

    def __init__(
        self,
        stage: str,
        reason: str,
        *,
        kind: ErrorKind = "external_dependency",
        status: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.status = status
