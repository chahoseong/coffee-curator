from typing import Literal

type ErrorKind = Literal["input", "data", "external_dependency", "internal"]


class MediationError(Exception):
    """Structured failure raised across the Curatorial Mediation boundary."""

    def __init__(
        self,
        stage: str,
        reason: str,
        *,
        kind: ErrorKind = "external_dependency",
        detail: str | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.stage = stage
        self.reason = reason
        self.kind = kind
        self.detail = detail
        self.status = status
