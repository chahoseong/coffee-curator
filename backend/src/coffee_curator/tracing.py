"""One diagnostic record per local run. Langfuse is optional."""

import hashlib
import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from .paths import ROOT
from .recommendation.adapters.langfuse import (
    _observation,
    _safe_trace_id,
    mask_sensitive,
)
from .recommendation.mediation.ports import MediationChatModel

if TYPE_CHECKING:
    from langfuse import Langfuse

CACHE = ROOT / ".cache/curator"


def encode(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Trace:
    def __init__(
        self, client: Langfuse | None = None, directory: Path = CACHE / "runs"
    ):
        self.id = uuid4().hex
        self.client = client
        self.directory = directory
        self.data: dict[str, Any] = {
            "run_id": self.id,
            "time": datetime.now(UTC).isoformat(),
        }
        self.stage = "start"

    @contextmanager
    def span(
        self,
        name: str,
        inputs: object,
        kind: Literal["span", "generation", "retriever", "embedding"] = "span",
        model: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        start = time.monotonic()
        record: dict[str, Any] = {"input": inputs}
        self.data[name] = record
        if model:
            record["model"] = model
        with (
            _observation(
                self.client, name=name, as_type=kind, input_data=inputs, model=model
            )
            if self.client
            else nullcontext()
        ) as obs:
            try:
                self.stage = name
                yield record
            except Exception as exc:
                record["error"] = type(exc).__name__
                if isinstance(exc, ValidationError):
                    record["fields"] = exc.errors(
                        include_input=False, include_url=False, include_context=False
                    )
                raise
            finally:
                record["ms"] = round((time.monotonic() - start) * 1000)
                if obs:
                    obs.update(output={k: v for k, v in record.items() if k != "input"})

    @contextmanager
    def run(self, operation: str, **metadata: object) -> Iterator[None]:
        self.data.update(operation=operation, **metadata)
        start = time.monotonic()
        try:
            with self.span(operation, dict(self.data)) as root:
                if self.client:
                    self.data["trace_id"] = _safe_trace_id(self.client)
                yield
                root["result"] = self.data.get("result")
        except Exception as exc:
            self.data["failure"] = {
                "stage": self.stage,
                "reason": getattr(exc, "reason", type(exc).__name__),
                "status": getattr(exc, "status", None),
            }
            raise
        finally:
            self.data["elapsed_ms"] = round((time.monotonic() - start) * 1000)
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                (self.directory / f"{self.id}.json").write_text(
                    json.dumps(
                        mask_sensitive(data=self.data),
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    ),
                    encoding="utf8",
                )
            except OSError, ValueError, TypeError:
                logging.getLogger(__name__).warning("trace_write_failed")

    def generate[T: BaseModel](
        self,
        stage: str,
        chat: MediationChatModel,
        system: str,
        context: object,
        schema: type[T],
    ) -> T:
        with self.span(stage, context, "generation", chat.model_name) as record:
            record["prompt_sha256"] = digest(system)
            before = getattr(chat, "call_count", 0)
            try:
                response = chat.complete_json(system, encode(context))
            finally:
                record["calls"] = getattr(chat, "call_count", before + 1) - before
            record["usage"] = response.usage.to_dict() if response.usage else None
            record["output"] = response.content
            parsed = schema.model_validate_json(response.content)
            record["output"] = parsed.model_dump()
            return parsed
