"""Real Langfuse SDK with a fresh in-memory exporter, no server or shared keys."""

from uuid import uuid4

from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from coffee_curator.recommendation.adapters.langfuse import mask_sensitive


def in_memory_langfuse(
    *, release: str = "abc1234"
) -> tuple[Langfuse, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid4().hex}",
        secret_key="sk-lf-test-12345678",
        base_url="http://127.0.0.1:1",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=mask_sensitive,
        release=release,
    )
    return client, exporter
