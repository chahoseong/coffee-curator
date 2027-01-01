"""A real, session-scoped disposable Weaviate with random loopback ports."""

import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.request import urlopen

import pytest
from weaviate import WeaviateClient, connect_to_local

from coffee_curator.ingestion.documents import Document
from coffee_curator.ingestion.ports import EmbeddedDocument


@pytest.fixture(scope="session")
def isolated_weaviate(docker_engine: None) -> Iterator[tuple[int, int]]:
    compose = Path(__file__).parents[3] / "compose.yaml"
    image = next(
        line.split("image:", 1)[1].strip()
        for line in compose.read_text(encoding="utf8").splitlines()
        if "image:" in line and "/weaviate:" in line
    )
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "-p",
            "127.0.0.1::8080",
            "-p",
            "127.0.0.1::50051",
            "-e",
            "AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true",
            "-e",
            "PERSISTENCE_DATA_PATH=/var/lib/weaviate",
            "-e",
            "DEFAULT_VECTORIZER_MODULE=none",
            "-e",
            "AUTOSCHEMA_ENABLED=false",
            "-e",
            "DEFAULT_QUANTIZATION=none",
            "-e",
            "DISABLE_TELEMETRY=true",
            "-e",
            "CLUSTER_HOSTNAME=coffee-test",
            image,
        ],
        text=True,
        timeout=120,
    ).strip()
    try:

        def port(number: int) -> int:
            addr = subprocess.check_output(
                ["docker", "port", container, str(number) + "/tcp"],
                text=True,
                timeout=12,
            ).strip()
            host, value = addr.rsplit(":", 1)
            assert host == "127.0.0.1" and value.isdecimal()
            return int(value)

        http, grpc = port(8080), port(50051)
        for _ in range(60):
            try:
                with urlopen(
                    f"http://127.0.0.1:{http}/v1/.well-known/ready", timeout=2
                ) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("Temporary Weaviate did not become ready")
        yield http, grpc
    finally:
        subprocess.run(
            ["docker", "stop", "--time", "2", container],
            check=True,
            capture_output=True,
            timeout=20,
        )


@pytest.fixture
def vector_db(
    isolated_weaviate: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> Iterator[WeaviateClient]:
    http, grpc = isolated_weaviate
    monkeypatch.setenv("WEAVIATE_HOST", "127.0.0.1")
    monkeypatch.setenv("WEAVIATE_HTTP_PORT", str(http))
    monkeypatch.setenv("WEAVIATE_GRPC_PORT", str(grpc))
    with connect_to_local(host="127.0.0.1", port=http, grpc_port=grpc) as client:
        for name in client.alias.list_all():
            client.alias.delete(alias_name=name)
        client.collections.delete_all()
        yield client


def indexed_bean(idx: int, vector: list[float]) -> EmbeddedDocument:
    return EmbeddedDocument(
        Document(
            product_no=100 + idx,
            code=f"bean-{idx}",
            snapshot_id="snap-1",
            page_url=f"https://unspecialty.com/product/detail.html?product_no={100 + idx}",
            text=f"상품명: 원두 {idx}\n컵 노트: 견과류",
        ),
        vector,
    )
