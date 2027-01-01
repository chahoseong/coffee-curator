"""Transform a complete local snapshot into normalized PostgreSQL coffee products."""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

from ..paths import project_root
from .adapters import postgres, snapshots
from .models import CoffeeProduct
from .unspecialty import normalize
from .unspecialty.normalize import NormalizationFailure, ProductError

logger = logging.getLogger(__name__)
ERROR_FILE = Path("data/unspecialty/transform-errors.jsonl")


@dataclass
class TransformResult:
    snapshot_id: str
    run_id: str = field(default_factory=lambda: uuid4().hex)
    total: int = 0
    excluded: int = 0
    transformed: int = 0
    failures: list[NormalizationFailure] = field(default_factory=list)
    replaced: bool = False


def write_errors(result: TransformResult, path: Path | None = None) -> Path:
    """Persist structured failures as JSONL for developers and AI-agent diagnosis."""
    path = path or project_root() / ERROR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "run_id": result.run_id,
                "snapshot_id": result.snapshot_id,
                **asdict(failure),
            },
            ensure_ascii=False,
            default=str,
        )
        for failure in result.failures
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _item_failure(
    path: str, index: int, item: dict[str, object], stage: str, error: Exception
) -> NormalizationFailure:
    pno = item.get("productNo")
    code = item.get("code")
    title = item.get("title")
    name = (
        title.strip() if isinstance(title, str) and title.strip() else item.get("name")
    )
    if isinstance(error, ProductError):
        return NormalizationFailure(
            stage=stage,
            kind="data",
            reason=error.reason,
            path=path,
            index=index,
            product_no=pno if type(pno) is int else None,
            code=code if isinstance(code, str) else None,
            name=name if isinstance(name, str) else None,
            field=error.field,
            value=error.value,
            component_index=error.component_index,
        )
    return NormalizationFailure(
        stage=stage,
        kind="internal",
        reason=type(error).__name__,
        path=path,
        index=index,
        product_no=pno if type(pno) is int else None,
        code=code if isinstance(code, str) else None,
        name=name if isinstance(name, str) else None,
    )


def _transform_all(
    directory: Path, inspected: snapshots.Inspection, result: TransformResult
) -> list[CoffeeProduct]:
    catalog = snapshots.read_catalog(directory, inspected)
    links = normalize.index_catalog(catalog, result.failures)
    products: list[CoffeeProduct] = []
    roasteries: dict[str, str] = {}
    for outcome, resource, page in snapshots.read_categories(directory, inspected):
        source_indices = {ref.source_index for ref in outcome.references}
        for index, item in enumerate(normalize.detail_products(page)):
            result.total += 1
            stage = "link"
            try:
                entry = links.match(item, outcome.slug, source_indices)
                if entry is None:
                    continue
                stage = "select"
                roastery = normalize.select_roastery(entry.source)
                if roastery is None or not normalize.is_bean(entry.category):
                    result.excluded += 1
                    continue
                stage = "normalize"
                normalize.check_roastery(roastery, roasteries, entry.source)
                source = entry.to_source(
                    result.snapshot_id, resource.path, index, resource.url
                )
                products.append(normalize.coffee_product(source, roastery, item))
                roasteries[roastery.company] = roastery.name
            except Exception as error:  # noqa: BLE001 - isolate item failures
                result.failures.append(
                    _item_failure(resource.path, index, item, stage, error)
                )
    result.failures.extend(links.missing_details())
    result.transformed = len(products)
    return products


def run(
    snapshot_id: str, snapshot_root: Path = snapshots.DEFAULT_ROOT
) -> TransformResult:
    result = TransformResult(snapshot_id)
    inspected = snapshots.inspect(snapshot_root, snapshot_id)
    if inspected.status != "complete":
        result.failures.append(
            NormalizationFailure(
                stage="inspect",
                kind="input",
                reason=inspected.problem or inspected.status,
            )
        )
        return result

    logger.info(
        "transform_started",
        extra={"run_id": result.run_id, "context": {"snapshot_id": snapshot_id}},
    )
    try:
        products = _transform_all(snapshot_root / snapshot_id, inspected, result)
        if result.failures:
            return result
        if not products:
            result.failures.append(
                NormalizationFailure(
                    stage="select", kind="data", reason="no_coffee_products"
                )
            )
            return result
        postgres.replace(products)
        result.replaced = True
    except snapshots.ReadError as error:
        result.failures.append(
            NormalizationFailure(
                stage="read", kind="data", reason=error.reason, path=error.path
            )
        )
    except ProductError as error:
        result.failures.append(
            NormalizationFailure(
                stage="read",
                kind="data",
                reason=error.reason,
                path="catalog.json" if error.field.startswith("sources") else None,
                field=error.field,
            )
        )
    except postgres.StorageError as error:
        source = error.source
        result.failures.append(
            NormalizationFailure(
                stage=error.stage,
                kind="external_dependency",
                reason=error.code,
                path=source.path if source else None,
                index=source.index if source else None,
                product_no=source.product_no if source else None,
                code=source.code if source else None,
            )
        )
    except Exception as error:  # noqa: BLE001
        result.failures.append(
            NormalizationFailure(
                stage="transform", kind="internal", reason=type(error).__name__
            )
        )
    return result
