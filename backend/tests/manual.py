"""Run the browser checklist in docs/testing.md with synthetic data on loopback."""

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from fastapi import FastAPI

from coffee_curator.bootstrap import Runtime
from coffee_curator.tracing import Trace
from coffee_curator.understanding.models import ModelResponse, UnderstandingError
from coffee_curator.web.app import create_app
from tests.fixtures.curation import (
    GUIDE,
    FakeHub,
    bean,
    catalog,
    choice,
    claim,
    draft,
    response,
)

CHECKOUT = Path(__file__).resolve().parents[2]


class ScenarioHub(FakeHub):
    """Use explicit scenario tags so a tester can repeat any journey."""

    retry_pending = False
    second_reading_failed = False

    def understand(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        if "[추천 오류]" in user_prompt and not self.retry_pending:
            self.retry_pending = True
            raise UnderstandingError("understand_llm", "http_error", status=503)
        self.retry_pending = False
        if "[정보 부족]" in user_prompt:
            item = claim(
                "missing_info",
                epistemic_type="uncertain",
                question="어떤 맛을 좋아하세요?",
            )
        elif "[조건 불일치]" in user_prompt:
            item = claim("required", conditions={"grams": 200, "max_price": 5000})
        else:
            item = claim(signals={"keywords": ["고소한"]})
        return ModelResponse(json.dumps(response(item)))

    def complete_json(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        context = json.loads(user_prompt)
        if "bean" in context:
            time.sleep(1.5)  # Leave time to open the original before the guide arrives.
            name = context["bean"]["name"]
            if name.startswith("원두 2") and not self.second_reading_failed:
                self.second_reading_failed = True
                return ModelResponse("invalid guide")
            return ModelResponse(
                json.dumps({**GUIDE, "title": f"{name}의 고소한 여운"})
            )
        second = {
            **choice("11:2"),
            "title": "묵직한 견과류 향",
            "reason": "고소한 견과류 향이 오래 남아요.",
            "experience": "묵직한 여운",
        }
        return ModelResponse(
            json.dumps(
                {
                    **draft(choice(), second),
                    "mode": "peers",
                    "summary": "[수동 검증용 가상 상품] 곡물의 가벼운 고소함과 견과류의 묵직한 여운을 비교해 보세요.",
                }
            )
        )


class ManualRuntime(Runtime):
    def trace(self) -> Trace:
        return Trace(directory=self.readings.parent / "runs")


def manual_app(folder: Path) -> FastAPI:
    public = folder / "frontend"
    public.mkdir()
    for name in ("index.html", "app.js", "styles.css"):
        shutil.copyfile(CHECKOUT / "frontend" / name, public / name)
    items = catalog(
        bean(body=2), bean(2, story="고소한 견과류 향과 묵직한 여운", body=4)
    )
    for pid, item in items.items():
        page = f"seller-{item.product.source.code}.html"
        (public / page).write_text(
            f'<!doctype html><meta charset="utf-8"><title>검증용 판매 페이지</title>'
            f"<h1>검증용 판매 페이지</h1><p>로스터리 · {item.sale_name} · 100g / 200g</p>",
            encoding="utf8",
        )
        source = replace(item.product.source, page_url="/" + page)
        items[pid] = replace(item, product=replace(item.product, source=source))
    pipeline = ScenarioHub().pipeline(
        items, knowledge_dir=CHECKOUT / "knowledge/coffee"
    )
    service = ManualRuntime(pipeline, readings=folder / "readings")
    return create_app(service, frontend=public)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="coffee-curator-browser-") as root:
        uvicorn.run(manual_app(Path(root)), host="127.0.0.1", port=8018)
