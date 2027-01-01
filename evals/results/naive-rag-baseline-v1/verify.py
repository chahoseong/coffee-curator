"""보존한 점수를 표준 라이브러리로 재계산한다. 모델과 서버에 연결하지 않는다."""

import csv
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATASET = HERE.parents[1] / "datasets" / "coffee-recommendation-v1.json"


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def check(condition, label):
    if not condition:
        raise ValueError(f"불일치: {label}")


def compare(record, label, **expected):
    for key, value in expected.items():
        saved = record[key]
        if isinstance(value, float):
            same = isclose(float(saved), value, rel_tol=0, abs_tol=1e-12)
        else:
            same = saved == value
        check(same, f"{label} {key} (기록 {saved}, 재계산 {value})")


def retrieval(experiment):
    config = experiment["retrieval"]
    raw = DATASET.read_bytes().replace(b"\r\n", b"\n")
    dataset = json.loads(raw)
    active = {
        item["id"]: item
        for item in dataset["items"]
        if item["metadata"].get("evaluation_status") != "deferred"
    }
    total = len(dataset["items"])
    n = len(active)
    compare(
        config,
        "dataset",
        dataset_sha256=hashlib.sha256(raw).hexdigest(),
        dataset_version=dataset["version"],
        snapshot_id=dataset["snapshot_id"],
        total_items=total,
        target_items=n,
        deferred_items=total - n,
        top_k=5,
    )
    check(experiment["experiment"]["itemCount"] == n, "itemCount")
    with (HERE / "retrieval.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(
        len(rows) == n and {r["question_id"] for r in rows} == active.keys(), "문항 ID"
    )

    general, comparison, first, hits = [], [], [], []
    precision, recall = [], []
    for row in rows:
        q = row["question_id"]
        item = active[q]
        relevant = set(item["expected_output"]["reference_context_ids"])
        base = set(item["metadata"]["comparison_product_ids"])
        found = {row[f"rank_{k}"] for k in range(1, 6)}
        check(row["status"] == "ok" and len(found) == 5 and "" not in found, q)
        overlap = len(found & relevant)
        hits.append(bool(overlap))
        if base:
            first.append(row["rank_1"] in base)
            success = base <= found and bool(found & (relevant - base))
            comparison.append(success)
        else:
            success = bool(overlap)
            general.append(success)
        precision.append(overlap / len(found))
        recall.append(overlap / len(relevant))
        compare(
            row,
            q,
            retrieval_success_at_5=float(success),
            context_precision_at_5=precision[-1],
            context_recall_at_5=recall[-1],
        )

    successes = sum(general) + sum(comparison)
    for name, value in {
        "retrieval_success_rate_at_5": successes / n,
        "context_precision_at_5_macro": mean(precision),
        "context_recall_at_5_macro": mean(recall),
    }.items():
        compare(
            experiment["scores"][name],
            name,
            value=value,
            target_count=n,
            valid_count=n,
            deferred_count=total - n,
            succeeded_count=n,
            retrieval_failed_count=0,
            generation_failed_count=0,
        )
        print(f"{name} = {value:.6f}")
    print(
        f"검색 성공 {successes}/{n}, 일반 {sum(general)}/{len(general)}, "
        f"비교 {sum(comparison)}/{len(comparison)}, 기준 상품 1위 {sum(first)}건"
    )
    print(f"관련 문서 1개 이상 {sum(hits)}/{n} ({sum(hits) / n:.2%})")
    return set(active)


def correspondence(q, attempt):
    extracted = Counter(attempt["extracted_ids"])
    judged = Counter(attempt["verdict_ids"])
    compare(
        attempt,
        q,
        extracted_statement_count=extracted.total(),
        verdict_count=judged.total(),
    )
    missing, extra = extracted - judged, judged - extracted
    for key, diff in [
        ("missing_statements", missing),
        ("unexpected_statements", extra),
    ]:
        check(set(attempt.get(key, {})) == set(map(str, diff)), f"{q} {key}")
    if not missing and not extra:
        return None
    if missing and extra:
        return "statement_verdict_mismatch"
    return "missing_verdicts" if missing else "unexpected_verdicts"


def faithfulness(run_id, rows, summary, validated):
    scored, incomplete, retried = {}, set(), set()
    calls = 0
    print(f"\n{run_id}")
    for q, attempts in rows.items():
        check(1 <= len(attempts) <= (2 if validated else 1), q)
        for index, a in enumerate(attempts, 1):
            calls += a["llm_calls"]
            if validated:
                compare(a, q, attempt=index, is_retry=index > 1)
                reason = correspondence(q, a)
                if reason:
                    compare(
                        a, q, status="failed", stage="judge_validate", reason=reason
                    )
                else:
                    compare(a, q, status="scored")
            if "verdicts" in a:
                bits = a["verdicts"]
                check(set(bits) <= {0, 1} and len(bits) == a["verdict_count"], q)
            if a["status"] == "failed":
                check("score" not in a and a["reason"] and a["stage"], q)
                print(f"  {q} #{index} {a['reason']}")
                continue
            check(a["status"] == "scored" and index == len(attempts), q)
            bits = a["verdicts"]
            scored[q] = sum(bits) / len(bits)
            compare(a, q, faithful_count=sum(bits), score=scored[q])
            if not validated and a["statement_count"] != len(bits):
                incomplete.add(q)
                print(
                    f"  {q} 추출 {a['statement_count']}, 판정 {len(bits)}, 지지 {sum(bits)}"
                )
        if len(attempts) == 2:
            retried.add(q)
            if q in scored:
                print(f"  {q} 재시도 성공 {scored[q]:.6f}")

    macro = mean(scored.values())
    failed = rows.keys() - scored.keys()
    compare(
        summary,
        run_id,
        target_count=len(rows),
        valid_count=len(scored),
        failed_count=len(failed),
        unscoreable_count=0,
        missing_input_count=0,
        total_llm_calls=calls,
        macro=macro,
    )
    print(
        f"  macro = {macro:.6f}, 채점 {len(scored)}/{len(rows)}, "
        f"실패 {sorted(failed)}, 기록된 호출 {calls}"
    )
    if validated:
        first_failed = {
            q for q, items in rows.items() if items[0]["status"] == "failed"
        }
        check(first_failed == retried, "첫 시도 실패 문항과 재시도 문항")
        recovered = retried & scored.keys()
        compare(
            summary,
            run_id,
            initial_valid_count=len(rows) - len(first_failed),
            initial_failed_count=len(first_failed),
            retry_eligible_count=len(first_failed),
            retried_count=len(retried),
            retry_succeeded_count=len(recovered),
            retry_failed_count=len(retried - recovered),
        )
        print(
            f"  재시도 {len(retried)}, 복구 {len(recovered)}, 최종 실패 {len(retried - recovered)}"
        )
    else:
        subset = [v for q, v in scored.items() if q not in incomplete]
        print(f"  개수 불일치 제외 시 {len(subset)}건 평균 {mean(subset):.6f}")
    return set(scored)


def main():
    experiment = read_json("experiment.json")
    active = retrieval(experiment)
    runs = read_json("faithfulness.json")
    check(runs.keys() == experiment["faithfulness"].keys(), "답변 평가 실행 ID")
    initial, revised = sorted(runs)
    valid = {}
    for run_id in (initial, revised):
        check(runs[run_id].keys() == active, run_id)
        summary = experiment["faithfulness"][run_id]
        valid[run_id] = faithfulness(run_id, runs[run_id], summary, run_id == revised)
    excerpts = read_json("examples.json")["verdict_excerpts"]
    check(excerpts["eval_run_id"] == revised, "판정 발췌")
    for q, examples in excerpts["items"].items():
        bits = runs[revised][q][-1]["verdicts"]
        for e in examples:
            check(bits[e["position"] - 1] == e["verdict"], f"{q} 판정 발췌")
    print(f"\n두 실행 모두 채점된 문항 {len(valid[initial] & valid[revised])}건")
    print("문항별 점수와 실행별 집계가 모두 일치합니다.")


if __name__ == "__main__":
    main()
