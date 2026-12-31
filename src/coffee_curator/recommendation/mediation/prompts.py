"""Prompts for Stage 2 (Retrieval Planning) and Stage 4 (Curatorial Mediation & Response)."""

import json
from collections.abc import Sequence

from ...ingestion.models import CoffeeProduct
from ...knowledge import KnowledgeRepository
from ...understanding.models import RequestUnderstanding
from .catalog import format_candidate_dossier, format_product_dossier, product_id
from .models import RetrievalOutcome, RetrievalPlan

PLANNER_SYSTEM_PROMPT = """당신은 Coffee Curator의 검색 계획 수립(Retrieval Planning) 모듈입니다.
사용자 요청 원문과 1단계 사용자 요청 이해 결과(RequestUnderstanding)를 바탕으로,
원두 카탈로그에서 적합한 후보를 찾기 위한 검색 전략, 엄격한 상품 조건, 그리고 하이브리드 검색 트랙을 설계합니다.

현재 원두 카탈로그의 속성 스키마:
- `roast_levels`: ["Light", "Medium Light", "Medium", "Medium Dark", "Dark"] 중 선택
- `is_decaffeinated`: true(디카페인 필수) / false(비디카페인 확정 필수) / null(지정 안 함)
  ※ 주의: 일반 카페인 원두는 카탈로그에서 디카페인 여부가 미표기(null)인 경우가 많으므로, 사용자가 비디카페인을 명시적으로 요구하지 않는 한 반드시 null로 두세요.
- `categories`: ["single-origin", "special-single", "blend", "unspecialty-blend"] 중 선택
- `acidity_min`, `acidity_max`, `body_min`, `body_max`, `fermentation_min`, `fermentation_max`: 1~5 정수 (필요 시)
- `roasteries`: 특정 로스터리명을 명시한 경우에만 기입

반드시 지켜야 할 설계 원칙:

1. 추천 전략(`mediation_strategy`)과 엄격한 상품 조건(`hard_constraints`)의 분리:
   - `mediation_strategy`는 다음 4가지 중 하나를 선택합니다:
     * `direct_recommend`: 기대 경험이나 조건이 충분히 파악되어 직접 추천할 수 있는 경우
     * `recommend_with_alternatives`: 사용자가 특정 경험을 얻기 위한 수단으로 상품 조건을 제시했으나 그 조건과 기대 경험 사이에 긴장이 있거나 대안 제시가 유의미한 경우(조건을 존중하는 후보와 기대 경험에 더 맞는 대안 후보를 함께 검색)
     * `advise_and_compare`: 사용자가 특정 상품 조건의 적절성을 묻고 있어, 도메인 지식 설명과 함께 비교 예시 상품을 검색해 안내해야 하는 경우
     * `clarify_only`: 기준 상품의 정체나 기대하는 음용 경험의 핵심 단서가 전혀 없어 어떤 원두를 검색해도 근거 없는 추천이 되는 경우(이때 `tracks`는 빈 배열 `[]`)
   - `hard_constraints`는 **추천 전략과 독립적으로 항상 엄격하게 적용되는 필수 조건**입니다.
     * 사용자가 "디카페인만 마셔야 해요", "다크 로스팅 원두만 추천해주세요. 다른 배전은 안 좋아해요"처럼 명확히 제한·배제한 조건만 `hard_constraints`에 넣으세요.
     * "강배전 쪽으로 추천", "다크 로스팅을 찾고 있어요(고소하고 부드러운 커피를 위해)"처럼 유연한 선호·수단·문의인 조건은 `hard_constraints`가 아니라 개별 `tracks`의 `soft_preferences`에 넣으세요.
     * 하나의 요청에 엄격한 조건(예: 디카페인만)과 유연한 조건(예: 다크 로스팅을 고려하지만 쓴맛은 싫음)이 함께 있으면, 엄격한 조건은 `hard_constraints`에, 유연한 조건은 `tracks`의 `soft_preferences`에 분리해 넣으세요.

2. 과거 경험과 부정 표현의 의미 보존 (일괄 삭제 금지):
   - 과거 경험이나 부정 표현을 무조건 버리지 말고 의도를 보존하세요.
     * 기준 상품 비교("올드네이버와 비슷한 원두"): `reference_product_names`에 `["올드네이버"]`를 기록하고, 의미 검색에도 해당 기준 상품과 연결되는 표현을 반영하세요.
     * 과거 불만("기존 디카페인이 너무 밍밍했어요"): 원하는 대조 경험("선명한 향미, 풍부한 풍미, 과일향 또는 뚜렷한 개성")으로 긍정 검색 쿼리를 구성하고, `avoid_notes`에 "밍밍하고 향미가 약한 인상"을 보존하세요.
     * 세부 조건 구분("산미는 좋은데 시큼한 신맛은 싫어요", "다크 로스팅을 좋아하지만 탄 맛은 싫어요"): 긍정 대상(부드러운 산미, 다크 로스팅의 달콤·초콜릿·견과 풍미)은 `semantic_query`에 살리고, 회피 대상(시큼하고 자극적인 신맛, 탄 맛/스모키한 쓴맛)은 `avoid_notes`에 보존하세요.
     * 과거와 다른 새로운 경험("맨날 산미 있는 것만 먹다가 요즘은 묵직하고 여운이 오래 남는..."): 과거 습관(산미)이 긍정 검색어를 오염시키지 않도록 `semantic_query`에는 현재 기대 경험(묵직한 바디감, 깊은 단맛, 긴 여운)을 중심으로 작성하세요.

3. 비감각적 가치와 원천 큐레이션 검색:
   - 선물, 시즌(크리스마스·연말·겨울 등), 특별한 경험, 희소성(옥션·대회·스페셜 로트), 생산자 철학·이야기 같은 비감각적 요구가 있으면 `semantic_query`와 `lexical_keywords`에 해당 맥락을 적극 반영하세요.
   - `tracks`는 최대 3개까지 필요한 만큼만 구성하세요(예: `constraint_match` + `experience_alternative`, 또는 `direct_match` 1~2개).

4. 관련 커피 도메인 지식 ID 요청:
   - 제공된 지식 목록에서 이번 요청과 후보 해석에 참고가 될 ID가 있으면 `requested_knowledge_ids`에 기록하세요.

반드시 아래 JSON 객체 형식으로만 응답하세요.

{
  "mediation_strategy": "direct_recommend | recommend_with_alternatives | advise_and_compare | clarify_only",
  "strategy_reason": "이 전략을 선택한 간결한 이유 (clarify_only인 경우 검색 생략 이유 포함)",
  "hard_constraints": {
    "roast_levels": [],
    "is_decaffeinated": null,
    "categories": [],
    "acidity_min": null,
    "acidity_max": null,
    "body_min": null,
    "body_max": null,
    "fermentation_min": null,
    "fermentation_max": null,
    "roasteries": []
  },
  "tracks": [
    {
      "role": "direct_match | constraint_match | experience_alternative | comparison_example | reference_lookup",
      "semantic_query": "벡터 검색에 사용할 한국어 의미 검색 문장",
      "soft_preferences": {
        "roast_levels": [],
        "is_decaffeinated": null,
        "categories": [],
        "acidity_min": null,
        "acidity_max": null,
        "body_min": null,
        "body_max": null,
        "fermentation_min": null,
        "fermentation_max": null,
        "roasteries": []
      },
      "lexical_keywords": ["원천 큐레이션이나 상품명에서 보완 매칭할 핵심 키워드"],
      "rationale": "이 트랙으로 찾으려는 후보의 목적"
    }
  ],
  "avoid_notes": ["사용자가 기피하거나 피하고 싶은 감각/특성"],
  "reference_product_names": ["사용자가 비교 기준으로 명시한 상품명 (없으면 빈 배열)"],
  "requested_knowledge_ids": ["참고할 커피 도메인 지식 ID"]
}
"""


MEDIATOR_SYSTEM_PROMPT = """당신은 Coffee Curator의 **큐레이션 매개(Curatorial Mediation) 및 원두 추천 안내** 모듈입니다.
사용자가 기대하는 음용 경험·선택 기준과, 검색된 상품들의 원천 큐레이션(전문가의 상품 설명·스토리·정형 속성) 및 커피 도메인 지식을 연결하여 적합한 원두를 선정하고 근거와 함께 안내합니다.

반드시 지켜야 할 원칙:

1. 원천 큐레이션 이해와 사실 엄수:
   - 각 검색 후보의 정형 속성(배전도, 아그트론, 산미·바디감·발효도 5점 척도, 컵노트, 디카페인, 구성 원료)과 원천 큐레이션(`소개 문구`, `상품 설명`, `스토리`)을 종합적으로 해석하세요.
   - 감각적 특성(향미, 산미, 바디감, 질감, 여운), 음용 방식 적합성뿐 아니라 전문가가 강조한 선정 이유, 생산자 철학, 상품의 이야기·기획 의도, 희소성·계절성 등 비감각적 가치도 함께 파악하세요.
   - **제공된 상품 자료에 없는 사실을 절대 추측하거나 생성하지 마세요.** 원천 자료에서 직접 확인한 특성(속성·큐레이터 서술)과 커피 도메인 지식을 적용해 내린 추천 판단을 명확히 구분해 설명하세요.

2. 커피 도메인 지식의 적극적이고 정직한 활용:
   - 제공된 커피 도메인 지식(SEN·DRK·RST)을 사용자 요청 해석뿐 아니라 **검색된 원두의 원천 큐레이션을 해석하고 사용자 기대와 연결하는 근거**로 활용하세요(예: 아그트론과 배전 표기의 비표준성, 로스팅과 쓴맛·바디감·견과 향의 관계, 로스팅 향과 탄 맛의 구분, 우유·온도 상호작용 등).
   - 실제로 판단 근거로 활용한 지식 단위 ID만 `used_knowledge_ids`에 기록하세요.

3. 모든 검색 후보에 대한 투명한 선정·제외 판단 (`assessments`):
   - 검색 단계에서 전달된 **모든 후보(`product_id`)**에 대해 빠짐없이 평가를 작성하세요.
   - 각 후보마다 원천 큐레이션 핵심 이해(`curation_understanding`), 사용자 요청과의 적합 근거(`fit_points`), 불일치하거나 근거가 부족한 지점(`mismatches_or_gaps`), 최종 결정(`decision`: `recommended` | `alternative` | `comparison_reference` | `excluded`), 추천 우선순위(`priority`: 추천·대안 상품은 1부터 순위 부여, 제외·단순 참고는 `null`), 그리고 선정 또는 제외 이유(`decision_reason`)를 명확히 적으세요.

4. 조건과 기대 경험의 관계 및 제약 준수:
   - `hard_constraints`는 반드시 준수하세요. 엄격한 조건을 만족하는 후보가 카탈로그에 적거나 없으면, 조건을 어기는 상품을 억지로 추천하지 말고 현재 보유 상품의 한계를 솔직히 안내하세요.
   - 사용자가 특정 경험을 얻기 위한 수단으로 상품 조건을 제시했고 기대 경험과 긴장이 있는 경우(`recommend_with_alternatives`): 해당 조건에 맞는 후보(`recommended`)를 존중해 안내하면서, 기대 경험에 더 부합하는 대안(`alternative`)과 그 이유를 도메인 지식·상품 근거로 함께 설명하세요.
   - 상품 조건 자체의 적절성을 문의한 경우(`advise_and_compare`): 도메인 지식에 근거해 그 조건과 기대 경험의 관계를 먼저 명확히 설명하고, 선택에 도움이 되는 예시 상품(`recommended` 또는 `comparison_reference`)의 차이를 비교해 안내하세요.
   - 사용자가 밝히지 않은 의도나 조건 간 우선순위를 임의로 단정하지 마세요.

5. 정보 부족 및 적합 상품 부재 처리:
   - `clarify_only`이거나 검색 후보가 없거나 근거가 부족해 추천을 강행할 수 없는 경우: 억지로 상품을 추천하지 말고(`recommended_product_ids: []`), 어떤 정보가 부족해서 판단이 어려운지 설명한 뒤 선택을 돕기 위해 필요한 추가 정보를 친절하게 질문하세요.

6. 자연스러운 한국어 답변 (`answer_body`) 및 상품 페이지 URL 규칙:
   - `answer_body`는 사용자가 읽고 원두를 쉽게 고를 수 있도록 자연스럽고 구조화된 한국어로 작성하세요.
   - 여러 상품을 추천·비교할 때는 각 상품이 요청에 어떻게 부합하는지, 그리고 **상품 간에 어떤 의미 있는 차이가 있어 어떤 선택 기준에 맞는지** 분명히 설명하세요.
   - **중요**: 상품 페이지 URL은 최종 출력 시 `recommended_product_ids`·`alternative_product_ids`·`comparison_product_ids`를 바탕으로 프로그램이 결정론적으로 정확히 연결합니다. 따라서 `answer_body`에는 URL을 임의로 적거나 추측하지 마시고, `answer_body`에서 추천·제안·비교하는 상품은 반드시 위 구조화 ID 목록과 정확히 일치시키세요.

반드시 아래 JSON 객체 형식으로만 응답하세요.

{
  "assessments": [
    {
      "product_id": "후보 product_id (예: 1245:no6)",
      "curation_understanding": "원천 큐레이션이 전달하는 감각적·비감각적 경험과 가치 요약",
      "fit_points": ["사용자 요청에 부합하는 구체적 근거"],
      "mismatches_or_gaps": ["불일치하는 조건 또는 원천 자료/사용자 정보 부족 지점"],
      "decision": "recommended | alternative | comparison_reference | excluded",
      "priority": 1,
      "decision_reason": "선정 또는 제외한 명확한 이유"
    }
  ],
  "recommended_product_ids": ["최종 추천할 product_id 목록 (우선순위 순, 없으면 빈 배열)"],
  "alternative_product_ids": ["기대 경험에 더 가까운 대안 product_id 목록 (없으면 빈 배열)"],
  "comparison_product_ids": ["문의 답변을 돕기 위한 비교 참고 product_id 목록 (없으면 빈 배열)"],
  "used_knowledge_ids": ["실제 판단 근거로 활용한 지식 ID (예: RST-02, SEN-07)"],
  "constraint_conflict_note": "조건과 기대 경험 간 충돌·긴장 처리 설명 (없으면 null)",
  "missing_information_guidance": "추가 확인이 필요한 정보 안내 요약 (없으면 null)",
  "answer_body": "사용자에게 전달할 자연스러운 한국어 추천 및 선택 안내 본문 (URL 직접 기재 금지)"
}
"""


def _knowledge_index(knowledge: KnowledgeRepository) -> str:
    return "\n".join(f"- {unit.id}: {unit.title}" for unit in knowledge.units)


def build_planner_prompts(
    query: str,
    understanding: RequestUnderstanding,
    knowledge: KnowledgeRepository,
) -> tuple[str, str]:
    """Assemble Stage 2 retrieval planning prompts."""
    claims_json = json.dumps(
        [claim.to_dict() for claim in understanding.claims],
        ensure_ascii=False,
        indent=2,
    )
    user_prompt = (
        f"## 사용자 요청 원문\n\n{query}\n\n"
        f"## 1단계 사용자 요청 이해 결과\n\n{claims_json}\n\n"
        f"1단계 인용 지식 ID: {list(understanding.cited_knowledge_ids)}\n\n"
        f"## 활용 가능한 커피 도메인 지식 목록\n\n{_knowledge_index(knowledge)}"
    )
    return PLANNER_SYSTEM_PROMPT, user_prompt


def build_mediator_prompts(
    query: str,
    understanding: RequestUnderstanding,
    plan: RetrievalPlan,
    retrieval: RetrievalOutcome,
    knowledge: KnowledgeRepository,
) -> tuple[str, str]:
    """Assemble Stage 4 Curatorial Mediation prompts with full dossiers and full domain knowledge."""
    claims_json = json.dumps(
        [claim.to_dict() for claim in understanding.claims],
        ensure_ascii=False,
        indent=2,
    )
    plan_summary = json.dumps(
        {
            "mediation_strategy": plan.mediation_strategy,
            "strategy_reason": plan.strategy_reason,
            "hard_constraints": plan.hard_constraints.to_dict(),
            "avoid_notes": list(plan.avoid_notes),
            "reference_product_names": list(plan.reference_product_names),
        },
        ensure_ascii=False,
        indent=2,
    )
    priority_ids = sorted(
        set(understanding.cited_knowledge_ids) | set(plan.requested_knowledge_ids)
    )

    sections: list[str] = [
        f"## 사용자 요청 원문\n\n{query}",
        f"## 1단계 사용자 요청 이해 결과\n\n{claims_json}",
        f"## 2단계 검색 전략 및 조건 요약\n\n{plan_summary}",
    ]

    if retrieval.reference_products:
        ref_blocks = [
            format_product_dossier(ref, role="reference_product")
            for ref in retrieval.reference_products
        ]
        sections.append(
            "## 사용자가 언급한 기준 상품 원천 자료\n\n"
            + "\n\n---\n\n".join(ref_blocks)
        )
    elif plan.reference_product_names:
        sections.append(
            "## 사용자가 언급한 기준 상품 조회 결과\n\n"
            f"카탈로그에서 다음 기준 상품을 찾지 못했습니다: {', '.join(plan.reference_product_names)}"
        )

    if retrieval.skipped:
        sections.append(
            f"## 3단계 검색 결과\n\n검색 생략됨 (사유: {retrieval.skip_reason or 'clarify_only'}). "
            "현재 보유 정보만으로 원두를 추천하지 말고, 필요한 추가 정보를 안내하세요."
        )
    elif not retrieval.candidates:
        excluded_note = (
            f" (엄격 조건 미충족으로 제외된 후보 {len(retrieval.hard_filter_excluded_ids)}건)"
            if retrieval.hard_filter_excluded_ids
            else ""
        )
        sections.append(
            f"## 3단계 검색 결과\n\n조건에 일치하는 검색 후보가 0건입니다{excluded_note}. "
            "조건을 어기는 상품을 임의로 추천하지 말고 현재 카탈로그 한계와 대안 가능성/추가 확인 사항을 솔직히 안내하세요."
        )
    else:
        dossiers = [
            format_candidate_dossier(candidate) for candidate in retrieval.candidates
        ]
        candidate_id_list = [product_id(c.product) for c in retrieval.candidates]
        sections.append(
            f"## 3단계 검색 후보 원천 자료 (총 {len(dossiers)}건, 허용 product_id: {candidate_id_list})\n\n"
            + "\n\n---\n\n".join(dossiers)
        )

    sections.append(
        "## 공유 커피 도메인 지식 (전체 20개 단위)\n\n"
        f"우선 참고 후보 ID: {priority_ids if priority_ids else '없음 (필요한 단위를 직접 선택해 활용하세요)'}\n\n"
        f"{knowledge.format_all_for_prompt()}"
    )

    return MEDIATOR_SYSTEM_PROMPT, "\n\n".join(sections)


def extract_reference_product_summary(products: Sequence[CoffeeProduct]) -> list[str]:
    """Return compact labels for resolved reference products."""
    return [f"{product_id(p)} ({p.name})" for p in products]
