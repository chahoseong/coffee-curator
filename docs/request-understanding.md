# 공통 요청 이해와 단계별 검증 기록

2027년 1월 1일 로컬 환경에서 확인했다. [실행 안내](../README.md)와 [이전 구현 기록](first-recommendation.md)을 함께 참고한다.

## 요청 하나가 전달되는 경로

[요청 이해](../backend/src/coffee_curator/understanding/service.py)는 웹·`curate`·`understand`·`evaluate-understanding`에서 같은 모델 어댑터, 프롬프트, 커피 지식 및 파서를 사용한다. 기본 설정은 `HUB_CHAT_MODEL`, 온도 0, 최대 출력 4,096토큰이다. 평가 문항의 정답이나 작성 배경은 요청 이해 모델에 전달하지 않는다.

`request-units-v1`은 하나의 요청을 여러 주장으로 표현한다. 같은 요구에 속한 주장들은 `unit`으로 묶인다. `id`는 검색과 평가에서 개별 주장을 추적하기 위해 출력 순서대로 붙인다. 한 문장에 담긴 취향과 그 해석의 확실성이 다르므로 두 주장은 별도로 판정한다.

| 항목 | 역할 |
| --- | --- |
| `statement`, `evidence_quotes`, `reasoning`, `knowledge_ids` | 사용자 맥락, 원문 구절, 판단 근거와 도메인 지식의 연결 |
| `epistemic_type`, `aspect` | 직접 밝힌 내용·해석 후보·불확실성의 구분과 조건의 역할 |
| `conditions`, `signals`, `reference` | 상품 속성과 판매 옵션, 검색할 경험과 키워드·상대 비교, 기준 상품명과 포함 정책 |
| `missing_info_cause`, `question` | 불확실한 이유와 진행 전에 꼭 필요한 질문의 구분 |

[검색 계획](../backend/src/coffee_curator/recommendation/search/planning.py)은 사용자 원문에서 조건이나 상품명을 다시 추출하지 않는다. 예를 들어 모델이 고소함을 선호로, 견과류와 초콜릿을 해석 후보로 기록하면 각각의 단서로 검색한다. 해석 후보와 수단은 적격성에 영향을 주지 않는다. 문의·허용·과거 경험·상충 가능성·불확실성은 큐레이션 매개에 전달한다. 추가 질문이 있거나 필수 조건을 한 검색에 적용할 수 없으면 추천을 보류한다.

- **적격성**은 판매 가능한 옵션과 원천 큐레이션이 있는 상품 중 `explicit + required`의 조건을 모두 확인할 수 있는 상품으로 한정한다. 한 봉지 중량과 가격은 같은 옵션에서 확인하고 환산 단가는 별도 필드로 처리한다.
- **기준 상품**은 판매 종료 상품까지 조회한다. `exclude`는 비교에만 쓰고 `include`는 적격할 때 후보 자리를 확보하고 최종 포함을 검사한다. `neutral`은 후보 자리를 예약하지 않는다. `like_reference`가 있을 때만 실제 컵 노트를 검색어로 가져온다.
- **후보 검색**은 기본 8개와 원문 분량 한도 안에 모두 들어오면 전부 전달한다. 넘으면 직접 표현과 해석 후보의 순위 목록에서 번갈아 후보를 가져온다. 정형 속성, 키워드 일치 위치, 의미 검색 순위를 사용한다. 기피 주장의 일치는 우선순위를 낮추고 기피 주장을 긍정 벡터 질의로 보내지 않는다. 의미 검색이 필요한 경우 중복 질의를 제거해 한 번에 임베딩한다.
- **큐레이션 매개**는 같은 요청 이해 결과 전체, 기준 상품, 후보별 실제 옵션과 원천 큐레이션, 확인 가능한 인용 지식을 사용한다. 알 수 없는 지식 ID는 요청 이해에 남기고 지식 본문을 꾸며 넣지 않는다. 모델이 추천 보류, 우선 추천 또는 대등한 선택지를 결정한다.
- **검증**은 상품명·로스터리의 유일한 일치, 중복과 선택 수, 기준 상품 포함, 해당 상품의 원문 인용 및 지식 키를 검사한다. 사실 정보만 인용한 카드에 원문을 붙이거나 일부 카드를 삭제해 비교를 다시 쓰지 않는다. 잘못된 결과는 전체 보류한다. 인용 키가 실제 존재해도 그 문장이 모든 설명을 뒷받침하는지는 보장하지 않는다.

### 주장의 역할과 검색 입력

| 요청 이해 결과 | 검색에서 하는 일 |
| --- | --- |
| `explicit + required` | `conditions`로 적격 상품과 판매 옵션을 한정한다. 필수 조건이 비었거나 서로 충돌하면 검색을 보류한다. |
| `explicit + preference / goal / drinking_context` | `direct`로 검색한다. 음용 방식은 별도 주장의 `signals`에 담는다. 예를 들어 드립은 선호에 맞는 후보를 찾는 단서다. |
| `explicit + means`, `inferred + domain_interpretation` | `hypothesis`로 검색한다. 상품 조건과 관능 특성은 이 해석 후보와 일치하는지 확인하는 데 쓴다. |
| `explicit + avoidance` | 상품 조건, 관능 특성, 키워드가 일치하면 기피 감점에 반영한다. 키워드가 없으면 `signals.experience` 전체를 직접 대조한다. 기피 주장은 임베딩과 긍정 순위 목록에서 제외한다. |
| `explicit + reference` | `reference.name`으로 상품을 찾고 `policy`를 적용한다. 기준 상품의 `conditions`를 선호로 옮기지 않는다. `lower / higher`는 실제 기준값이 있을 때, `like_reference`는 실제 컵 노트가 있을 때만 적용한다. |
| `experience`, `permission`, `inquiry`, `conflict`, `missing_info` | 과거 경험, 허용, 문의, 상충 가능성, 불확실성은 큐레이션 매개에 남긴다. `question`이 있거나 확인할 수 없는 필수 조건인 `unsupported`이면 추천을 보류한다. |

긍정 질의는 `signals.experience`와 키워드를 합쳐 의미 검색에 쓰고 키워드는 직접 대조에도 쓴다. 선호·목적·음용 맥락·도메인 해석 후보에 구조화된 단서가 전혀 없으면 모델의 `statement`를 의미 검색에 쓴다. 기피 대상은 `statement`나 원문에서 추출하지 않는다. `reasoning`, `evidence_quotes`, `knowledge_ids`는 검색어를 만드는 데 쓰지 않는다.

한 주장의 상품 조건은 함께 대조한다. 환산 단가의 `per_grams`는 같은 주장에 `max_price`가 필요하다. 금액이 같아도 한 봉지 가격과 환산 단가는 한 필터로 합칠 수 없다. 선호·기피·해석 후보의 가격과 용량은 필수 조건을 통과한 옵션에서만 대조한다. 예를 들어 200g이 필수일 때 100g 가격으로 예산 선호를 충족할 수 없다.

## 실행 기록 확인

루트의 `.cache/curator/runs/<실행 ID>.json`에서 확인한다. 요청과 모델 응답이 포함되므로 외부 공유 전에 검토한다.

| 확인할 질문 | 기록 |
| --- | --- |
| 모델이 어떤 조건을 읽었나? | `understanding.output.claims`, `unknown_knowledge_ids`, `understanding.prompt_sha256`, 형식 오류 시 `understanding.invalid_field` |
| 주장을 어디에 사용했고 무엇이 부족했나? | `planning.claim_usage`의 `claim_id`, `unit`, `uses`, `issues`, `fallback` |
| 실제 검색 입력은 무엇인가? | `planning.required_claims`, `conditions`, `resolved_reference`, `queries`의 `claim_id`, `source`, `text`, `keywords`, `signals` |
| 어떤 상품이 왜 빠졌나? | `search.excluded`, `eligible`, `selected`, 순위 계산 시 `matches`, `ranking_claims`, `semantic_claims`, `avoidance_claims`, `rankings`, `avoidance_hits`, `semantic.rank_distance` |
| 추천 모델이 무엇을 받았고 인용했나? | `mediation.input`, `mediation.output`, `validation.resolved_cards`, `validation.presented_evidence` |
| 어느 단계에서 중단됐나? | `failure.stage`, `failure.reason`, 해당 단계의 입력과 오류. 정상적인 질문·후보 없음은 `result.mode`에서 확인 |

`uses`의 `mediation_only`는 의도적인 검색 제외다. `issues`는 필드별로 남는다. 예를 들어 `signals.body`에 `no_resolved_reference`가 있으면 기준 상품을 특정하지 못했고, `missing_reference_value`이면 상품은 찾았지만 바디감 수치가 없었다. 같은 주장의 다른 단서는 사용할 수 있다. `unsupported_role`은 출력 규격과 다른 역할 조합을 뜻한다. 원래 주장은 평가와 큐레이션 매개를 위해 보존한다.

`search.mode`가 `all` 또는 `none`이면 순위 계산을 생략한다. 순위를 계산했다면 `matches`에서 주장 ID에 대응하는 빈 객체는 직접 일치가 0건이라는 뜻이다. 의미 검색에 실제로 반영된 주장은 `semantic_claims`에 남는다. 의미 검색 설정은 `search.config.semantic`, 실패 원인은 `search.vector_failure`로 확인한다.

다음 PowerShell 명령으로 외부 호출 없이 저장된 실행을 확인할 수 있다. 아래 과거 실행에는 보완 후 추가한 기록 항목이 없다.

```powershell
$run = Get-Content -Raw -Encoding utf8 .cache/curator/runs/f86e802fbdf347a9928bceefb1f2802a.json | ConvertFrom-Json
$run.understanding.output.claims | Format-List
$run.planning.claim_usage | Format-Table claim_id, aspect, uses, issues, fallback
$run.planning.queries | Format-Table claim_id, unit, source, text
$run.search.selected
$run.validation
$run.failure
```

## 실제 웹 검증

기준 커밋 `7200f30`의 미커밋 작업으로 실행했다. 스냅샷은 `20261224T081323Z-6d8c92a8d1ff4636a0c05e92df0545ad`이며 상품 118개 중 별도 조건이 없을 때 적격 상품은 84개였다. 모델은 `exaone-4.0-32b`와 `bge-m3`다. 시간은 서버의 `elapsed_ms`로 측정했으며 네트워크와 호출 간격 대기를 포함한다.

### 강배전 문의

> 진한 커피를 좋아하는데 쓴맛은 부담스러워요. 강배전을 고르면 될까요?

실행 `a585196e803d4aa0b3abacd765c01dea`에서 25.356초가 걸렸다. 요청 이해 12.719초, 임베딩 0.682초, 큐레이션 매개 11.459초였다.

1. 모델은 진한 커피 선호와 쓴맛 기피, 해석 후보 두 개를 출력했다. 강배전의 적절성은 해석 후보로만 표현했고 `inquiry`를 누락했다. 지식 단위 대신 `SRC-09`, `SRC-04`, `SRC-06`을 인용해 매개 단계에 전달할 지식 본문이 없었다.
2. 강배전 필터 없이 84개 중 8개를 선택했다. 모델이 기피 주장에 기피 키워드를 생략하고 해석 후보의 긍정 검색어에 ‘쓴맛’을 넣어 해당 단어가 질의에 들어갔다. 검색 단계에서 방향을 다시 판단하지 않았다.
3. 올드네이버, 클라리멘토 #307과 #250을 추천했다. 올드네이버는 `D2`와 `F2`를 인용했다. 실제 로스팅은 **Dark #65**인데 요약은 중간 로스팅 블렌드를 권했다. ‘쓴맛 없이’라는 표현도 원문만으로 뒷받침하기 어렵다.
4. 올드네이버 해설을 6.159초에 새로 생성했다. 실행은 `d53602c30f9740bcb62e3ae2cd50e39a`다. 도슨트 해설, 전문가의 원문 전체와 200g·500g·1kg 옵션을 확인했다.

#### 검색 계획 보완 후 로컬 재생

저장된 주장, 같은 스냅샷의 상품 118개와 당시의 의미 검색 순위를 사용했다. 원래 실행 기록은 그대로 두었다. 외부 모델을 호출하거나 추천문을 새로 생성하지 않았다.

- **2번 기피 주장**에는 `signals.experience`로 ‘쓴맛 기피 경험’만 있었다. 기존 프로그램은 기피 문구를 긍정 임베딩에서 제외한 뒤 직접 대조에도 넘기지 않아 주장 자체가 검색 계획에서 빠졌다. 이제 `missing_avoidance_keywords`와 `experience_as_keyword`를 기록하고 문구 전체를 기피로 대조한다.
- **3번 해석 후보**의 긍정 키워드 ‘쓴맛’은 모델 출력에 있었다. 프로그램은 이를 삭제하거나 방향을 바꾸지 않았다. 3번의 직접 일치 6건은 모두 ‘진한’이었다.
- 2번 문구와 직접 일치한 상품은 84개 중 0개였다. 기피 감점은 여전히 모두 0이지만 이번에는 `avoidance_claims`에 2번이 있고 `matches["2"]`가 비어 있다. 긍정 질의와 선택된 8개 상품은 기존과 같았다. [회귀 테스트](../backend/tests/unit/recommendation/test_search_handoff.py)는 별도로 기피 문구가 실제 일치하는 상품만 감점되는 경우를 확인한다.

### 기준 상품 비교

> 플레이어의 고소함은 좋은데 에스프레소로 마실 때 좀 더 묵직한 다른 원두를 추천해줘.

실행 `524ea1a197a14cb485408eac642a318b`에서 12.076초가 걸렸다. 모델이 비교를 절대 조건 `body_min=4`로 바꾸고 정의되지 않은 `conditions.drinking_context`를 출력했다. 두 번째 주장의 필드 검증에서 중단했다. 검색과 추천은 실행하지 않았고 화면에 재시도와 실행 ID가 표시됐다.

> 플레이어도 포함해서 비슷한 원두 두 가지 추천해줘.

실행 `f86e802fbdf347a9928bceefb1f2802a`에서 18.265초가 걸렸다. 모델이 출력 규격의 예시 문구를 주장에 복사했다. 포함 요청이 근거 설명에는 있지만 `reference`가 없어 상품명은 키워드로만 쓰였다. 플레이어는 후보 8개 중 마지막에 있었으나 매개 모델은 스티머스 #41과 #7만 골랐다. 두 카드가 각각 인용한 `S2`와 `S4`는 실제 원문에 있었다. 포함 정책이 출력되지 않아 검증 단계에서도 누락을 감지할 수 없었다.

### 디카페인 및 구매 연결

> 저녁에 마실 디카 페인 원두만 추천해줘. 200g 한 봉지에 2만 원 이내로, 고소하고 부드러운 맛이 좋아.

실행 `8b95fef66339461095e5f5eb8e3086b8`은 출력 규격을 정리하기 전 중간 프롬프트(`056f95321b11`)로 25.721초가 걸렸다. 위 세 요청과 최종 평가에는 `f822756ca4cd`를 사용했다. 이 문장은 최종 프롬프트로 재측정하지 않았다.

모델이 디카페인을 선호로 분류해서 200g과 2만 원만 필수로 적용됐다. 고소함과 부드러움의 해석에 사용한 `SEN-07`과 `SEN-08` 및 관련 검색어를 확인했다. 13개 중 8개를 비교해 클라리멘토 디카페인 13,000원과 올드네이버 12,500원을 추천했다. 요약은 둘을 디카페인으로 소개했지만 올드네이버의 디카페인 여부는 자료에서 확인되지 않는다. 클라리멘토의 캐시된 해설, 원문, 판매 옵션과 [실제 판매 페이지](https://unspecialty.com/product/detail.html?product_no=1148) 이동을 확인했다. 결제는 진행하지 않았다.

### 단계 분리 확인

외부 모델 호출 없이 올바른 구조화 값을 별도로 넣고 같은 DB를 조회했다. 플레이어는 스티머스 커피의 `1245:no5`로 식별됐다. 포함·미지정은 적격이고 제외는 비교에만 쓰였다. 유사한 컵 노트를 요청하면 밀크 초콜릿, 만다린, 구운 아몬드, 웰 밸런스가 검색어에 들어갔다. 디카페인 필수와 200g 한 봉지 2만 원 이내를 함께 적용하면 클라리멘토 디카페인 `1148:no17`만 남았다. 이 검사는 검색 계획과 적격성 판정만 독립적으로 실행했다. 웹 요청의 모델 출력은 변경하지 않았다.

## 평가 실행 및 해석

루트의 `.env`에 [실행 안내](../README.md)의 Hub 설정과 `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`가 필요하다. 로컬 Langfuse는 기존 `infra/langfuse/.env.langfuse`를 사용한다. 웹의 선택적 추적 설정과 별개로 평가 명령은 Langfuse에 실험을 기록한다. 다음은 검증에 사용한 v2 경로를 명시해 두 문항만 실행하는 명령이다. 정상 처리 시 문항마다 채팅 3회가 발생한다.

```powershell
docker compose -f infra/langfuse/compose.langfuse.yaml --env-file infra/langfuse/.env.langfuse up -d --wait
uv run --project backend --locked --env-file .env coffee-curator evaluate-understanding --dataset evals/datasets/coffee-request-understanding-v2.json --judge-config evals/judges/coffee-request-understanding-v2.json --limit 2
```

- 충실성 Judge는 기준 항목과 각 주장의 자연어·역할·구조화 값을 대조한다. 원문 요청, 인용 구절, 추론 근거와 지식 본문은 제공하지 않는다.
- 타당성 Judge는 사용자 원문, 각 주장의 같은 필드와 근거, 평가 문항 및 모델이 참조한 지식으로 판정한다. 두 Judge는 구조화 값이 문장과 충돌하는 경우도 판정한다. 기존 지표의 집계 방식과 이전 실험의 주장 복원 경로를 유지했다.
- [초기 연결 확인](http://localhost:3000/project/coffee-curator-project/experiments/results?baseline=8862320e07a3a59b)에서 두 문항에 각각 선호 한 건만 출력됐다. 충실성 평균 0.225, 타당성 평균 1.0이었다. 이후 출력 규격에 여러 주장과 필드의 자료형을 명시했다.
- [최종 연결 확인](http://localhost:3000/project/coffee-curator-project/experiments/results?baseline=bc2fe741ffb6d0b1)은 45.6초가 걸렸다. 요청 이해 2회, 충실성 2회, 타당성 2회가 모두 성공했다. Judge는 `deepseek-v4-flash`다. Langfuse에 저장된 결과를 재평가용 로더로 다시 읽어 구조화 정보가 보존됐음을 확인했다.

| v2 문항 | 충실성 | 타당성 | 저장된 결과에서 확인한 한계 |
| --- | --- | --- | --- |
| U001 | 3/5 | 4/4 | 선호와 그 해석이 다른 의미 단위에 배치됐다. |
| U002 | 2/4 | 3/3 | 두 봉지의 서로 다른 취향을 하나로 묶었고 값이 없는 필수 조건을 생성했다. |
| 문항별 평균 | 0.55 | 1.00 | 두 문항만 확인했으므로 전체 품질을 추정할 수 없다. |

타당성은 모델이 출력한 주장을 대상으로 한다. 누락된 요구나 추천문의 사실 오류를 모두 검출하지 않는다. 이번 기록은 평가와 서비스의 연결 확인에 사용한다. 기존 데이터셋·Judge 파일과 과거 실험은 보존했다. 실제 검증에서 평가 두 번에 채팅 12회, 웹 네 요청에 채팅 7회와 질의 임베딩 3회, 해설에 채팅 1회를 사용했다.
