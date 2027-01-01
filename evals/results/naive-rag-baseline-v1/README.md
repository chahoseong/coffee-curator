# Naive RAG 추천 실험 결과

[초기 RAG 구현과 원두 검색 품질 평가](../../../docs/development/naive-rag-retrieval.md)와 [LLM 기반 답변 근거성 평가의 신뢰성 검증](../../../docs/development/faithfulness.md)의 근거 자료다. 하나의 검색·추천 실험에 답변 평가 두 번을 연결했다. 아래 파일과 [평가 데이터셋 v1](../../datasets/coffee-recommendation-v1.json)으로 문항별 점수와 집계를 재계산할 수 있다.

## 저장소에서 재계산하기

저장소 루트에서 Python 3.10 이상으로 실행한다. 표준 라이브러리만 사용한다. 네트워크, 환경 변수, 상품 DB, 백엔드 설치가 필요 없다.

```shell
python evals/results/naive-rag-baseline-v1/verify.py
```

| 기록된 지표 | 재계산 결과 | 평균에 포함한 문항 |
| --- | ---: | ---: |
| Retrieval Success@5 | 0.391304 | 23 |
| Context Precision@5 | 0.156522 | 23 |
| Context Recall@5 | 0.291891 | 23 |
| Faithfulness 최초 | 0.532478 | 21 |
| Faithfulness 보완 후 | 0.490729 | 21 |

[검증 스크립트](verify.py)는 문항별 검색 순위와 데이터셋을 대조하고, 반환된 0·1 판정에서 답변 점수를 다시 구한다. 위 표는 소수점 여섯 자리로 반올림했다. 파일의 점수는 반올림 전 값으로 비교하며 절대 오차 `1e-12`까지 허용한다. 문항 누락, 점수·집계 불일치, 보완 후 판정 대응이나 재시도 기록의 불일치가 있으면 오류로 종료한다.

일반·비교 질의별 성공 건수, 관련 문서 한 개만 요구했을 때의 건수, 최초 평가에서 개수가 다른 문항을 뺀 평균도 출력한다. 이 값들은 보존 과정에서 계산한 분석값이다. 최초 실행의 불완전한 점수도 원래 집계를 확인할 수 있게 그대로 뒀다.

## 문항 하나를 따라 읽는 방법

1. [데이터셋](../../datasets/coffee-recommendation-v1.json)에서 `Q024`를 찾는다. `input.query`가 질문이고, `expected_output.reference_context_ids` 세 개 중 `metadata.comparison_product_ids` 하나가 기준 상품이다. `evidence`에서 각 상품의 선정 근거를 읽을 수 있다.
2. [retrieval.csv](retrieval.csv)의 같은 행에서 `rank_1`부터 `rank_5`까지 읽는다. 기준 상품 `1148:no17`만 관련 문서에 속한다. 비교 성공 0, 정밀도 1/5, 재현율 1/3이다. `status`는 추천 실행 상태다.
3. [examples.json](examples.json)에서 `products`의 검색 문서 필드와 `answer_excerpts.Q024`를 대조한다. 상품명과 컵 노트·산미·바디감·로스팅 단계·디카페인 표시 중 문서에 있는 필드를 발췌했다. 디카페인 필드가 없으면 미확인이다. 답변은 일부 행을 골라 앞뒤 공백과 판매 URL을 제거했고, 생성된 표현과 오기는 그대로 뒀다.
4. [faithfulness.json](faithfulness.json)에서 실행 ID별 `Q024`를 찾는다. 최초에는 9/14, 보완 후에는 1/8이다. `examples.json`의 `verdict_excerpts`에서 보완 후 두 번째 판정이 왜 1이었는지 읽을 수 있다. `position`은 판정 목록의 첫 항목부터 1로 센 위치다.

### 주장, 판정과 재시도 읽기

`faithfulness.json`은 **평가 실행 ID → 문항 ID → 시도 목록** 순이다. `verdicts`는 반환 순서대로 저장한 지지 여부다. `scored`일 때만 `faithful_count / verdict_count`로 점수를 구한다. `failed`에는 실패 단계와 이유가 있고, 판정 일부가 남아 있어도 평균에 넣지 않는다. 재시도한 경우 마지막 결과만 문항 상태를 결정한다.

- **최초 실행**은 문항별 관측이 하나다. 채점된 문항에는 `statement_count`가 있지만 추출 문장 전체는 기록되지 않았다. Q010과 Q017의 실패에는 추출·판정 개수도 없다. 알 수 없는 값은 생략했다.
- **보완 후 실행**은 `attempt` 순으로 보관했다. `extracted_statement_count`와 `verdict_count` 외에 두 목록의 대응 관계를 남겼다. 원문 공백을 정리한 뒤 같은 문장에 같은 정수를 부여했다. 번호는 **해당 시도 안에서만** 유효하다. `extracted_ids`는 추출 순서, `verdict_ids`는 판정 순서이고 `verdicts`와 같은 위치끼리 연결된다.
- `missing_statements`와 `unexpected_statements`에는 차이가 난 번호와 해당 문장을 남겼다. 예를 들어 Q010의 첫 시도에서 추출 목록의 13이 판정 목록에 없고 26이 새로 등장한다. Q025처럼 같은 번호가 반복되면 나온 횟수까지 비교한다.

`llm_calls`는 관측에 기록된 값이다. 최초 실패 두 건의 0을 포함해 합계만 대조한다. 평가의 실제 전송 횟수나 과금 내역을 독립적으로 검증할 수는 없다.

## 실행과 Git 이력

로컬 Langfuse에서 프로젝트 ID `coffee-curator-project`와 실험명 `naive-rag-baseline-v1`을 확인했다. [experiment.json](experiment.json)에 실험 설정, 데이터셋 SHA-256과 상품 스냅샷 ID, 모델과 라이브러리 버전, 실행별 점수·집계가 있다. 보완 후의 `max_tokens`는 실행 단위 점수 메타데이터에서 확인했다. 최초 실행의 한도는 알 수 없다.

| 실행 | 시작 시각(한국 시간, 2026-12-29) | 관측의 `release` | 해당 평가 코드가 처음 포함된 커밋과 시각 |
| --- | --- | --- | --- |
| 검색·추천 `6ab277120b44e685` | 08:58:10 | `c4a899a` | `d89309d` 09:41:15 |
| 답변 최초 `20261229T012603Z-507d8b` | 10:26:03 | `d89309d` | `62e2b61` 11:34:34 |
| 답변 보완 후 `20261229T021352Z-d22c31` | 11:13:52 | `d89309d` | `62e2b61` 11:34:34 |

검색 관측의 `git_commit`도 `c4a899a`다. 당시 버전 기록은 `git rev-parse --short HEAD`를 사용해 커밋되지 않은 변경을 식별하지 못한다. **세 실행 모두 기록된 커밋에는 해당 평가 코드가 없다.** 다음 커밋에서 구현과 테스트를 확인할 수 있지만, 실행 당시 작업 트리와 일치한다고 볼 수 없다. 특히 답변 평가는 보완 로직과 함께 처음 커밋돼 최초 실행만의 소스가 따로 남아 있지 않다.

### 과거 소스와 테스트 찾기

해당 커밋을 포함한 저장소에서 `git show`로 과거 파일을 읽을 수 있다. 당시에는 `src/`와 `tests/`가 저장소 루트에 있었다.

```shell
git show 6147b2a:src/coffee_curator/ingestion/index.py
git show d82561c:src/coffee_curator/ingestion/documents.py
git show d82561c:src/coffee_curator/recommendation/service.py
git show d82561c:src/coffee_curator/recommendation/prompt.py
git show d82561c:tests/unit/recommendation/test_service.py
git show d89309d:src/coffee_curator/evaluation/runner.py
git show d89309d:src/coffee_curator/evaluation/metrics.py
git show d89309d:tests/unit/evaluation/test_metrics.py
git show 62e2b61:src/coffee_curator/evaluation/adapters/openai_service_hub.py
git show 62e2b61:src/coffee_curator/evaluation/faithfulness.py
git show 62e2b61:src/coffee_curator/evaluation/adapters/langfuse.py
git show 62e2b61:tests/unit/evaluation/test_faithfulness.py
git show 3589bbe:evals/datasets/README.md
```

`test_metrics.py`는 기준 상품만 찾는 경우와 관련 문서가 5개를 넘는 경우를 다룬다. `test_faithfulness.py`는 Q002·Q014처럼 일부 판정이 빠진 경우와 중복·변형된 문장, 실패 후 재시도와 점수 기록을 검증한다. `3589bbe`는 실험 뒤 [데이터셋 설계](../../datasets/README.md)를 문서화한 커밋이다.

## 원본 대조와 공개 범위

- **검색** — 실험 항목의 트레이스에서 질문과 기준 상품 ID를 데이터셋과 대조했다. 실행 메타데이터의 데이터셋 해시가 `d89309d`의 파일과 일치한다. 당시 구현은 파일 바이트를 해시했다. 검증 스크립트는 Windows에서 체크아웃한 CRLF를 당시 파일의 LF로 되돌려 계산한다. 검색 관측의 순위·상품 번호·코드·스냅샷과 추천 작업의 결과 ID도 대조했다.
- **답변** — 같은 트레이스에서 생성 답변과 작업 결과를 대조했다. 각 평가 관측의 실행 ID·문항 ID, 문서 수와 답변 길이를 확인했다. 실행별로 마지막 시도의 채점 여부와 Langfuse 문항 점수의 존재 및 값을 대조했다. 검색 69개와 답변 42개의 문항 점수, 실행 집계 5개를 보존했다.
- **제외한 자료** — 인증·접속 정보, 내부 트레이스·관측 ID, 원본 상품 데이터, 프롬프트와 전체 답변, 대부분의 주장·판정 사유는 제외했다. 합성 질의와 관련성 근거는 기존 데이터셋을 참조한다. 판정 대응 검사는 보존한 번호로 다시 할 수 있지만 모든 문장의 의미나 번호 부여 과정을 원문에서 다시 검토할 수는 없다.

이 자료로 확인할 수 있는 범위는 저장된 순위와 판정에서 점수를 다시 계산하고 선별한 사례를 검토하는 일이다. 원래 상품 인덱스와 모델 출력을 복원하거나 현재 추천 서비스의 성능을 비교할 수는 없다.
