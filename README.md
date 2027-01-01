# Coffee Curator

마시고 싶은 커피를 일상어로 설명하면, 언스페셜티의 원천 큐레이션과 실제 판매 옵션을 바탕으로 원두를 추천합니다. 추천에서 원두의 차이를 비교하고, 상세 화면에서 도슨트 해설과 원문을 읽고, 상품명과 용량을 복사해 판매처에서 찾을 수 있습니다.

[초기 RAG 구현과 원두 검색 품질 평가](docs/development/naive-rag-retrieval.md) · [LLM 기반 답변 근거성 평가의 신뢰성 검증](docs/development/faithfulness.md) · [실험 결과 재계산](evals/results/naive-rag-baseline-v1/README.md)

## 로컬에서 시작하기

저장소 루트에서 PowerShell을 엽니다. 이 작업 공간에는 `.env`, 원본 스냅샷과 데이터베이스가 준비돼 있습니다. Docker가 실행 중이어야 하고 Open AI Service Hub에 연결할 수 있어야 합니다. 이미 서버가 떠 있으면 [Coffee Curator 열기](http://127.0.0.1:8017/)로 바로 시작하세요.

```powershell
docker compose up -d --wait postgres weaviate
uv run --project backend --locked --env-file .env coffee-curator serve --port 8017
```

브라우저에서 [http://127.0.0.1:8017/](http://127.0.0.1:8017/)을 엽니다. 직접 시작한 서버는 해당 터미널에서 Ctrl+C로 종료합니다. 포트가 사용 중이면 실행 중인 서버를 확인하거나 다른 포트를 지정하세요. `--port`를 생략하면 8000입니다.

- “우유를 넣어도 고소한 맛이 남고 신맛이 튀지 않는 원두를 골라줘.”
- “평소 마시는 플레이어보다 묵직한 에스프레소를 마셔 보고 싶어.”
- “농장이나 생산자 이야기가 담긴 선물용 원두를 찾고 있어.”
- “저녁에 마실 디카페인 원두로 200g 한 봉지에 2만 원 이내로 골라줘.”

한 번에 한 요청을 처리합니다. **요청 수정**을 누르면 기존 문장을 고칠 수 있습니다. 다음 요청에 이전 대화가 전달되지 않으므로 필요한 조건을 한 문장에 함께 적어 주세요. **도슨트 해설과 원문 보기**를 누르면 해설을 준비하는 동안에도 원문과 상품 정보를 펼쳐 볼 수 있습니다.

가격과 재고는 수집 시점 기준입니다. 한 판매 페이지에 여러 원두가 있어 선택한 옵션이 판매처에서 자동으로 지정되지는 않습니다. **상품명·용량 복사** 후 **판매 페이지**에서 같은 원두와 용량을 선택하고 현재 가격과 재고를 확인하세요.

## 새 환경 준비

- Docker Compose와 uv 0.13.15를 사용합니다. `backend/.python-version`은 uv 관리 Python 3.14.11을 지정합니다. 프론트엔드 빌드나 Node.js 설치는 필요하지 않습니다.
- 루트에 `.env`가 없을 때만 `.env.example`을 복사해 `PGPASSWORD`와 `HUB_API_KEY`를 채웁니다. 기존 PostgreSQL 볼륨은 생성 당시 계정과 비밀번호가 필요합니다. `HUB_BASE_URL`과 모델명, 데이터베이스 포트는 예시 파일과 실제 환경을 대조하세요. API 키는 서버에서만 사용합니다.
- `uv sync --project backend --locked`로 Python 환경을 준비합니다. 루트에서 실행하면 공유 자산을 루트 기준으로 읽습니다. 다른 경로에서 실행할 때는 `COFFEE_CURATOR_ROOT`를 저장소 절대 경로로 지정할 수 있습니다.

### 빈 데이터베이스에 상품 준비하기

원본은 Git에 포함되지 않습니다. 기존 자료를 재현하려면 `data/unspecialty/snapshots/<스냅샷 ID>/`에 원본 디렉터리 전체가 있어야 합니다. 원본이 전혀 없다면 `uv run --project backend --locked --env-file .env coffee-curator collect`로 새로 수집할 수 있습니다. 이때 판매 상품과 검증 결과는 달라질 수 있습니다.

**기존 데이터로 실행 중이면 아래 작업을 건너뛰세요.** `transform`은 PostgreSQL의 상품 목록을 교체하며 `index`는 외부 임베딩 모델을 호출해 검색 인덱스를 재구축합니다. 위의 Docker 명령으로 저장소를 먼저 기동한 뒤, 스냅샷 ID를 지정하고 각 명령의 성공을 확인하며 순서대로 실행합니다.

```powershell
$snapshot = "20261224T081323Z-6d8c92a8d1ff4636a0c05e92df0545ad"
uv run --project backend --locked --env-file .env coffee-curator snapshot inspect $snapshot
# complete 상태인 경우에만 진행합니다.
uv run --project backend --locked --env-file .env coffee-curator transform $snapshot
# 상품 교체가 성공했는지 확인합니다.
uv run --project backend --locked --env-file .env coffee-curator index
```

그다음 서버를 시작합니다. 새 상품·원문이나 커피 지식을 반영하려면 서버를 다시 시작하세요. 서버는 시작할 때 상품과 지식을 메모리에 읽습니다.

## 실행 기록과 문제 확인

요청과 관련 상품·지식이 외부 모델에 전송됩니다. 진단을 위해 사용자 요청, 모델 입력·출력과 사용한 근거가 로컬에 저장됩니다. 일부 식별 정보만 마스킹하므로 개인정보를 입력하지 말고 기록을 공유하기 전에 검토하세요. 기록은 자동으로 삭제되지 않습니다.

| 증상 | 확인할 내용 |
| --- | --- |
| 서버가 시작되지 않음 | `docker compose ps`, 루트 `.env`, PostgreSQL의 현재 상품과 같은 ID의 원본 스냅샷 및 `knowledge/` 확인 |
| 후보가 없거나 정보가 부족함 | 필수 조건, 한 봉지 가격과 단가 구분, 좋아하는 맛이나 음용 방법을 적고 요청 수정 |
| 의미 검색 제한 안내 | 실행 기록의 `search.vector_failure`, Weaviate 실행 여부 및 DB와 인덱스의 스냅샷 일치 확인 |
| 추천 또는 해설 실패 | **다시 시도** 버튼 이용. 반복되면 화면의 실행 ID로 `.cache/curator/runs/<실행 ID>.json`에서 `failure`와 해당 단계의 기록 확인 |
| 해설을 다시 열었는데 즉시 표시됨 | 같은 탭과 서버의 `.cache/curator/readings/`에서 검증된 해설을 재사용함 |

Langfuse는 선택 사항입니다. 기본값은 `LANGFUSE_TRACING_ENABLED=false`입니다. 연결할 경우 `.env.example`의 관련 설정을 채우면 해당 서버에도 추적 정보가 전달됩니다.

## CLI와 검사

웹과 같은 추천 경로를 터미널에서도 사용할 수 있습니다. `--json`을 빼면 간략한 텍스트가 표시됩니다. [API 문서](http://127.0.0.1:8017/docs)는 로컬 서버에서 열립니다.

```powershell
uv run --project backend --locked --env-file .env coffee-curator curate "아침에 우유와 함께 마실 고소한 원두" --json
```

웹, `curate`, `understand`, `evaluate-understanding`은 같은 요청 이해 모델 어댑터와 프롬프트를 사용합니다. 요청 이해만 확인하려면 아래 명령을 실행하세요. 채팅 모델을 한 번 호출합니다.

```powershell
uv run --project backend --locked --env-file .env coffee-curator understand "진한 맛은 좋지만 쓴맛은 부담스러워요. 강배전이 좋을까요?" --json
```

[공통 요청 이해와 단계별 검증 기록](docs/request-understanding.md)에서 v2 평가 실행법과 실행 ID별 진단 방법을 확인할 수 있습니다. 모델이 조건을 누락하거나 잘못 분류할 수 있으므로 디카페인 여부와 같은 필수 조건은 판매처 정보에서도 확인하세요.

자동화 검사는 외부 모델 키나 개발용 DB 없이 실행합니다. 전체 테스트에는 임시 PostgreSQL·Weaviate 컨테이너를 띄울 Docker가 필요합니다. Docker를 사용할 수 없으면 해당 검사가 건너뛰어지므로 요약의 `skipped`와 사유를 확인하세요. 빠르게 확인하려면 `uv run --locked pytest -q -m "not docker"`를 사용하세요.

```powershell
Set-Location backend
uv run --locked pytest -q -ra
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked mypy
```

[테스트 기준과 실행 방법](docs/testing.md)에서 계층별 검증 범위와 브라우저 수동 검증 절차를 확인하세요. `backend/`에서 `uv run --locked python -m tests.manual`을 실행하면 [수동 검증 화면](http://127.0.0.1:8018/)에서 가상 상품으로 원두 비교, 요청 수정, 오류 후 재시도를 재현할 수 있습니다.

[프로젝트 목표](PROJECT.md) · [용어집](docs/glossary.md) · [아키텍처](docs/architecture.md) · [최초 추천 구현과 실제 검증 기록](docs/first-recommendation.md)
