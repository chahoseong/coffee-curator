# 아키텍처 다이어그램

Structurizr Local의 [Multi-workspace 모드](https://docs.structurizr.com/local/configuration)로 컨테이너 하나에서 네 Workspace를 실행한다. 각 다이어그램의 모델과 레이아웃은 해당 디렉터리에서 독립적으로 관리한다.

| 다이어그램 | 디렉터리 | 뷰 키 |
| --- | --- | --- |
| [Business Context](http://localhost:8080/workspace/1/diagrams) | [1-business-context](1-business-context/) | `BusinessContext` |
| [Technical Context](http://localhost:8080/workspace/2/diagrams) | [2-technical-context](2-technical-context/) | `TechnicalContext` |
| [Whitebox Overall System](http://localhost:8080/workspace/3/diagrams) | [3-whitebox-overall-system](3-whitebox-overall-system/) | `WhiteboxOverallSystem` |
| [Ingestion](http://localhost:8080/workspace/4/diagrams) | [4-ingestion](4-ingestion/) | `Ingestion` |

## 실행과 종료

Docker Desktop에서 Linux 컨테이너 엔진을 실행한 뒤 저장소 루트에서 다음 명령을 실행한다.

```sh
docker compose up -d structurizr
```

[Structurizr Local](http://localhost:8080)에서 Workspace를 선택한 뒤 **Diagrams**를 열거나 위 표의 링크를 사용한다. 루트의 [compose.yaml](../../compose.yaml)은 `docs/diagrams/`를 데이터 디렉터리로 마운트하고 `127.0.0.1:8080`에만 포트를 공개한다. 디렉터리 이름 앞의 숫자는 Workspace ID이므로 새 Workspace에는 사용하지 않은 번호를 부여한다.

종료할 때는 저장소 루트에서 다음 명령을 실행한다.

```sh
docker compose stop structurizr
```

## DSL 수정 및 검증

해당 디렉터리의 `workspace.dsl`에서 요소, 관계, 뷰와 스타일을 수정한다. 수동 배치를 유지하려면 뷰 키를 유지하고 `autoLayout`을 추가하지 않는다. [Structurizr DSL 레퍼런스](https://docs.structurizr.com/dsl/language)

예를 들어 Ingestion의 구문과 뷰 정의는 저장소 루트에서 다음 명령으로 검증한다. 다른 다이어그램은 디렉터리 이름만 바꾼다.

```sh
docker compose run --rm --no-deps structurizr validate -workspace 4-ingestion/workspace.dsl
```

## 레이아웃 수정

1. 다이어그램을 새로고침해 모델 변경을 확인한다. 요소 이름이나 선언 순서를 바꿨다면 기존 배치가 유지되는지 확인한다.
2. 뷰 오른쪽 위의 연필 아이콘을 눌러 편집기를 열고 요소를 드래그한다.
3. 연결선을 클릭해 꼭짓점을 추가하고, 꼭짓점을 드래그해 경로를 조정한다. 꼭짓점을 두 번 클릭하면 제거된다.
4. 연결선에 마우스를 올린 상태에서 `↑` 또는 `↓`를 눌러 관계 라벨을 선을 따라 이동한다.
5. **Save workspace** 버튼을 누르거나 자동 저장이 끝날 때까지 기다린다. 새로고침해 배치를 확인한다. 요소 좌표, 연결선의 꼭짓점, 라벨 위치는 같은 디렉터리의 `workspace.json`에 저장된다. [수동 레이아웃 저장 방식](https://docs.structurizr.com/ui/diagrams/manual-layout)

## 이미지 내보내기

1. 저장한 뷰를 뷰어에서 열고 도구 모음의 내보내기 버튼을 누른다.
2. 현재 다이어그램을 PNG로 내보내 해당 디렉터리의 기존 PNG 파일을 교체한다.
3. [아키텍처 문서](../architecture.md) 미리보기에서 한글 표기와 요소, 연결선, 라벨의 배치를 확인한다.
4. 변경한 `workspace.dsl`, `workspace.json`, PNG 파일을 함께 Git으로 관리한다.
