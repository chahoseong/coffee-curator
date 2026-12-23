# 아키텍처 다이어그램

- `workspace.dsl`은 Business Context와 Technical Context의 모델, 관계, 스타일을 정의한다.
- `workspace.json`에는 Structurizr Local이 저장한 요소 좌표, 연결선의 꼭짓점, 관계 라벨 위치가 포함된다.
- `business-context.svg`와 `technical-context.svg`는 [아키텍처 문서](../architecture.md)에 표시하는 이미지다.

## 실행과 종료

Docker Desktop에서 Linux 컨테이너 엔진을 실행한 뒤 저장소 루트에서 다음 명령을 실행한다.

```sh
docker compose up -d
```

[Structurizr Local](http://localhost:8080)을 열고 **Diagrams**에서 뷰를 선택한다. Compose는 `127.0.0.1`에만 포트를 공개하며, `docs/diagrams/`를 데이터 디렉터리로 마운트한다.

```sh
docker compose down
```

저장한 레이아웃은 `docs/diagrams/workspace.json`에 남아 다음 실행에서도 로드된다.

## DSL 수정

`workspace.dsl`에서 요소와 관계를 수정한다. 구문과 뷰 정의를 검증하려면 저장소 루트에서 다음 명령을 실행한다.

```sh
docker compose run --rm structurizr validate -workspace workspace.dsl
```

브라우저를 새로고침해 모델 변경을 확인한 다음 새 요소와 관계의 배치를 조정한다. 뷰 키 `BusinessContext`와 `TechnicalContext`는 저장된 레이아웃을 찾아오는 데 쓰인다. 요소 이름이나 선언 순서를 바꿨다면 저장된 위치가 이어지는지 확인한다. 두 뷰에서 수동 편집을 사용하므로 DSL에 `autoLayout`을 추가하지 않는다. [Structurizr DSL 레퍼런스](https://docs.structurizr.com/dsl/language) · [수동 레이아웃 저장 방식](https://docs.structurizr.com/ui/diagrams/manual-layout)

## 레이아웃 수정

1. 뷰 오른쪽 위의 연필 아이콘을 눌러 편집기를 열고 요소를 드래그한다.
2. 연결선을 클릭해 꼭짓점을 추가하고, 꼭짓점을 드래그해 경로를 조정한다. 꼭짓점을 두 번 클릭하면 제거된다.
3. 연결선에 마우스를 올린 상태에서 `↑` 또는 `↓`를 눌러 관계 라벨을 선을 따라 이동한다.
4. **Save workspace** 버튼을 누르거나 자동 저장이 끝날 때까지 기다린다. 새로고침해 배치를 확인하고 `workspace.dsl`과 `workspace.json`을 함께 Git으로 관리한다. [Structurizr 다이어그램 편집기](https://docs.structurizr.com/server/diagrams/editor)

## 이미지 내보내기

1. 저장한 뷰를 뷰어에서 열고 도구 모음의 내보내기 버튼을 누른다.
2. 현재 다이어그램을 SVG로 내보낸다. 필요하면 같은 메뉴에서 PNG도 내보낼 수 있다.
3. `docs/diagrams/`의 `business-context.svg` 또는 `technical-context.svg`를 해당 뷰의 내보내기 결과로 교체한다.
4. `docs/architecture.md` 미리보기에서 한글과 시스템 표기를 확인하고, 요소와 연결선, 라벨이 겹치는 곳이 있으면 편집기에서 배치를 조정한다. SVG도 Git으로 관리한다. [Structurizr 이미지 내보내기](https://docs.structurizr.com/ui/diagrams/export)
