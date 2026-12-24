workspace "Coffee Curator — Whitebox Overall System" "Coffee Curator의 애플리케이션, 데이터 저장소 및 외부 시스템 간의 관계" {
    model {
        homeBrewer = person "홈브루잉 사용자" "취향과 마실 음료 또는 추출 방식에 맞는 원두를 고른다."
        developer = person "프로젝트 개발자" "원두 자료를 관리하고 검색과 답변의 품질을 평가한다."

        coffeeCurator = softwareSystem "Coffee Curator" "원두를 추천하고 근거와 출처를 제시한다. 검색과 답변의 품질 평가를 지원한다." {
            webUI = container "Web UI" "사용자의 질문을 받고 원두 후보와 추천 근거를 표시한다." {
                tags "Web UI"
            }
            backend = container "Backend API" "원두를 검색하고 출처를 포함한 추천 답변을 제공한다." "Python, FastAPI"
            cli = container "CLI Application" "원두 데이터를 구축하고 추천 품질을 평가한다." "Python" {
                tags "CLI"
            }
            snapshots = container "Snapshot Store" "상품 카탈로그와 상세 자료를 수집 시점별로 보존한다." "File System Directory" {
                tags "Snapshot"
            }
            products = container "Product Database" "정제된 원두 상품 정보와 출처를 관리한다." "PostgreSQL" {
                tags "Data Store"
            }
            search = container "Vector Database" "원두 검색 문서와 임베딩 벡터를 관리한다." "Weaviate" {
                tags "Data Store"
            }
            langfuse = container "Langfuse" "추천 트레이스, 평가 데이터셋과 실험 결과를 관리한다." "Self-hosted" {
                tags "Observability"
            }
        }

        unspecialty = softwareSystem "언스페셜티" "원두 상품 정보를 제공하고 원두를 판매한다." {
            tags "External"
        }
        modelHub = softwareSystem "Open AI Service Hub" "텍스트를 벡터로 변환하고 질문에 대한 답변을 생성한다." {
            tags "External"
        }

        homeBrewer -> webUI "원두 추천을 요청한다." "웹 브라우저"
        developer -> cli "데이터 구축과 평가를 실행한다." "로컬 터미널"
        webUI -> backend "원두 추천을 요청한다." "JSON over HTTP"
        backend -> products "상품과 출처를 조회한다." "SQL"
        backend -> search "원두 후보를 검색한다." "Weaviate API"
        backend -> langfuse "추천 과정을 기록한다." "Langfuse API"
        backend -> modelHub "질문 임베딩과 답변 생성을 요청한다." "JSON over HTTPS"
        cli -> unspecialty "상품 자료를 수집한다." "JSON over HTTPS"
        cli -> snapshots "원본을 저장하고 조회한다." "File I/O"
        cli -> products "상품과 출처를 저장하고 조회한다." "SQL"
        cli -> search "인덱스를 구축하고 평가 시 검색한다." "Weaviate API"
        cli -> langfuse "평가 데이터셋과 실험 결과를 관리한다." "Langfuse API"
        cli -> modelHub "임베딩과 평가 대상 답변 생성을 요청한다." "JSON over HTTPS"
    }

    views {
        container coffeeCurator "WhiteboxOverallSystem" {
            title "Coffee Curator — Whitebox Overall System"
            include *
            properties {
                "structurizr.metadata" "false"
            }
        }

        styles {
            element "Element" {
                color #ffffff
                width 370
                height 260
                fontSize 23
            }
            element "Person" {
                shape Person
                background #21445B
                height 330
            }
            element "Software System" {
                background #106B68
                shape RoundedBox
            }
            element "External" {
                background #586575
            }
            element "Container" {
                background #106B68
                shape RoundedBox
                description false
                height 180
            }
            element "Web UI" {
                shape WebBrowser
            }
            element "CLI" {
                shape Terminal
            }
            element "Snapshot" {
                shape Folder
                background #245879
            }
            element "Data Store" {
                shape Cylinder
                background #245879
                height 200
            }
            element "Observability" {
                background #534779
            }
            relationship "Relationship" {
                color #33495A
                dashed false
                thickness 3
                width 260
                fontSize 24
            }
        }
    }
}
