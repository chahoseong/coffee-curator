workspace "Coffee Curator — Whitebox Overall System" "원두 데이터 구축에 필요한 애플리케이션, 저장소 및 외부 시스템 간의 관계" {
    model {
        developer = person "프로젝트 개발자" "원두 데이터 구축 작업을 실행한다."

        coffeeCurator = softwareSystem "Coffee Curator" "원두 상품 자료를 수집하고 원두 검색에 사용할 인덱스를 구축한다." {
            cli = container "CLI Application" "개발자의 요청에 따라 데이터 구축을 실행한다." "Python" {
                tags "CLI"
            }
            snapshots = container "Snapshot Store" "원본 상품 자료를 수집 시점별로 보존한다." "File System Directory" {
                tags "Snapshot"
            }
            products = container "Product Database" "정제된 원두 상품 정보와 출처를 저장하고 검색 인덱스 구축에 필요한 데이터를 제공한다." "PostgreSQL" {
                tags "Data Store"
            }
            vectors = container "Vector Database" "검색 문서와 임베딩 벡터를 저장하고 상품 정보와의 연결을 유지한다." "Weaviate" {
                tags "Data Store"
            }
        }

        unspecialty = softwareSystem "언스페셜티" "상품 카탈로그와 카테고리별 상세 자료를 제공한다." {
            tags "External"
        }
        modelHub = softwareSystem "Open AI Service Hub" "검색 문서를 임베딩 벡터로 변환한다." {
            tags "External"
        }

        developer -> cli "데이터 구축을 실행한다." "로컬 터미널"
        cli -> unspecialty "상품 자료를 수집한다." "JSON over HTTPS"
        cli -> snapshots "원본 스냅샷을 저장하고 조회한다." "File I/O"
        cli -> products "상품 정보와 출처를 저장하고 조회한다." "SQL"
        cli -> modelHub "검색 문서의 임베딩을 요청한다." "JSON over HTTPS"
        cli -> vectors "검색 인덱스를 구축한다." "Weaviate API"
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
