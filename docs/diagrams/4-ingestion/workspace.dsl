workspace "Coffee Curator — Ingestion" "원두 자료 수집, 상품 정보 정제 및 검색 인덱스 구축에 필요한 구성 요소와 의존 관계" {
    model {
        coffeeCurator = softwareSystem "Coffee Curator" "취향과 음용 조건에 맞는 원두를 추천한다." {
            cli = container "CLI Application" "개발자의 요청에 따라 데이터 구축을 실행한다." "Python" {
                group "Ingestion" {
                    pipeline = component "Ingestion Pipeline" "전체 또는 개별 단계의 실행을 조정하고 실행 결과에 따라 후속 단계의 진행 여부를 결정한다." "Python" {
                        tags "Pipeline"
                    }
                    collect = component "Collect" "상품 카탈로그와 카탈로그가 참조하는 모든 카테고리의 상세 자료를 원본 스냅샷으로 보존한다." "Python"
                    transform = component "Transform" "원본 스냅샷에서 원두 상품을 선별하고 정제하여 출처와 함께 저장한다." "Python"
                    index = component "Index" "상품 정보로 검색 문서를 구성하고 임베딩을 생성하여 검색 인덱스를 구축한다." "Python"
                }
            }

            snapshots = container "Snapshot Store" "원본 상품 자료를 수집 시점별로 보존한다." "File System Directory" {
                tags "Snapshot"
            }
            products = container "Product Database" "정제된 원두 상품 정보와 출처를 저장하고 검색 인덱스 구축에 필요한 데이터를 제공한다." "PostgreSQL" {
                tags "Database"
            }
            vectors = container "Vector Database" "검색 문서와 임베딩 벡터를 저장하고 상품 정보와의 연결을 유지한다." "Weaviate" {
                tags "Database"
            }
        }

        unspecialty = softwareSystem "언스페셜티" "상품 카탈로그와 카테고리별 상세 자료를 제공한다." {
            tags "External"
        }
        modelHub = softwareSystem "Open AI Service Hub" "검색 문서를 임베딩 벡터로 변환한다." {
            tags "External"
        }

        pipeline -> collect "자료 수집을 실행한다." "프로세스 내 호출"
        pipeline -> transform "데이터 변환을 실행한다." "프로세스 내 호출"
        pipeline -> index "인덱스 구축을 실행한다." "프로세스 내 호출"

        collect -> unspecialty "상품 자료를 수집한다." "JSON over HTTPS"
        collect -> snapshots "원본 스냅샷을 저장한다." "File I/O"
        transform -> snapshots "원본 스냅샷을 조회한다." "File I/O"
        transform -> products "상품 정보와 출처를 저장한다." "SQL"
        index -> products "상품 정보와 출처를 조회한다." "SQL"
        index -> modelHub "검색 문서의 임베딩을 요청한다." "JSON over HTTPS"
        index -> vectors "검색 인덱스를 구축한다." "Weaviate API"
    }

    views {
        component cli "Ingestion" {
            title "Coffee Curator — Ingestion"
            include pipeline collect transform index
            include snapshots products vectors unspecialty modelHub
            properties {
                "structurizr.metadata" "false"
            }
        }

        styles {
            element "Element" {
                color #ffffff
                width 390
                height 180
                fontSize 23
                description false
            }
            element "Software System" {
                shape RoundedBox
                background #21445B
            }
            element "Component" {
                shape Component
                background #106B68
            }
            element "Pipeline" {
                background #21445B
                width 460
            }
            element "Container" {
                shape RoundedBox
                background #245879
            }
            element "Snapshot" {
                shape Folder
            }
            element "Database" {
                shape Cylinder
                height 200
            }
            element "External" {
                shape RoundedBox
                background #586575
            }
            element "Group" {
                color #106B68
                stroke #106B68
            }
            relationship "Relationship" {
                color #33495A
                dashed false
                thickness 3
                width 270
                fontSize 24
            }
        }
    }

    configuration {
        scope softwareSystem
    }
}
