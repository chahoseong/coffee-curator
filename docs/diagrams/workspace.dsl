workspace "Coffee Curator" "원두 추천과 품질 평가를 위한 시스템" {
    model {
        homeBrewer = person "홈브루잉 사용자" "취향과 마실 음료 또는 추출 방식에 맞는 원두를 고른다."
        developer = person "프로젝트 개발자" "원두 자료를 관리하고 검색과 답변의 품질을 평가한다."

        coffeeCurator = softwareSystem "Coffee Curator" "원두를 추천하고 근거와 출처를 제시한다. 검색과 답변의 품질 평가를 지원한다."
        unspecialty = softwareSystem "언스페셜티" "원두 상품 정보를 제공하고 원두를 판매한다." {
            tags "External"
        }

        homeBrewer -> coffeeCurator "원하는 맛과 마실 음료 또는 추출 방식을 알려준다."
        coffeeCurator -> homeBrewer "원두 후보와 비교 근거, 출처를 제공한다."

        developer -> coffeeCurator "자료 수집과 품질 평가를 실행한다."
        coffeeCurator -> developer "수집한 자료와 질문별 검색 결과, 답변을 보여준다."

        unspecialty -> coffeeCurator "원두 상품 정보를 제공한다."
        homeBrewer -> unspecialty "현재 가격과 재고를 확인하고 원두를 구매한다." {
            tags "Purchase"
        }

        modelHub = softwareSystem "Open AI Service Hub" "텍스트를 벡터로 변환하고 질문에 대한 답변을 생성한다." {
            tags "External"
        }

        coffeeCurator -> unspecialty "원두 상품 정보를 조회한다." "JSON/HTTPS"
        coffeeCurator -> modelHub "원두 자료와 질문의 임베딩을 요청한다." "JSON/HTTPS"
        coffeeCurator -> modelHub "추천 답변 생성을 요청한다." "JSON/HTTPS"

        local = deploymentEnvironment "Local" {
            device = deploymentNode "사용자 기기" {
                browser = infrastructureNode "웹 브라우저" "사용자의 질문을 전달하고 추천 결과와 출처를 표시한다." {
                    tags "TechnicalContext"
                }
            }
            runtime = deploymentNode "Coffee Curator 실행 환경" {
                app = softwareSystemInstance coffeeCurator {
                    tags "TechnicalContext"
                }
            }
            storeHost = deploymentNode "api.unspecialty.com" {
                catalog = softwareSystemInstance unspecialty {
                    tags "TechnicalContext"
                }
            }
            hubHost = deploymentNode "open.hasa.re.kr" {
                hub = softwareSystemInstance modelHub {
                    tags "TechnicalContext"
                }
            }

            browser -> app "원두 추천을 요청한다." "HTTP(S)"
        }
    }

    views {
        systemContext coffeeCurator "BusinessContext" {
            title "Coffee Curator — Business Context"
            include homeBrewer developer unspecialty
            // 상품 정보의 전달 방향만 표시한다.
            exclude coffeeCurator->unspecialty
            properties {
                "structurizr.metadata" "false"
            }
        }

        deployment * local "TechnicalContext" {
            title "Coffee Curator — Technical Context"
            include *
            // 기술 뷰에서는 API 호출 방향만 표시한다.
            exclude catalog->app
            properties {
                "structurizr.metadata" "false"
            }
        }

        styles {
            element "Infrastructure Node" {
                shape WebBrowser
                background #21445B
            }
            element "Deployment Node" {
                background #FFFFFF
                color #21445B
                stroke #8296A3
                strokeWidth 2
                fontSize 22
            }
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
            element "TechnicalContext" {
                description false
                height 170
            }
            relationship "Relationship" {
                color #33495A
                dashed false
                thickness 3
                width 260
                fontSize 24
            }
            relationship "Purchase" {
                dashed true
                color #586575
            }
        }
    }
}
