workspace "Coffee Curator — Technical Context" "웹 브라우저와 로컬 터미널을 통한 Coffee Curator 접근 경로 및 외부 시스템과의 통신 인터페이스" {
    model {
        coffeeCurator = softwareSystem "Coffee Curator" "원두를 추천하고 근거와 출처를 제시한다. 검색과 답변의 품질 평가를 지원한다."
        unspecialty = softwareSystem "언스페셜티" "원두 상품 정보를 제공하고 원두를 판매한다." {
            tags "External"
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
                terminal = infrastructureNode "로컬 터미널" "개발자가 명령줄에서 자료 수집과 품질 평가를 실행한다." {
                    tags "TechnicalContext,Terminal"
                }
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
            terminal -> app "자료 수집과 품질 평가를 실행한다."
        }
    }

    views {
        deployment * local "TechnicalContext" {
            title "Coffee Curator — Technical Context"
            include *
            properties {
                "structurizr.metadata" "false"
            }
        }

        styles {
            element "Infrastructure Node" {
                shape WebBrowser
                background #21445B
            }
            element "Terminal" {
                shape Terminal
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
        }
    }
}
