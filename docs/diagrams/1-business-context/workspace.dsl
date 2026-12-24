workspace "Coffee Curator — Business Context" "원두 추천과 자료 수집, 품질 평가에 참여하는 사용자와 외부 시스템" {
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
    }

    views {
        systemContext coffeeCurator "BusinessContext" {
            title "Coffee Curator — Business Context"
            include homeBrewer developer unspecialty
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
