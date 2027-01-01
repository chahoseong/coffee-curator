import pytest

from coffee_curator.recommendation.adapters.langfuse import mask_sensitive


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("dev@example.com으로 연락주세요", "[REDACTED_EMAIL]으로 연락주세요"),
        ("이메일dev@example.com입니다", "이메일[REDACTED_EMAIL]입니다"),
        ("010-0000-0000입니다", "[REDACTED_PHONE]입니다"),
        ("연락처01012345678로 주세요", "연락처[REDACTED_PHONE]로 주세요"),
        ("sk-test-0000000000입니다", "[REDACTED_KEY]입니다"),
        ("키pk-lf-abcdefgh1234로 인증", "키[REDACTED_KEY]로 인증"),
        ("Bearer secret.token입니다", "Bearer [REDACTED]입니다"),
        (
            "https://unspecialty.com/product/detail.html?product_no=1148",
            "https://unspecialty.com/product/detail.html?product_no=1148",
        ),
        (
            "산미 4/5, 아그트론 98.8, 고도 2,000m, 코코아와 견과류",
            "산미 4/5, 아그트론 98.8, 고도 2,000m, 코코아와 견과류",
        ),
    ],
)
def test_mask_sensitive_handles_korean_particles_and_preserves_coffee_data(
    raw: str, expected: str
) -> None:
    assert mask_sensitive(data=raw) == expected
