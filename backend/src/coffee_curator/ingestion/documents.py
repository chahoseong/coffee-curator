"""One stable search document per product. Only text is sent to the embedder."""

from dataclasses import dataclass
from uuid import NAMESPACE_URL, UUID, uuid5

from .models import CoffeeComponent, CoffeeProduct


@dataclass(frozen=True)
class Document:
    product_no: int
    code: str
    snapshot_id: str
    page_url: str
    text: str
    unit: str = "full"

    @property
    def unit_id(self) -> str:
        return (
            f"{self.snapshot_id}/{self.product_no}:{self.code}/product-v1/{self.unit}"
        )

    @property
    def id(self) -> UUID:
        # Preserve the identity of the existing single-document build.
        if self.unit != "full":
            return uuid5(NAMESPACE_URL, self.unit_id)
        return uuid5(
            NAMESPACE_URL, f"coffee-curator/product/{self.product_no}/{self.code}"
        )


def _component(part: CoffeeComponent) -> str:
    # Blend text keeps the producer's associations, including unstructured lot names.
    if part.composition_text:
        return part.composition_text
    fields = []
    origin = part.origin
    if origin:
        for label, value in (
            ("국가", origin.country),
            ("지역", origin.region),
            ("농장", origin.farm),
            ("가공소", origin.processing_station),
            ("재배 고도", origin.altitude),
        ):
            if value:
                fields.append(f"{label}: {value}")
    if part.varieties:
        fields.append("품종: " + ", ".join(part.varieties))
    if part.processing_method:
        fields.append(f"가공 방식: {part.processing_method}")
    if part.ratio is not None:
        fields.append(f"배합 비율: {part.ratio}%")
    return " / ".join(fields)


def build(product: CoffeeProduct) -> Document:
    lines = [
        f"상품명: {product.name}",
        f"로스터리: {product.roastery.name}",
        f"원두 유형: {'블렌드' if product.category in {'blend', 'unspecialty-blend'} else '싱글 오리진'}",
        f"카테고리: {product.category}",
    ]
    if product.is_decaffeinated is not None:
        lines.append("디카페인: " + ("예" if product.is_decaffeinated else "아니오"))
    for position, component in enumerate(product.components, start=1):
        if text := _component(component):
            lines.append(f"구성 원료 {position}: {text}")
    if sensory := product.sensory:
        if sensory.cup_notes:
            lines.append("컵 노트: " + ", ".join(sensory.cup_notes))
        for label, score in (
            ("산미", sensory.acidity),
            ("바디감", sensory.body),
            ("발효도", sensory.fermentation),
        ):
            if score is not None:
                lines.append(f"{label}: {score}/5")
    if roasting := product.roasting:
        if roasting.roast_level:
            lines.append(f"로스팅 단계: {roasting.roast_level}")
        if roasting.agtron_number is not None:
            lines.append(f"아그트론 넘버: {roasting.agtron_number}")
    if curation := product.curation:
        for label, paragraphs in (
            ("소개 문구", curation.headline),
            ("상품 설명", curation.description),
            ("스토리", curation.story),
        ):
            if paragraphs:
                lines.extend(("", label + ":", *paragraphs))
    source = product.source
    return Document(
        source.product_no,
        source.code,
        source.snapshot_id,
        source.page_url,
        "\n".join(lines),
    )


def build_units(product: CoffeeProduct) -> list[Document]:
    """The current index is one complete record per bean."""
    return [build(product)]
