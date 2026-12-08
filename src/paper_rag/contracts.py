"""Data shared by PDF import, retrieval, and citation rendering."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class EvidenceType(StrEnum):
    TEXT = "text"
    FIGURE = "figure"
    TABLE = "table"
    FORMULA = "formula"


@dataclass(frozen=True)
class Box:
    """Normalized bounds in the unrotated visible page, top-left origin."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        values = (self.x0, self.y0, self.x1, self.y1)
        if any(type(value) not in (int, float) or not isfinite(value) for value in values):
            raise ValueError("bbox coordinates must be finite numbers")
        if not (0 <= self.x0 < self.x1 <= 1 and 0 <= self.y0 < self.y1 <= 1):
            raise ValueError("bbox must have positive area within the normalized page")

    def rotated(self, degrees: int) -> "Box":
        """Map the box to a clockwise rotated PDF viewport."""
        match degrees:
            case 0:
                return self
            case 90:
                return Box(1 - self.y1, self.x0, 1 - self.y0, self.x1)
            case 180:
                return Box(1 - self.x1, 1 - self.y1, 1 - self.x0, 1 - self.y0)
            case 270:
                return Box(self.y0, 1 - self.x1, self.y1, 1 - self.x0)
            case _:
                raise ValueError("page rotation must be 0, 90, 180 or 270 degrees")


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    doc_id: str
    pdf_sha256: str
    parser_version: str
    page_index: int
    bbox: Box
    type: EvidenceType
    text: str | None = None
    caption: str | None = None
    summary: str | None = None
    asset_uri: str | None = None
    related_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.page_index) is not int or self.page_index < 0:
            raise ValueError("page_index must be a non-negative integer")

    @property
    def page_number(self) -> int:
        return self.page_index + 1
