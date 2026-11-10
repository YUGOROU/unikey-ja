from __future__ import annotations

from dataclasses import dataclass


KANA_ROWS = ("あ", "か", "さ", "た", "な", "は", "ま", "や", "ら", "わ")


@dataclass(frozen=True)
class FanSector:
    row: str
    center_degrees: float


def fan_sectors() -> tuple[FanSector, ...]:
    return tuple(
        FanSector(row=row, center_degrees=-72.0 + index * 16.0)
        for index, row in enumerate(KANA_ROWS)
    )
