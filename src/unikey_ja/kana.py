from __future__ import annotations

from .geometry import KANA_ROWS


DIRECTIONS = ("center", "counterclockwise", "radial_out", "clockwise", "radial_in")

_ROWS = {
    "あ": ("あ", "い", "う", "え", "お"),
    "か": ("か", "き", "く", "け", "こ"),
    "さ": ("さ", "し", "す", "せ", "そ"),
    "た": ("た", "ち", "つ", "て", "と"),
    "な": ("な", "に", "ぬ", "ね", "の"),
    "は": ("は", "ひ", "ふ", "へ", "ほ"),
    "ま": ("ま", "み", "む", "め", "も"),
    "や": ("や", "い", "ゆ", "え", "よ"),
    "ら": ("ら", "り", "る", "れ", "ろ"),
    "わ": ("わ", "ゐ", "う", "ゑ", "を"),
}


def compose_kana(sector: str, direction: str) -> str:
    if sector not in KANA_ROWS:
        raise ValueError(f"unknown sector: {sector}")
    try:
        return _ROWS[sector][DIRECTIONS.index(direction)]
    except ValueError as exc:
        raise ValueError(f"unknown direction: {direction}") from exc
