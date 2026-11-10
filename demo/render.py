"""Render the recorded watch trials into a standalone evidence page.

Reads ``data/physical-trials.jsonl`` (real trials captured on an Apple Watch,
sent to the macOS server, and logged with ground truth) and writes
``docs/demo.html``: a fan keyboard, the HOME-relative wrist traces for each
trial, and the sensor-space magnitude proxies the calibration view reports.

    python demo/render.py            # writes docs/demo.html

No model is run here; the page shows raw sensor evidence and labels only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from unikey_ja.geometry import KANA_ROWS, fan_sectors  # noqa: E402
from unikey_ja.kana import DIRECTIONS  # noqa: E402
from unikey_ja.models import SensorSample, TrialRequest  # noqa: E402
from unikey_ja.preprocessing import preprocess  # noqa: E402

DATA = ROOT / "data" / "physical-trials.jsonl"
OUTPUT = ROOT / "docs" / "demo.html"

DIRECTION_LABELS = {
    "center": "center (a)",
    "counterclockwise": "counterclockwise (i)",
    "radial_out": "radial out (u)",
    "clockwise": "clockwise (e)",
    "radial_in": "radial in (o)",
}


def _mag(vector: dict[str, float]) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))


def _load_trials() -> list[dict]:
    trials = []
    for line in DATA.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        request = TrialRequest.model_validate(
            {
                "trial_id": record["trial_id"],
                "input_method": record["input_method"],
                "intended_text": record["intended_text"],
                "ground_truth": record["ground_truth"],
                "samples": record["raw_trace"],
            }
        )
        compact = preprocess(request.samples)
        trials.append(
            {
                "trial_id": record["trial_id"],
                "intended_text": record["intended_text"],
                "sector": record["ground_truth"]["sector"],
                "direction": record["ground_truth"]["direction"],
                "samples": request.samples,
                "motion": compact["motion_magnitudes"],
                "duration_ms": compact["duration_ms"],
            }
        )
    return trials


def _trace_points(samples: list[SensorSample], points: int = 160) -> dict[str, list]:
    """Downsample the raw trace for the SVG polyline."""
    step = max(1, len(samples) // points)
    picked = samples[::step]
    start = picked[0].timestamp
    return {
        "t": [(sample.timestamp - start) * 1000 for sample in picked],
        "acc": [_mag(sample.user_acceleration.model_dump()) for sample in picked],
        "rot": [_mag(sample.rotation_rate.model_dump()) for sample in picked],
        "phase": [sample.phase.value if sample.phase else "reach" for sample in picked],
    }


def _polyline(values: list[float], peak: float, width: int, height: int) -> str:
    if not values or peak <= 0:
        return ""
    step = width / max(1, len(values) - 1)
    return " ".join(
        f"{index * step:.1f},{height - 6 - (value / peak) * (height - 14):.1f}"
        for index, value in enumerate(values)
    )


def _fan_svg() -> str:
    """Single-arc fan: ten kana-row sectors around a HOME origin."""
    cx, cy, radius = 300, 260, 200
    parts = []
    for sector in fan_sectors():
        angle = math.radians(sector.center_degrees - 90)
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        parts.append(
            f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#2b3930" stroke-width="1"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="21" fill="#151c18" stroke="#3d5245"/>'
            f'<text x="{x:.1f}" y="{y + 6:.1f}" text-anchor="middle" fill="#e7efe9" font-size="16">{sector.row}</text>'
        )
    arc = f'<path d="M {cx - radius} {cy} A {radius} {radius} 0 0 0 {cx + radius} {cy}" fill="none" stroke="#3d5245" stroke-dasharray="4 4"/>'
    # One sector-local five-way flick grammar, drawn below the HOME origin.
    flick = (
        f'<text x="{cx}" y="{cy + 62}" text-anchor="middle" fill="#e9bf62" font-size="11">in (o)</text>'
        f'<text x="{cx}" y="{cy + 148}" text-anchor="middle" fill="#e9bf62" font-size="11">out (u)</text>'
        f'<text x="{cx - 62}" y="{cy + 108}" text-anchor="middle" fill="#e9bf62" font-size="11">ccw (i)</text>'
        f'<text x="{cx + 62}" y="{cy + 108}" text-anchor="middle" fill="#e9bf62" font-size="11">cw (e)</text>'
    )
    arrows = (
        f'<path d="M {cx - 34} {cy + 94} l 16 -16" stroke="#e9bf62" stroke-width="2"/>'
        f'<path d="M {cx + 34} {cy + 94} l -16 -16" stroke="#e9bf62" stroke-width="2"/>'
        f'<path d="M {cx} {cy + 122} l 0 -24" stroke="#e9bf62" stroke-width="2"/>'
        f'<path d="M {cx} {cy + 74} l 0 24" stroke="#e9bf62" stroke-width="2"/>'
    )
    return (
        f'<svg viewBox="0 0 600 420" width="100%" height="420" role="img" aria-label="fan keyboard geometry">'
        f"{arc}{''.join(parts)}"
        f'<circle cx="{cx}" cy="{cy}" r="12" fill="#58c4dd"/>'
        f'<text x="{cx}" y="{cy - 20}" text-anchor="middle" fill="#58c4dd" font-size="12">HOME</text>'
        f"{arrows}{flick}</svg>"
    )


def _trial_card(index: int, trial: dict) -> str:
    trace = _trace_points(trial["samples"])
    width, height = 520, 150
    peak = max(max(trace["acc"]), max(trace["rot"]), 0.01)
    acc_line = _polyline(trace["acc"], peak, width, height)
    rot_line = _polyline(trace["rot"], peak, width, height)
    flick_start = next(
        (index for index, phase in enumerate(trace["phase"]) if phase == "flick"), None
    )
    shade = ""
    if flick_start is not None:
        x = flick_start / max(1, len(trace["phase"]) - 1) * width
        shade = f'<rect x="{x:.1f}" y="0" width="{width - x:.1f}" height="{height}" fill="#e9bf6218"/>'
    motion = trial["motion"]
    proxies = "".join(
        f'<div class="proxy"><span>{label}</span><b>{motion[key]:.3f}</b></div>'
        for label, key in (
            ("peak accel", "peak_user_acceleration"),
            ("integrated accel", "integrated_absolute_user_acceleration"),
            ("peak gyro", "peak_rotation_rate"),
            ("integrated gyro", "integrated_absolute_rotation_rate"),
            ("terminal angle", "terminal_orientation_angle_radians"),
        )
    )
    return f"""
<section class="card">
  <h2>Trial {index + 1} <small>{trial["trial_id"][:8]}</small></h2>
  <p class="label">{trial["sector"]} + {DIRECTION_LABELS[trial["direction"]]} → <b>{trial["intended_text"]}</b>
     <span class="muted">{trial["duration_ms"]:.0f} ms · {len(trial["samples"])} samples</span></p>
  <svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="wrist trace">
    {shade}
    <polyline points="{acc_line}" fill="none" stroke="#58c4dd" stroke-width="1.6"/>
    <polyline points="{rot_line}" fill="none" stroke="#ee8b60" stroke-width="1.6"/>
  </svg>
  <div class="proxies">{proxies}</div>
</section>"""


def render() -> Path:
    trials = _load_trials()
    cards = "".join(_trial_card(index, trial) for index, trial in enumerate(trials))
    sectors = " ".join(KANA_ROWS)
    directions = " ".join(DIRECTIONS)
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>UniKey-JA — recorded wrist trials</title>
<style>
:root{{color-scheme:dark}}*{{box-sizing:border-box}}
body{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;margin:0 auto;padding:28px;max-width:1200px;background:#0d1210;color:#e7efe9}}
h1{{margin:0 0 4px;font-size:22px}}h2{{margin:0 0 8px;font-size:15px}}h2 small{{color:#6f8477;font-weight:400}}
.sub{{color:#9fb2a5;margin:0 0 22px;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px}}
.card{{background:#151c18;padding:16px;border:1px solid #2b3930;border-radius:14px}}
.label{{margin:0 0 10px;font-size:13px}}.muted{{color:#9fb2a5}}
.proxies{{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px;margin-top:10px}}
.proxy{{background:#202923;padding:8px;border-radius:9px;font-size:11px;color:#9fb2a5}}
.proxy b{{display:block;font-size:14px;color:#e7efe9;margin-top:3px}}
.legend{{display:flex;gap:18px;font-size:12px;color:#9fb2a5;margin-top:8px}}
.swatch{{display:inline-block;width:12px;height:3px;margin-right:6px;vertical-align:middle}}
</style>
<h1>UniKey-JA <small>recorded wrist trials</small></h1>
<p class="sub">{len(trials)} trials · sectors {sectors} · directions {directions}</p>
<div class="grid">
  <section class="card"><h2>Fan keyboard</h2>{_fan_svg()}
    <div class="legend"><span><i class="swatch" style="background:#58c4dd"></i>HOME origin</span>
    <span><i class="swatch" style="background:#e9bf62"></i>sector-local flick</span></div></section>
  <section class="card"><h2>What is plotted</h2>
    <p class="sub" style="margin:0 0 10px">Each trial is the raw Apple Watch trace, transformed to be
    HOME-relative and split into reach and flick. The shaded region is the flick phase as labelled
    on the watch. No fingertip position is reconstructed anywhere in this pipeline.</p>
    <div class="legend"><span><i class="swatch" style="background:#58c4dd"></i>|userAcceleration|</span>
    <span><i class="swatch" style="background:#ee8b60"></i>|rotationRate|</span></div></section>
</div>
<div class="grid" style="margin-top:14px">{cards}</div>
</html>
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html)
    return OUTPUT


if __name__ == "__main__":
    print(render())
