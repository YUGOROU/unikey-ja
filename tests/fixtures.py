from __future__ import annotations


def trial_payload() -> dict[str, object]:
    samples = []
    for index in range(16):
        phase = "home" if index < 4 else "reach" if index < 10 else "flick"
        samples.append(
            {
                "timestamp": index * 0.02,
                "user_acceleration": {"x": index * 0.01, "y": 0.1, "z": -0.1},
                "rotation_rate": {"x": 0.0, "y": index * 0.02, "z": 0.1},
                "gravity": {"x": 0.0, "y": 0.0, "z": -1.0},
                "attitude": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "phase": phase,
            }
        )
    return {
        "trial_id": "fan-001",
        "input_method": "fan",
        "intended_text": "く",
        "ground_truth": {"sector": "か", "direction": "radial_out"},
        "samples": samples,
    }
