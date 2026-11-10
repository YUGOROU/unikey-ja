# UniKey-JA

Decoding Japanese kana from Apple Watch wrist motion, without reconstructing where the fingertip is.

![Fan keyboard and six recorded wrist trials with HOME-relative acceleration and rotation traces](docs/demo.png)

## Idea

Input on a watch is hard because the surface is tiny. Most approaches either shrink QWERTY or try to infer finger position from sensors. This project tests a third option: a single-arc fan of ten kana-row sectors around a HOME origin, where a reach selects the row and a five-way flick selects the vowel. The classifier only has to read *which way the wrist moved*, not where the finger ended up.

If that works, the watch becomes a thin sensor client and all decoding stays on a Mac.

## Current status

- Apple Watch → macOS HTTPS transport works; trials are logged with raw traces and ground truth.
- Preprocessing produces a 128×13 HOME-relative sequence plus a phase channel, and keeps raw traces for diagnosis.
- A 2-layer temporal Transformer with separate sector and direction heads trains on held-out trials.
- Six real trials are recorded so far, all of one composed class (`か` + radial out → `く`).
- No accuracy claim yet: the dataset is far too small, and the comfortable motion envelope is still unknown.

## How it works

1. The watch records 50 Hz userAcceleration, rotationRate, gravity, and attitude, labelled HOME → reach → flick.
2. The Mac subtracts HOME means, expresses attitude relative to the HOME quaternion, and interpolates the active window to 128 steps.
3. A small Transformer embeds the 13 channels plus the phase id, then pools over time.
4. Two heads predict the kana row (10-way) and the flick direction (5-way).
5. `compose_kana` turns the pair into a kana character; kana-kanji conversion is left to an ordinary IME.

## Try it

```bash
uv sync --dev
uv run pytest
uv run python demo/render.py     # writes docs/demo.html
```

## Notes

Research prototype for one user. The design contract in [`docs/research-contract.yaml`](docs/research-contract.yaml) fixes the fan topology, the HOME-relative sensor contract, and the no-position-reconstruction rule; the watchOS app and the IME bridge are not included here.
