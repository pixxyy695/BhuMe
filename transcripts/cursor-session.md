# Cursor Agent Session — BhuMe Boundary Take-Home

## Summary

Built a classical CV pipeline to correct shifted Maharashtra cadastral plot boundaries:

1. **Triage** (`src/triage.py`) — flag area-mismatch / weak-signal plots; skip already-aligned plots
2. **Global alignment** (`src/global_align.py`) — village drift via stratified edge cross-correlation on boundaries.tif + imagery (no example-truth leakage)
3. **Local refinement** (`src/local_align.py`) — per-plot translation search around global prior
4. **Confidence** (`src/confidence.py`) — multi-signal score for calibration

## Key iteration

Initial roll-based alignment had inverted Y-axis sign. Fixed by calibrating roll-to-UTM mapping: `dx_m = dx_px * px`, `dy_m = -dy_px * px`.

## Results (example truths, directional)

**Vadnerbhairav:** median IoU 0.852 vs official 0.612 (+0.22 improvement), 5/6 truths corrected

**Malatavadi:** 1/3 truths corrected (IoU 0.799, +0.29 improvement); 2 flagged due to weak edges in dense parcels

## Commands

```bash
uv sync
uv run python scripts/run_village.py data/34855_vadnerbhairav_chandavad_nashik
uv run python scripts/run_village.py data/12429_malatavadi_chandgad_kolhapur
```

## AI usage

- Problem understanding from hiring site docs
- Starter kit integration and pipeline implementation
- Debugging coordinate sign conventions
- README and submission materials

