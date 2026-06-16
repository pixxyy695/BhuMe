# BhuMe Boundary Take-Home

Correct shifted Maharashtra cadastral plot boundaries onto real field edges visible in satellite imagery.

## Approach

1. **Triage** — flag area-mismatch / weak-signal plots; skip already-aligned plots (restraint).
2. **Global shift** — estimate village-wide drift by matching plot edges to `boundaries.tif` + imagery edges on a stratified sample (no truth leakage).
3. **Local refine** — per-plot translation search around the global prior.
4. **Confidence** — weighted blend of edge overlap, improvement, area consistency, and agreement with village drift.

Classical CV only (no custom ML training). Uses the official starter kit for I/O and scoring.

## Setup

```bash
uv sync
```

Download village bundles from [hiring.bhume.in/start](https://hiring.bhume.in/start/) into `data/`:

```
data/34855_vadnerbhairav_chandavad_nashik/
data/12429_malatavadi_chandgad_kolhapur/
```

## Run

```bash
uv run python scripts/run_village.py data/34855_vadnerbhairav_chandavad_nashik
uv run python scripts/run_village.py data/12429_malatavadi_chandgad_kolhapur
```

Optional second argument caps corrected plots (default: 400 Vadnerbhairav, 350 Malatavadi).

## Self-score

```bash
uv run python -c "
from bhume import load, score
v = load('data/34855_vadnerbhairav_chandavad_nashik')
print(score('data/34855_vadnerbhairav_chandavad_nashik/predictions.geojson', v))
"
```

Or upload `predictions.geojson` to the [Test page](https://hiring.bhume.in/test/).

## Debug

```bash
uv run python scripts/debug_plot.py data/34855_vadnerbhairav_chandavad_nashik 1145 1403
uv run python scripts/explore_patches.py
```

## Layout

```
src/           pipeline modules (triage, global/local align, confidence)
scripts/       run_village.py, debug_plot.py
bhume/         official starter kit helpers
data/          village bundles + predictions.geojson
transcripts/   AI session transcripts
```

