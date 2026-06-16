"""End-to-end village pipeline."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import rasterio

from bhume.geo import open_imagery
from bhume.io import Village, load, write_predictions
from src.confidence import compute_signals, confidence_from_signals
from src.global_align import estimate_global_shift
from src.local_align import align_plot
from src.triage import TriageAction, triage_village, village_params


def run_pipeline(
    village: Village,
    *,
    max_correct: int | None = None,
    sample_for_triage: list[str] | None = None,
    verbose: bool = True,
) -> gpd.GeoDataFrame:
    params = village_params(village.slug)
    if verbose:
        print(f"Estimating global shift for {village.slug}...")
    global_shift = estimate_global_shift(village)
    if verbose:
        print(
            f"  Global shift: dx={global_shift.dx_m:.1f}m dy={global_shift.dy_m:.1f}m "
            f"(n={global_shift.n_samples}, peak={global_shift.median_peak:.2f})"
        )

    # Triage all plots (or subset)
    plot_list = sample_for_triage or list(village.plots.index)
    if verbose:
        print(f"Triaging {len(plot_list)} plots...")
    triage = triage_village(village, plot_list)

    corrected_rows = []
    flagged_rows = []

    process_plots = [pn for pn, t in triage.items() if t.action == TriageAction.PROCESS]
    if verbose:
        print(
            f"  skip={sum(1 for t in triage.values() if t.action == TriageAction.SKIP)} "
            f"flag={sum(1 for t in triage.values() if t.action == TriageAction.FLAG)} "
            f"process={len(process_plots)}"
        )

    with open_imagery(village.imagery_path) as img_src:
        bnd_ctx = rasterio.open(village.boundaries_path) if village.boundaries_path else None
        try:
            for i, pn in enumerate(process_plots):
                if verbose and i % 50 == 0 and i > 0:
                    print(f"  aligned {i}/{len(process_plots)}...")
                row = village.plots.loc[pn]
                geom = row.geometry
                align = align_plot(village, geom, global_shift, img_src, bnd_ctx)
                if align is None or not align.accepted:
                    flagged_rows.append(
                        {
                            "plot_number": pn,
                            "status": "flagged",
                            "method_note": align.method_note if align else "align_failed",
                            "geometry": geom,
                        }
                    )
                    continue

                utm = align.geometry_4326.centroid
                gdf_tmp = gpd.GeoDataFrame(geometry=[align.geometry_4326], crs="EPSG:4326")
                area = float(gdf_tmp.to_crs(f"EPSG:{32600 + int((utm.x + 180) // 6) + 1}").area.iloc[0])
                signals = compute_signals(align, triage[pn], row, global_shift, area)
                conf = confidence_from_signals(signals)
                corrected_rows.append(
                    {
                        "plot_number": pn,
                        "status": "corrected",
                        "confidence": conf,
                        "method_note": align.method_note,
                        "geometry": align.geometry_4326,
                        "_conf_sort": conf,
                    }
                )
        finally:
            if bnd_ctx is not None:
                bnd_ctx.close()

    for pn, t in triage.items():
        if t.action == TriageAction.FLAG:
            flagged_rows.append(
                {
                    "plot_number": pn,
                    "status": "flagged",
                    "method_note": t.reason,
                    "geometry": village.plots.loc[pn, "geometry"],
                }
            )

    if max_correct is not None and len(corrected_rows) > max_correct:
        corrected_rows.sort(key=lambda r: r["_conf_sort"], reverse=True)
        corrected_rows = corrected_rows[:max_correct]

    for r in corrected_rows:
        r.pop("_conf_sort", None)

    all_rows = corrected_rows + flagged_rows
    if not all_rows:
        return gpd.GeoDataFrame(columns=["plot_number", "status", "confidence", "method_note", "geometry"])

    gdf = gpd.GeoDataFrame(all_rows, crs="EPSG:4326")
    return gdf


def run_village(village_dir: str | Path, *, max_correct: int | None = None) -> Path:
    village = load(village_dir)
    if max_correct is None:
        max_correct = 350 if "malatavadi" in village.slug else 400
    preds = run_pipeline(village, max_correct=max_correct)
    out = write_predictions(Path(village_dir) / "predictions.geojson", preds)
    return out
