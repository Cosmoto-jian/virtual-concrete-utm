#!/usr/bin/env python3
"""Round-2 camera-ready redraw of Fig. 6 without re-running all 90 blind draws.

Reuses pooled E4 draw CSV for panel (b); regenerates the Mix-F K=5 draw-0
fig_payload (1000× Virtual UTM) for panels (a)/(c) under the same seed stream.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surrogate"))
sys.path.insert(0, str(ROOT / "phase3_sim2real"))
sys.path.insert(0, str(ROOT / "phase4"))

from calibrate_sim2real import load_ensemble  # noqa: E402
from machine_coupled import fit_machine_coupled  # noqa: E402
from run_virtual_augmentation_fck import (  # noqa: E402
    ART,
    FIG,
    K_LIST,
    N_DRAWS,
    N_MC,
    OUT,
    REPO_ART,
    SEED,
    WEIGHTS,
    empirical_envelope,
    empirical_fck,
    load_batch,
    make_fig6,
    virtual_population,
)

CSV = OUT / "fck_blind_draws.csv"
REPORT = OUT / "augmentation_report.json"


def rows_from_csv() -> list[dict]:
    rows = []
    with CSV.open() as f:
        for r in csv.DictReader(f):
            for k in (
                "fck_trad_gauss_MPa",
                "fck_trad_en1990_MPa",
                "fck_virt_MPa",
                "K",
                "draw",
            ):
                r[k] = float(r[k]) if "MPa" in k else int(float(r[k]))
            rows.append(r)
    return rows


def main() -> None:
    assert CSV.exists(), f"missing {CSV}"
    assert REPORT.exists(), f"missing {REPORT}"
    payload = json.loads(WEIGHTS.read_text())
    members, T = load_ensemble(payload, "compression")
    report = json.loads(REPORT.read_text())
    all_rows = rows_from_csv()

    batch_results = []
    for bmeta in report["batches"]:
        mix = bmeta["mix"]
        curves = load_batch(mix)
        peaks = np.asarray([c["f_peak_MPa"] for c in curves], dtype=float)
        gt = empirical_fck(peaks)
        by_k = {}
        for K in K_LIST:
            rows = [r for r in all_rows if r["mix"] == mix and int(r["K"]) == K]
            by_k[f"K{K}"] = {"rows": rows}
        batch_results.append(
            {
                "mix": mix,
                "N": len(curves),
                "ground_truth": gt,
                "by_K": by_k,
                "fig_payload": None,
            }
        )

    # Reproduce Mix-F K=5 draw==0 selection from run_batch RNG stream.
    mix = "F"
    curves = load_batch(mix)
    rng = np.random.default_rng(SEED + 17 * ord(mix))
    for _ in range(N_DRAWS):  # advance through all K=3 draws
        rng.choice(len(curves), size=3, replace=False)
    idx = rng.choice(len(curves), size=5, replace=False)  # K=5 draw 0
    cal = [curves[int(i)] for i in idx]
    held = [curves[i] for i in range(len(curves)) if i not in set(int(x) for x in idx)]
    adapter = fit_machine_coupled(members, T, cal, "compression")
    rng_mc = np.random.default_rng(SEED * 100000 + ord(mix) * 1000 + 5 * 100 + 0)
    t0 = time.perf_counter()
    virt = virtual_population(members, T, cal, adapter, rng_mc, n_mc=N_MC)
    print(
        f"Mix F K=5 draw0 fig MC wall={time.perf_counter()-t0:.2f}s "
        f"thermo={virt['thermo_violation_pct']:.2f}%"
    )
    peaks = np.asarray([c["f_peak_MPa"] for c in curves], dtype=float)
    fig_payload = {
        "mix": mix,
        "K": 5,
        "draw": 0,
        "cal": cal,
        "held": held,
        "virt": {
            "eps_grid": virt["eps_grid"].tolist(),
            "q05": virt["q05"].tolist(),
            "q50": virt["q50"].tolist(),
            "q95": virt["q95"].tolist(),
            "peaks": virt["peaks_MPa"].tolist(),
            "fck_virt": virt["fck_virt_5pct_MPa"],
        },
        "fck_true": empirical_fck(peaks)["fck_empirical_5pct_MPa"],
        "env_true": empirical_envelope(curves, virt["eps_grid"]),
        "peaks_all": peaks.tolist(),
    }
    for br in batch_results:
        if br["mix"] == "F":
            br["fig_payload"] = fig_payload

    stem = FIG / "fig6_virtual_augmentation_fck"
    make_fig6(batch_results, stem)
    import shutil

    for dest in (ART, REPO_ART):
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(stem) + ".png", dest / "fig6_virtual_augmentation_fck.png")
    print("copied Fig.6 →", ART / "fig6_virtual_augmentation_fck.png")


if __name__ == "__main__":
    main()
