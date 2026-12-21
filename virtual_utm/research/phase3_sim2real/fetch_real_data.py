#!/usr/bin/env python3
"""Download & curate open-access Mendeley concrete lab curves for Phase 3."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests

try:
    import cloudscraper
except ImportError:  # pragma: no cover
    cloudscraper = None

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "real_lab_benchmark.json"
RAW = ROOT / "_raw_cache"
RAW.mkdir(parents=True, exist_ok=True)

TIMEOUT = 15
SIZE_MAP = {"4": 40, "7": 70, "11": 110, "16": 160}  # diameter mm (H = 2D)
MIX_NOTE = {
    "C": "mix C (Vu 2020 normal-weight)",
    "F": "mix F (Vu 2020 normal-weight)",
    "M": "mix M (Vu 2020 normal-weight)",
}


def scraper():
    if cloudscraper is None:
        return requests.Session()
    return cloudscraper.create_scraper()


def get_dataset(ds_id: str) -> dict:
    r = requests.get(f"https://data.mendeley.com/public-api/datasets/{ds_id}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def download_file(url: str, dest: Path, sc) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    last_err = None
    for attempt in range(4):
        try:
            r = sc.get(url, timeout=TIMEOUT)
            if r.status_code == 200 and not str(r.headers.get("content-type", "")).startswith("text/html"):
                dest.write_bytes(r.content)
                return dest
            # sometimes text/plain curves
            if r.status_code == 200 and "Strain" in r.text[:200]:
                dest.write_text(r.text)
                return dest
            last_err = f"status={r.status_code} ctype={r.headers.get('content-type')}"
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
        time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Failed download {url}: {last_err}")


def parse_vu_txt(text: str) -> tuple[list[float], list[float]]:
    eps, sig = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("strain"):
            continue
        parts = re.split(r"[\s,;]+", line)
        if len(parts) < 2:
            continue
        try:
            e, s = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if e < 0:
            continue
        eps.append(e)
        sig.append(max(0.0, s))
    return eps, sig


def fetch_vu_compression(sc, n_target: int = 54) -> list[dict]:
    meta = get_dataset("vy8prn3dfg")
    files = [f for f in meta["files"] if f["filename"].endswith(".txt")]
    by_bucket: dict[tuple[str, str], list] = defaultdict(list)
    for f in files:
        m = re.match(r"^([CFM])(4|7|11|16)-B(\d+)-(\d+)\.txt$", f["filename"])
        if not m:
            continue
        mix, size, batch, rep = m.groups()
        by_bucket[(mix, size)].append(f)

    # Stratified: ~ equal across mixes×sizes, bias toward 40mm (full softening)
    rng = np.random.default_rng(21)
    selected = []
    quotas = {}
    for mix in "CFM":
        for size in ("4", "7", "11", "16"):
            quotas[(mix, size)] = 6 if size == "4" else 4
    # trim to ~n_target
    while sum(quotas.values()) > n_target:
        # reduce non-40 first
        for k in list(quotas):
            if k[1] != "4" and quotas[k] > 2 and sum(quotas.values()) > n_target:
                quotas[k] -= 1

    for key, q in quotas.items():
        pool = by_bucket.get(key, [])
        if not pool:
            continue
        idx = rng.choice(len(pool), size=min(q, len(pool)), replace=False)
        for i in idx:
            selected.append(pool[int(i)])

    curves = []
    for f in selected:
        m = re.match(r"^([CFM])(4|7|11|16)-B(\d+)-(\d+)\.txt$", f["filename"])
        mix, size, batch, rep = m.groups()
        dest = RAW / "vu" / f["filename"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            download_file(f["content_details"]["download_url"], dest, sc)
            text = dest.read_text(errors="ignore")
            eps, sig = parse_vu_txt(text)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {f['filename']}: {e}")
            continue
        if len(eps) < 8 or max(sig) < 5:
            continue
        D = SIZE_MAP[size]
        peak = float(max(sig))
        peak_i = int(np.argmax(sig))
        curves.append(
            {
                "id": f["filename"].replace(".txt", ""),
                "source": "vu_2020",
                "doi": "10.17632/vy8prn3dfg.1",
                "paper_doi": "10.1016/j.dib.2020.106477",
                "license": "CC BY 4.0",
                "mode": "compression",
                "mix": mix,
                "mix_note": MIX_NOTE[mix],
                "diameter_mm": D,
                "height_mm": 2 * D,
                "batch": int(batch),
                "replicate": int(rep),
                "f_peak_MPa": peak,
                "eps_peak": float(eps[peak_i]),
                "n_points": len(eps),
                "has_full_softening": bool(sig[-1] < 0.25 * peak),
                "strain": [float(x) for x in eps],
                "stress_MPa": [float(x) for x in sig],
            }
        )
        print(f"  vu {f['filename']}: peak={peak:.1f} MPa n={len(eps)} soft={curves[-1]['has_full_softening']}")
    return curves


def fetch_marcos_tension(sc) -> list[dict]:
    meta = get_dataset("tjxp7njgt2")
    f = next(x for x in meta["files"] if x["filename"] == "UTT_mech_ref.xlsx")
    dest = RAW / "UTT_mech_ref.xlsx"
    download_file(f["content_details"]["download_url"], dest, sc)
    import openpyxl

    wb = openpyxl.load_workbook(dest, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h) for h in rows[0]]
    # columns: CMOD, 1_load ... 10_load
    load_cols = [i for i, h in enumerate(header) if "load" in h.lower()]
    area = 80.0 * 80.0  # mm² ligament
    curves = []
    for j, col in enumerate(load_cols):
        cmod, stress = [], []
        for row in rows[1:]:
            if row is None or row[0] is None or row[col] is None:
                continue
            try:
                w = float(row[0])
                load_n = float(row[col])
            except (TypeError, ValueError):
                continue
            if w < 0:
                continue
            cmod.append(w)
            stress.append(max(0.0, load_n / area))
        if len(cmod) < 20:
            continue
        # downsample for compactness
        idx = np.linspace(0, len(cmod) - 1, min(400, len(cmod))).astype(int)
        cmod_s = [float(cmod[i]) for i in idx]
        stress_s = [float(stress[i]) for i in idx]
        peak = float(max(stress_s))
        curves.append(
            {
                "id": f"marcos_utt_ref_{j+1}",
                "source": "marcos_meson_2021",
                "doi": "10.17632/tjxp7njgt2.1",
                "paper_doi": "10.3390/ma14102642",
                "license": "CC BY-NC 3.0",
                "mode": "tension_cmod",
                "material_note": "SFRC (steel-fibre-reinforced) — out-of-domain vs plain-concrete Meso-PINN",
                "specimen": "150 mm cube, 35 mm perimeter notch, 80×80 mm ligament",
                "f_peak_MPa": peak,
                "cmod_peak_mm": float(cmod_s[int(np.argmax(stress_s))]),
                "n_points": len(cmod_s),
                "cmod_mm": cmod_s,
                "stress_MPa": stress_s,
            }
        )
        print(f"  marcos ref {j+1}: peak={peak:.2f} MPa")
    return curves


def fetch_xiong_tension(sc) -> list[dict]:
    meta = get_dataset("92sspx9p93")
    f = meta["files"][0]
    dest = RAW / "Stress-Strain.xlsx"
    download_file(f["content_details"]["download_url"], dest, sc)
    import openpyxl

    wb = openpyxl.load_workbook(dest, data_only=True, read_only=True)
    raw = []
    for sh in wb.sheetnames:
        ws = wb[sh]
        eps, sig = [], []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i == 0:
                continue
            if row is None or row[0] is None or row[1] is None:
                continue
            try:
                # Strain×E-4 → absolute strain
                e = float(row[0]) * 1e-4
                s = float(row[1])
            except (TypeError, ValueError):
                continue
            eps.append(e)
            sig.append(max(0.0, s))
        if len(eps) < 5:
            continue
        raw.append((sh, eps, sig))

    # Deduplicate near-identical sheets (keep 13 unique)
    unique = []
    fingerprints = []
    for sh, eps, sig in raw:
        peak = float(max(sig))
        fp = (round(peak, 3), round(float(eps[min(5, len(eps) - 1)]), 6), round(float(sig[min(5, len(sig) - 1)]), 3))
        if fp in fingerprints:
            continue
        fingerprints.append(fp)
        unique.append(
            {
                "id": f"xiong_{sh}",
                "source": "xiong_2026",
                "doi": "10.17632/92sspx9p93.1",
                "license": "CC BY 4.0",
                "mode": "tension_direct",
                "sheet": sh,
                "f_peak_MPa": peak,
                "eps_peak": float(eps[int(np.argmax(sig))]),
                "n_points": len(eps),
                "strain": [float(x) for x in eps],
                "stress_MPa": [float(x) for x in sig],
            }
        )
        print(f"  xiong {sh}: peak={peak:.2f} MPa")
    return unique


def main() -> None:
    sc = scraper()
    print("Fetching Vu et al. 2020 compression…")
    vu = fetch_vu_compression(sc)
    print("Fetching Marcos-Meson et al. 2021 SFRC CMOD tension…")
    marcos = fetch_marcos_tension(sc)
    print("Fetching Xiong et al. 2026 plain direct tension…")
    xiong = fetch_xiong_tension(sc)

    payload = {
        "version": 1,
        "generated_for": "Phase 3 Sim-to-Real",
        "sources": [
            {
                "id": "vu_2020",
                "doi": "10.17632/vy8prn3dfg.1",
                "paper_doi": "10.1016/j.dib.2020.106477",
                "license": "CC BY 4.0",
                "citation": "Vu, Weiss, Plé, Amitrano (2020), Data in Brief",
                "n_curves_curated": len(vu),
            },
            {
                "id": "marcos_meson_2021",
                "doi": "10.17632/tjxp7njgt2.1",
                "paper_doi": "10.3390/ma14102642",
                "license": "CC BY-NC 3.0",
                "citation": "Marcos-Meson et al. (2021), Materials — SFRC UTT (out-of-domain)",
                "n_curves_curated": len(marcos),
            },
            {
                "id": "xiong_2026",
                "doi": "10.17632/92sspx9p93.1",
                "license": "CC BY 4.0",
                "citation": "Xiong et al. (2026), TUST — plain concrete direct tension",
                "n_curves_curated": len(xiong),
            },
        ],
        "compression": vu,
        "tension_cmod_sfrc": marcos,
        "tension_direct_plain": xiong,
        "summary": {
            "n_compression": len(vu),
            "n_tension_cmod": len(marcos),
            "n_tension_direct": len(xiong),
            "vu_size_counts": {
                str(s): sum(1 for c in vu if c["diameter_mm"] == s) for s in (40, 70, 110, 160)
            },
            "xiong_peak_range_MPa": [
                float(min(c["f_peak_MPa"] for c in xiong)) if xiong else None,
                float(max(c["f_peak_MPa"] for c in xiong)) if xiong else None,
            ],
            "marcos_peak_range_MPa": [
                float(min(c["f_peak_MPa"] for c in marcos)) if marcos else None,
                float(max(c["f_peak_MPa"] for c in marcos)) if marcos else None,
            ],
        },
    }
    OUT.write_text(json.dumps(payload))
    print(f"Wrote {OUT} ({OUT.stat().st_size/1024:.1f} KB)")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
