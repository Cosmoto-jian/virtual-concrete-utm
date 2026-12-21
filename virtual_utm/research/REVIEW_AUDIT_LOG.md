# Round 1 Peer-Review Audit Log — *Engineering Structures* (Elsevier Q1)

**Agent run:** Cosmoto Phase 4 camera-ready freeze (Round 1 Audit & Revision)  
**Branch:** `cursor/concrete-cube-tester-62c7`  
**Unified model:** \(H^1\) Sobolev Meso-PINN — `src/sim/surrogateWeights.json`  
(MD5 matches `research/surrogate/surrogateWeights_H1_pure.json`; \(C^0\) baseline retained only at `research/surrogate/surrogateWeights_C0_baseline.json` for Table E0.)  
**Seed:** 42 throughout.

---

## Reviewer Comment → Revision Map

### Major 1 — Single-model consistency across the entire paper (CRITICAL)

| Comment | Revision |
| --- | --- |
| Figs. 1–4 / Tables A–D2 still reflected pre-\(H^1\) (\(C^0\)) weights while Figs. 5–6 / E0–E4 used \(H^1\). | Re-ran the full evaluation stack on the **one** exported \(H^1\) weight file: `benchmark_phase2.py`, `calibrate_sim2real.py`, `run_ablations.py`, `make_figures.py`, `run_parametric_sweeps.py`, `run_snapback_verification.py`, `run_virtual_augmentation_fck.py`. Re-synced `src/sim/sim2realData.json`. |
| Keep \(C^0\) numbers only in the ablation table. | Table **E0** remains the sole \(C^0\) vs \(H^1\) comparison; all other tables/prose now cite \(H^1\) metrics. |
| Verify 0.00% thermodynamic violation everywhere. | Confirmed **0.00%** on: Phase-2 held-out (42 traj.), Ablation A/B/C blind sets, **56/56** parametric sweep points, **2300** snap-back phase-map points (0 algebraic/geometric mismatches), and **all** Virtual UTM MC trajectories (Application 5.2). |
| Python↔TS parity \(<10^{-3}\) MPa. | `src/sim/aiSurrogate.test.ts` parity fixtures vs `research/eval/parity_fixtures.json` (exported with the same \(H^1\) weights); `npm test` required to pass. |

**Exact metric updates after \(H^1\) re-run (honest deltas vs prior \(C^0\)-era Tables A–D2):**

| Table | Key change (examples) |
| --- | --- |
| A1 in-size machine-coupled | RMSE \(10.157\to10.789\); \(R^2\) \(0.468\to0.398\); UQ cov. \(88.82\to89.63\%\); thermo still \(0.00\%\) |
| A2 cross-size machine-coupled | RMSE \(3.796\to3.933\); \(R^2\) \(0.858\to0.846\); peak err \(4.54\to2.71\%\); thermo \(0.00\%\) |
| B physics compression | RMSE \(1.073\to1.129\); \(R^2\) \(0.989\to0.987\); UQ \(87.13\to94.35\%\); thermo \(0.00\%\) |
| C K=5 machine RMSE | \(9.657\pm0.874\to9.714\pm0.832\) |
| D2 \(\varphi\times\alpha\) \(f_c\) range | \([37.52,44.07]\to[36.30,47.27]\) MPa; friction gains and \(K_m\) LVDT shifts updated (see Table D2) |
| E0–E3, E4 | E0 unchanged by design (ablation); E1–E3 already \(H^1\); E4 regenerated (seed 42; pooled metrics unchanged to reported precision) |

---

### Major 2 — Camera-ready visual fixes (pure `#FFFFFF`, 300 DPI PNG + PDF/SVG)

| Comment | Revision |
| --- | --- |
| `fig0` tension: top actuator cropped. | Pulled tension camera ~14% back and slightly lowered look-at in `src/three/machineScene.ts`; re-captured via `scripts/capture-fig0-white.mjs` (`?bg=white&clean=1`). Compression framing left crisp/centred. |
| `fig2` legend `"Lab (Vu 2020)"` wrong for Marcos panel. | Shared legend → **`"Real lab curve"`**; panels labelled (a)(b)(c). |
| `fig4` regenerate on smooth \(H^1\). | Re-ran `run_parametric_sweeps.py`; Panel (b) friction curves from \(H^1\) forward pass. |
| `fig6`(a) rectangular band cutoff; (b) ambiguous `"Trad"`. | Domain = virtual strain grid edge-to-edge with softened terminal quantile edge; Panel (b) now plots **Gauss 1.645s / EN 1990 / Virtual UTM** at \(K=3\) and \(K=5\) (1-to-1 with Table E4). |
| Polish fig1/3/5 labels & style. | Consistent DejaVu Sans, white facecolor, (a)–(d) panel tags on fig1/fig3; fig5 regenerated with snap-back script. |
| Copy all 8 PNGs to `/opt/cursor/artifacts/`. | Done (fig0–fig6). |

---

### Major 3 — Strict LaTeX & numerical audit + formal log

| Comment | Revision |
| --- | --- |
| Every number in `PHASE4_PAPER_PACKAGE.md` must match fresh CSV/JSON. | Tables A1/A2/B/C/D2 rewritten from `phase4_ablation_report.json` + `parametric_sweep_report.json`; E1–E4 cross-checked against `snapback_report.json` / `augmentation_report.json`. |
| LaTeX table syntax linter. | Added & ran `research/phase4/latex_table_audit.py` — **AUDIT PASSED** on all 12 `\begin{table}` blocks (balanced envs, booktabs, column counts, caption/label, escaped `\%` / `\&`). |
| Citations & DOIs. | Verified present: Vu `10.17632/vy8prn3dfg.1`, Marcos-Meson `10.17632/tjxp7njgt2`, Xiong `10.17632/92sspx9p93`, Salazar `10.17632/vgdwk4yn5j`; Bažant & Cedolin 1991, Rokugo et al. 1986, EN 1990:2002 Annex D, GB/T 50081-2019, GB 50010-2010 referenced in package prose / Table E0–E5 context. |

---

## Minor checks

- [x] Pure white figure backgrounds (`#FFFFFF` / matplotlib `facecolor="white"`).
- [x] No fabricated / smoothed metrics — all from script outputs.
- [x] Thermodynamic violation reported as architectural \(0.00\%\) wherever constrained PINN is evaluated.
- [x] `npm test` + `npm run build` required green before freeze commit.

---

## Artifact paths (Round 1 visual inspection)

1. `/opt/cursor/artifacts/fig0_utm_white_compression.png`
2. `/opt/cursor/artifacts/fig0_utm_white_tension.png`
3. `/opt/cursor/artifacts/fig1_synthetic_benchmark.png`
4. `/opt/cursor/artifacts/fig2_sim2real_curves.png`
5. `/opt/cursor/artifacts/fig3_sample_efficiency_ablation.png`
6. `/opt/cursor/artifacts/fig4_parametric_sweep.png`
7. `/opt/cursor/artifacts/fig5_snapback_verification.png`
8. `/opt/cursor/artifacts/fig6_virtual_augmentation_fck.png`

Repo mirrors: `research/figures/fig*.{png,pdf,svg}` (+ `artifacts/` copies).

---

## Round 2 Re-Review & Sign-Off (Final Polish / 定稿)

Round 1 visual + numerical audit **PASSED**. Four remaining camera-ready micro-defects were fixed and closed:

| # | Defect | Fix | Status |
| --- | --- | --- | --- |
| 1 | Fig. 5(a) legend covered \(f_c=55\) Meso-GT markers | `loc="upper left"` (empty Snap-Back Zone) | **CLOSED** |
| 2 | Fig. 5(c) legend touched ~50 MPa PINN peak | `loc="upper left"` + `ylim=(0, 72)` | **CLOSED** |
| 3 | Fig. 6(a) legend overlapped peaks; orange y≈0 return-to-origin on K=5 cal (Vu `F4-B1-12`) | Legend → `upper right`; `clean_lab_curve()` truncates post-peak low-stress strain walk-back | **CLOSED** |
| 4 | Fig. 6(c) legend cramped above histogram | `ylim=(0, 0.125)` | **CLOSED** |

Refreshed artifacts:

- `/opt/cursor/artifacts/fig5_snapback_verification.png`
- `/opt/cursor/artifacts/fig6_virtual_augmentation_fck.png`

(+ `research/figures/fig5_snapback_verification.{png,pdf,svg}`, `research/figures/fig6_virtual_augmentation_fck.{png,pdf,svg}`)

### Closure checklist

- [x] All Round 1 Major 1–3 + Minor items **CLOSED**
- [x] All Round 2 micro-defects (4/4) **CLOSED**
- [x] `latex_table_audit.py` 12/12 PASS
- [x] `npm test` 35/35 PASS
- [x] `npm run build` PASS
- [x] Thermodynamic violation 0.00% everywhere (held-out / sweeps / phase map / Virtual MC)
- [x] Final freeze manifest written: `research/FINAL_FREEZE_MANIFEST.md`

**Sign-off:** Round 2 complete — package frozen (定稿).
