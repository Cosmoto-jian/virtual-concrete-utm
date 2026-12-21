# Review round 3 — comment map

Branch: `cursor/es-manuscript-revision-62c7`.  
Theory closed first in `tex/THEORY_CLOSURE.md`, then writing revised against the JMPS guide (`tex/WRITING_GUIDE_AUDIT.md`).  
Frozen weights and numeric table values unchanged.

## A. Methods vs code

| # | Reviewer finding | Change |
|---|---|---|
| A1 | Global seed-42 claim false | Documented actual seeds: train 11 (tension 14); Ablation A in-size 16; Ablation C `100+17K+draw`; snap-back / Virtual MC 42 |
| A2 | Cross-size not seed-42 random | Described `cal_cross=vu40[:4]+vu70[:2]`, `test_cross=vu_large`; why 70 mm enters calibration |
| A3 | H¹ equations schematic | Stated implemented normalisations/clips and λ values from `train_surrogate.py` |
| A4 | Lab-axis UQ used \|\ε\| | Replaced by `std2=uq_scale*ep_lab+floor*resid_std`; floor tuned on calibration coverage |
| A5 | Snap-back 95% definition | Mean from ensemble-mean curve; s = population std (ddof=0) of five members; one-sided screen |
| A6 | Tension tail polish / residual / E_eff | Documented in theory and methods |
| A7 | Hidden width 96 only | Stated two hidden layers of width 96 |
| A8 | Phase-2 held-out = external generalisation | Stated same reduced generator, not external generalisation |

## B. Scientific contradictions

| # | Reviewer finding | Change |
|---|---|---|
| B1 | Fig. 1 Meso-FEM GT / Phase 2; tension oscillation | Relabelled Meso-GT (reduced solver); removed phase title; oscillation-free claim restricted to compression |
| B2 | Coupled model tracks post-peak decay | Said improves peak location/strain but retains residual plateau (`0.12+0.35*mu`) |
| B3 | Table E1 peak-matched / zero circularity | Removed; reported Meso-GT peak shortfall; independent = fresh teacher run |
| B4 | 95% UQ brackets GT vacuous | Two-sided lower bound not physical; 95% as one-sided screen only |
| B5 | Table D1 validated / scripted cyclic | Changed to identified/evaluated; dropped scripted cyclic; cube cases solver-based |
| B6 | Table E3 K_m^eff undefined; large sizes | Defined as illustrative scale; mid-peak truncation / lower-bound tangents |
| B7 | Identified K_m hits 6000 | Reported 27/180 at 6000, median ≈732; effective fitting parameter; 55/45 heuristic init |
| B8 | K=3 Virtual vs Gaussian edge | Paired diff −0.292 MPa, SE 0.367; 50/90; not a demonstrated advantage |
| B9 | UQ coverage without band width | Band widths stated with coverage |
| B10 | Cutting RMSE nearly in half | Corrected to ~40% (18.107→10.789) |
| B11 | Related-work positioning / PINN naming | Narrow contribution; constrained surrogate (no PDE residual); Rokugo→verified 1985 JSCE DOI; Xiong (2026) |

## C. Presentation

| # | Reviewer finding | Change |
|---|---|---|
| C1 | Abstract rewrite ~220 words | Four-part abstract (~233 words); MD5 removed from abstract |
| C2 | Honest / audit-log voice | Removed; Meso-GT defined once |
| C3 | Internal Phase/Application/frozen labels | Removed from prose; file names → Data availability; no REVISION_LOG pointer |
| C4 | Fig. 0a/0b merge | Merged to Fig.~\ref{fig:fig0}; `\ref` used for figures/tables |
| C5 | Fig. 6 baked title | Title band removed / redrawn without “Fig. 6” in title |
| C6 | Captions self-contained | Three-part captions; removed “Honest winners” |
| C7 | Keywords ≤6 | Six keywords, no math |
| C8 | Bibliography audit notes / Rokugo / Xiong | OpenAlex notes removed; Rokugo1985 verified DOI; Xiong (2026) |
| C9 | Spelling variety | British forms used where edited (normalise, behaviour avoided as unused) |
| C10 | Ablation C non-monotonicity | Softened to descriptive under four draws |

## Remaining blockers (need new experiments)

1. Laboratory-controlled machine-stiffness / snap-back campaign (Vu does not publish \(K_m\)).
2. Measured 3D meso-FEM wall-clock on a stated mesh/workstation (literature hour estimates only).
3. Peak-matched or strength-aligned Meso-GT vs surrogate comparison if critical-stiffness attribution must exclude peak mismatch.
4. Physically bounded \(K_{m,\mathrm{crit}}\) UQ (two-sided intervals currently go negative).
5. Richer residual / envelope calibration so Virtual 5–95% coverage approaches nominal 90%.
6. More than four draws for Ablation C if monotone few-shot claims are required.
7. No-smoother ablation for \(K_{m,\mathrm{crit}}\) attribution.
8. Experimental cross-validation of Vu cylinders vs GB/T cube snap-back cases.
