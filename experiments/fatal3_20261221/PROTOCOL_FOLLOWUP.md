# Follow-up protocol (specified before scoring)

Frozen weights MD5 `0170b8c0510199986d791d80a17f209c` unchanged.

## Problem 3 correction (no new model unless paired mismatch warrants it)

From archived `problem3_held_alpha_star.csv`, compute for each held-out curve:
- `delta_plateau = plateau_ratio_pred - lab_plateau_ratio`
- keep `rmse_postpeak`
- truncation flag: laboratory final stress / peak > 0.20 (curve ends before near-zero softening)

Do **not** treat `plateau_ratio_pred > 0.25` as evidence that predictions sit above laboratory late-tail stress.

## Problem 1 — derivative-estimation change (no released smoother)

On the **raw** ensemble-mean curve (no 2-pass 3-point smoother):

**`ls_slope_W5`:** for each post-peak index \(i\), estimate \(\mathrm{d}\sigma/\mathrm{d}\varepsilon\) by ordinary least squares of \(\sigma[i:i+5]\) versus \(\varepsilon[i:i+5]\) (window length 5, fixed a priori). Then
\[
K_{m,\mathrm{crit}}=\max\{-K_s:K_s<0\},\quad K_s=\frac{A}{1000\,L}\frac{\mathrm{d}\sigma}{\mathrm{d}\varepsilon}.
\]
Compare to Meso-GT from frozen `parity_Km_crit.csv`. Also report raw finite-difference and released smoother baselines (already known). No tuning on Table E1 errors.

## Problem 2 — early-loading compliance separator (one shot)

On synthetic series-coupled curves only:

1. Early window: stresses in \([0.05,0.25]\times\sigma_{\mathrm{peak}}\) on the apparent axis.
2. Fit linear \(\varepsilon_{\mathrm{app}}\) vs \(\sigma\) → total compliance \(C_{\mathrm{tot}}\).
3. On the rigid-frame surrogate specimen curve, fit the same stress window → \(C_{\mathrm{spec}}\).
4. \(C_{\mathrm{mach}}=\max(C_{\mathrm{tot}}-C_{\mathrm{spec}},10^{-8})\), \(\hat K_m=A/(C_{\mathrm{mach}}\,1000\,L)\), clip to \([60,6000]\).
5. Bedding forced to 0 (all residual compliance attributed to the frame).

No further identifier search after seeing errors.

## Problem 3 model change gate

Only if mean `delta_plateau` is significantly positive (prediction late-tail ratio systematically above laboratory). Otherwise leave model unchanged; keep Fig.~2(a) as a single illustrated case.
