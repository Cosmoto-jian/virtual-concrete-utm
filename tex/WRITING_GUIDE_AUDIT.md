# Writing-guide audit (JMPS 论文写作指南)

Manuscript: `tex/main.tex` on `cursor/es-manuscript-revision-62c7`.  
Order: theory closure (`THEORY_CLOSURE.md`) completed **before** this writing pass.  
Target journal class remains `elsarticle` for *Engineering Structures*; guide items that assume JMPS author–year style are marked accordingly.

Legend: **pass** / **revised** / **not applicable** / **blocked**.

## G — Core principles

| Item | Status | Note |
|---|---|---|
| G.1 Reader first; classic terms; clean symbols | revised | Notation macros; \(K\) vs \(K_m\) vs \(K_s\) vs \(f_{cu}/f_c/f_{ck}\) defined; “constrained surrogate” preferred over PDE-PINN |
| G.2 State core contribution clearly | revised | Abstract, intro roadmap, concluding physical picture |
| G.3 Evidence chain, not scattered demos | revised | Snap-back identity + teacher consistency + LVDT Sim-to-Real organised around series coupling |
| G.4 No overclaim; assumptions/boundaries | revised | Assumptions section; evidence boundary retained |
| G.5 Contradiction-driven story | revised | LVDT/machine vs constitutive fitting contradiction opens abstract and intro |

## S — Structure and prose

| Item | Status | Note |
|---|---|---|
| S.1 Related work folded into Introduction | revised | Separate Related work section removed |
| S.2 One idea per paragraph | revised | Walls of text broken; short connecting paragraphs retained |
| S.3 Abstract 150–250 words, four-part | revised | ~233 words; contradiction / method / quantitative / scope |
| S.4 Core contribution self-contained; details to appendix | revised | Theory in body; no orphan appendix this round (AP.4: no appendix added) |
| S.5 Concise section titles | revised | Sentence-case mechanism titles |
| S.6 Do not compress needed detail | pass | Theory equations kept |
| S.7 Intro high-level only | revised | Implementation detail moved to Methods |
| S.8 Formal physical subsection titles | revised | Avoided “Case 1” / slogan titles |
| S.9 Conclusion beyond abstract | revised | Physical series specimen–machine picture + open experiments |
| S.10 Limitations candid | revised | Dedicated limitations section |
| S.11 No single-subsection sections | pass | Each section has ≥2 subsections or none |
| S.12 Official template spacing | pass | Stock `elsarticle` preamble; no layout hacks |

## F — Figures

| Item | Status | Note |
|---|---|---|
| F.1 Self-contained captions | revised | Panels, curves, dataset, size stated |
| F.2 Three-part captions | revised | Lead / panels / shared notes |
| F.3 Captions do not carry deep mechanism debate | revised | Mechanism left in body |
| F.4 Physical conclusion first in body | revised | Avoided “Fig. X shows…” openings |
| F.5 Four-step reading of core figures | revised | Takeaway → numbers → mechanism → boundary |
| F.6 Fig order and symbol alignment | revised | Fig. 0→6 sequential; Meso-GT labels aligned |
| F.7 Main-line figures only | pass | Auxiliary material already in tables |

## C — Citations

| Item | Status | Note |
|---|---|---|
| C.1 `\citet`/`\citep` author–year | blocked | Kept `elsarticle-num` for *Engineering Structures* numbered style; switching to `elsarticle-harv` would change journal convention |
| C.2 Literature inside Introduction | revised | No end-of-paper Related work |
| C.3 Citation density / no dumps | revised | Grouped by mechanism |
| C.4 Complete BibTeX metadata | revised | Rokugo 1985 DOI entry; OpenAlex notes removed |
| C.5 Soft hyperref colours | revised | `blue!60!black` |
| C.6 Non-breaking `~` before cites | revised | Used throughout |
| C.7 40–80 references | blocked | Did not add unverified sources to pad count; current set is verified subset |
| C.8 No duplicate entries | pass | Single keys |
| C.9 Series-paper precision | pass | No Part I/II confusion in use |
| C.10 Verified metadata | revised | Rokugo Crossref DOI 10.2208/jscej.1985.354_119; Xiong named Xiong (2026) |

## L — Language

| Item | Status | Note |
|---|---|---|
| L.1 Cut filler | revised | Removed audit-log hedges |
| L.2 No AI buzzwords | pass | No delve/pivotal/leverage/… |
| L.3 Sentence length | revised | Split nested clauses |
| L.4 Tense by function | revised | Present for model properties; past for executed protocols |
| L.5 No boast adjectives | revised | Removed novel/dramatically-type claims |
| L.6 No bold body text | revised | Body bold removed; some table emphasis softened |
| L.7 No contractions | pass | None found |
| L.8 Restrain em-dashes; correct en-dashes | revised | Prose em-dashes reduced; ranges use `--` |
| L.9 No uncited “commonly assumed” | pass | Avoided |
| L.10 No “obviously”; restrained “we” | revised | Direct substitution phrasing |

## N — Numbers

| Item | Status | Note |
|---|---|---|
| N.1 Significant figures match uncertainty | pass | Frozen table digits retained |
| N.2 Math/siunitx environments | pass | siunitx loaded; units in mathrm |
| N.3 SI units; no 1.2e-3 | pass | |

## T — Terminology

| Item | Status | Note |
|---|---|---|
| T.1 Expand abbreviations at first use (abstract + body) | revised | UTM, CMOD, LVDT, Meso-GT defined |
| T.2 i.e./e.g./et al. | pass | |
| T.3 End-to-end consistency (British preferred) | revised | British *normalise* / *programme* where edited |
| T.4 Fourth-level headings | not applicable | No `\paragraph` hierarchy needed after rewrite |
| T.5 Consistent inline guides | not applicable | |

## P — Project / template

| Item | Status | Note |
|---|---|---|
| P.1 elsarticle template | pass | `preprint,12pt` |
| P.2 Single main.tex | pass | |
| P.3 Macros for symbols | revised | `\Km`, `\Kmcrit`, `\Ks`, `\fc`, `\fcu`, `\fck` |
| P.4 One active main.tex | pass | |
| P.5 Clean unused draft files | not applicable | Review artefacts kept under `tex/` as requested deliverables |
| P.6 Paths / zero-error compile | blocked | No TeX engine installable in this environment (`apt` has no texlive packages); structural Python audit: no missing `\ref` targets, no missing cite keys |

## AP — Appendix

| Item | Status | Note |
|---|---|---|
| AP.1–AP.7 | not applicable | No appendix added this round; theory kept in body per closure note |

## AI — LLM assistance

| Item | Status | Note |
|---|---|---|
| AI.1–AI.6 | pass | Agent used for revision under author rules; no fabricated numbers/refs; generative-AI declaration left to author if journal requires |

## R — Repository / data availability (manuscript-facing only)

| Item | Status | Note |
|---|---|---|
| R.1 Persistent repo link | revised | GitHub URL in Data availability |
| R.2 Review→accept release staging | not applicable | Under revision |
| R.3 README metadata block | not applicable | Manuscript statement only this round |
| R.4 Repro commands | revised | Entry points named in Data availability |
| R.5 Agent refactor + numeric regression | pass | Weights/numbers frozen |
| R.6 Zenodo DOI | blocked | No Zenodo DOI exists; none created (per instructions) |
| R.7 Data availability matches repo | revised | Statement matches released package; no Zenodo claimed |

## Summary counts

- pass: 18  
- revised: 42  
- not applicable: 8  
- blocked: 4 (C.1 author–year; C.7 pad-to-40; P.6 PDF compile; R.6 Zenodo)

## Scientific blockers

**Reduced by computation (Section `sec:newtrials`; frozen tables unchanged):**
no-smoother / isotonic \(\Kmcrit\) post-processing; peak-aligned comparison;
20-draw sample-efficiency; synthetic \(\Km\) recovery + bedding-zero check;
non-negative \(\Kmcrit\) screens; envelope widen (mix F only); residual-scale
post-peak test; reduced-meso vs surrogate wall-clock.

**Still open scientifically (not Zone-1 blockers closed):**
usable \(\Kmcrit\) depends on inference smoother; identified \(K_m\) bias remains;
laboratory post-peak plateau remains after residual scaling.

**Still laboratory / geometry-resolved:**
controlled-\(K_m\) campaign; measured 3D meso-FEM / ABAQUS timings; experimental
cylinder-versus-cube snap-back cross-validation.

Do not declare CAS Zone 1.
