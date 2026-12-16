# Statistical analysis of the matched corpus

Reproduce: `python -m repolens_eval stats ...` (see `python/repolens_eval/run_analysis.py`).
Raw numbers: `docs/figures/analysis/analysis-results.json`. Install extras with `pip install -e python[stats]`.

Corpus: 177 matched repos (59 per class), plus a frozen held-out set of 84 repos (28 per class,
disjoint, scored by the frozen `models/matched-v1.json`). Labels come from commit trailers, so
"AI" means *disclosed* AI use. Human repos pre-date 2022-11-30; AI repos are 2025+. **Era remains
confounded with label**, see the placebo test below.

## Does it beat chance, and does it hold out?

| Test | Macro ROC-AUC (95% repo-bootstrap) | Human / AI / hybrid | Accuracy |
|---|---|---|---|
| CV, files | 0.638 (0.596–0.675) | 0.72 / 0.62 / 0.58 | 0.447 |
| CV, repos (mean of file probs) | 0.745 (0.701–0.795) | 0.879 / 0.696 / 0.661 | 0.531 |
| Held-out, files | 0.618 (0.569–0.671) | 0.669 / 0.575 / 0.611 | 0.429 |
| Held-out, repos | 0.743 (0.673–0.807) | 0.853 / 0.658 / 0.719 | 0.571 |

Held-out matches CV, so CV optimism is small. Repo-label permutation (2000 shuffles): null mean
0.501, 95th percentile 0.535, observed 0.638, p = 0.0005 (figure 10).

## Which features carry it

GEE (binomial, independence working correlation, repo-clustered robust SEs), odds ratio per SD,
AI vs human, Benjamini–Hochberg adjusted:

| Feature | OR | p (BH) |
|---|---|---|
| guard_to_logic | 1.92 | 3e-5 |
| halstead_cv | 1.78 | 3e-7 |
| naming_entropy | 1.77 | 3e-6 |
| p_guard | 1.70 | 2e-4 |
| p_comment | 1.58 | 0.025 |
| nesting_variance | 1.47 | 6e-4 |
| glue_prevalence | 1.40 | 2e-4 |
| comment_alignment | 1.17 | 0.02 |
| orphan_ratio | 0.79 | 0.045 |
| clone_fraction | 0.77 | 0.009 |
| p_logic | 0.63 | 6e-5 |

Not significant: p_import, error_uniformity, line_length_cv, p_boilerplate, p_literal.
Ablation (boosted model, macro AUC 0.693 with all features): composition alone 0.667, structure
0.604, error handling 0.621, style spread 0.585; dropping any single group costs ≤ 0.033.
Composition carries the most signal (figure 11).

## Era placebo

Repo-level mean P(AI): human 2019–22 0.283 (reference), human 2014–18 0.282 (AUC vs reference
0.507, p 0.93), trailer-free 2023–24 0.273 (AUC 0.475, p 0.75). Held-out hybrid 0.343 and AI
0.354 separate from the reference (AUC 0.78 and 0.77). No measurable drift across human
cohorts. The 2023–24 cohort may contain undisclosed AI, so this bounds drift from above only.

## Git timeline

Of 59 hybrid repos, 49 had a trailer inside the 300-commit window and style shifts. Share of
detected shifts landing within 10% of history after the first trailer: 0.150 vs 0.099 under
random placement, p = 0.0036. Significant but weak; most shifts are unrelated to AI onset.

## Power and calibration

At the observed effect, human-vs-AI is detected with probability 0.76 at 5 repos per class, 0.96
at 8, 0.998 at 12. Confidence is well calibrated by repo size (ECE 0.014–0.029) and for the main
languages (ECE ≈ 0.04–0.06). It is worse for tsx (0.12), and the c, cpp and java slices are
2–7 repos each, so ignore them.

Leave-one-language-out (file-level macro AUC on the held-out language): go 0.548, javascript
0.615, python 0.65, rust 0.63, typescript 0.709, tsx 0.761. Java (0.285, 4 repos) is too small
to read; c and cpp lack a regime.

## Caveats

- Era is confounded with label; the placebo only shows scores don't drift among human cohorts.
- Trailers capture disclosed AI use only; undisclosed AI in "human" repos would shrink the effect.
- Hybrid is the weakest class (AUC 0.58 file-level).
- Features were chosen while looking at the matched corpus; the held-out set is the clean check,
  and it is small (84 repos).
- Style evidence, not proof of provenance. Do not use it to accuse an individual.

Figures: `docs/figures/analysis/5..12_*.png`.
