# Objectives and numeric targets

These targets were fixed on 2 December 2026, before the cross-validation (CV) results, the test check
and the final fit were known. They are not changed after the results arrive. Each one is later reported
as **met**, **not met** or **not measured yet**, with the results file it comes from.

| # | Objective | Target | Measured on | Source of the number |
|---|---|---|---|---|
| O1 | Annotator agreement | Cohen's kappa >= 0.60 between the two LLM annotators | All labelled Source A items | `results/annotation_agreement.json` |
| O2 | Overall quality of the selected system | Pooled out-of-fold Macro F1 >= 0.65 | 5-fold video-grouped CV, pooled out-of-fold predictions | `results/cv/` aggregate JSON |
| O3 | Quality on the minority class | Pooled out-of-fold Against F1 >= 0.45 | Same as O2 | `results/cv/` aggregate JSON |
| O4 | Robustness to an unknown label mix | Balanced-prior Macro F1 no more than 0.05 below the observed-mix Macro F1 | Same as O2 | `results/cv/` aggregate JSON |
| O5 | Robustness to noisy text | Macro F1 drop on the noisy test copy <= 0.02 | Test split and its noisy copy (one test check) | final test-check JSON |
| O6 | Safe output file | 100% of Ids preserved, in input order, on the adversarial 1,000-row mock input | `outputs/mock/input.csv` (duplicates, odd Ids, mixed scripts) | predict / score script output |
| O7 | Usable hosted system | The hosted app predicts 1,000 comments in <= 10 minutes | Hosted app on the free CPU tier | timing recorded by the hosting check |

Notes

- Headline numbers come only from held-out data: pooled out-of-fold predictions and the single test check.
- O1 measures agreement between the two LLM annotators. Agreement with native-speaker human raters is a
  separate check (`scripts/score_calibration.py`, `results/human_calibration.json`) and is reported as
  "not measured yet" until that file exists.
- A target that is missed is reported as missed. No target is lowered after the fact.
