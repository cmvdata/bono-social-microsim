# Better Targeting for Spain's Electricity Social Bonus

**A simple 13-feature proxy means test reaches more energy-poor households than the current income-based rule — at the same budget.**

<p align="center">
  <img src="output/figuras/fig2_ei_ee_quadrant.png" width="780" alt="Inclusion and exclusion error: PMT vs income ranking"/>
</p>

Spain's *Bono Social Eléctrico* protects vulnerable households from high electricity bills. The current rule uses self-reported income plus categorical eligibility. The result is that roughly 1 in 3 truly energy-poor households is missed, while many beneficiaries don't need the subsidy. This project asks: can a simple statistical targeting rule do better, using only public data?

## Headline result

Replacing income ranking with a logit-based **Proxy Means Test (PMT)** at the same total budget:

- **+5.8 pp** coverage of energy-poor households under a broad self-reported definition.
- **+7.9 pp** coverage under the EU-SILC official material-deprivation definition.

Both gains are statistically significant (1,000 bootstrap replicates, 95% CIs non-overlapping). The model is **simple** — a logit on 13 features — which means it's interpretable and deployable.

## Why this is non-obvious

- **Cross-target validation.** The PMT trained on one definition of energy poverty also beats income ranking on a *different* definition the model never saw. The signal is real, not overfit.
- **Simplicity is enough.** An L2-regularised logit on 13 features beats income ranking decisively. The marginal gain from adding ML complexity (XGBoost, neural nets) doesn't justify the loss of interpretability.
- **The current rule's main failure** is *not* fraud or moral hazard — it's that income alone misses households with energy-specific vulnerability (cold dwellings, electric heating, large families).

## How it works

- INE's Survey on Income and Living Conditions (ECV), 4 editions 2022–2025, *n* = 110,056 households.
- Three energy-poverty definitions evaluated: broad self-reported, strict intersection, and the EU-SILC official indicator.
- PMT trained on out-of-fold predictions; tested on the latest ECV edition (2025).
- **Heterogeneous cost per household** in the budget allocation (not a flat per-capita simulation).
- 1,000 bootstrap replicates for confidence intervals on inclusion error, exclusion error, and coverage.
- Robustness checks against uniform-cost simulation.

## Stack

Python · pandas · scikit-learn · LaTeX

## Run it

```bash
pip install -r requirements.txt
python scripts/00_descomprimir_ecv.py
python scripts/01_construir_panel.py
pytest                            # 118 tests, ≥80% coverage
```

Microdata are not redistributed (INE licence). Download ECV archives from [INE](https://www.ine.es) into `data/raw/`.

## More

- **Paper**: [`paper/`](paper/) (LaTeX source + compiled PDF)
- **Result tables**: [`output/tablas/`](output/tablas/)
- **Methodology details**: see paper or `src/targeting_budget_comparison.py`
