# Reading the Court

**Gaussian process classification for shot-make probability in basketball**
BSc Artificial Intelligence thesis · Radboud University · June 2026
Supervisors: Dr. Max Hinne, David Leeftink

📄 **[Read the thesis (PDF)](paper/reading-the-court.pdf)**

---

## The question

How likely is a given player to make a shot from a given spot on the court? Most approaches either split the court into fixed zones or borrow league-wide templates. This thesis instead models each player's shot-make probability as a **smooth surface learned from that player's own shots**, using a Gaussian process (GP) classifier, and asks:

> Does a GP classifier, applied directly to shot-make probability, outperform standard baselines, and does adding game context improve it further?

| Stephen Curry | LeBron James | Kevin Durant |
|:---:|:---:|:---:|
| ![Curry](results/full/full_gp_location_surface_stephen_curry.png) | ![LeBron](results/full/full_gp_location_surface_lebron_james.png) | ![Durant](results/full/full_gp_location_surface_kevin_durant.png) |

*Location-only GP surfaces: predicted FG% across the half court, 2012–13 to 2018–19.*

## Approach

- **Data:** every field-goal attempt for three focal players chosen as shot-profile archetypes (Curry: perimeter shooter, LeBron: interior/versatile, Durant: mid-range), seven regular seasons, 10,000–12,000 shots each. The main comparison is replicated on the **30 highest-volume players** in the same window.
- **Models:**
  - *Location-only GP*: sparse variational GP (200 inducing points), Bernoulli likelihood with probit link, Matérn-5/2 kernel with separate length-scales for court width and depth.
  - *Context-augmented GP*: adds an additive context kernel over opponent strength, time remaining, home/away, three-pointer, and action type (dunk, layup, hook/floater).
- **Baselines:** intercept-only, binned empirical-Bayes shrinkage, and logistic regression on 100 RBF features.
- **Evaluation:** log loss (primary), Brier score with Murphy decomposition, expected calibration error, ROC-AUC; Wilcoxon signed-rank tests with Bonferroni correction; BIC/AIC and BIC Bayes factors.
- **Hypotheses:** H1 spatial advantage, H2 robustness with limited training data (rookie seasons), H3 context improves prediction.

## Key findings

| | Log loss (↓) | | | |
|---|---|---|---|---|
| **Player** | Binned EB | Logistic RBF | **GP location** | GP context |
| Stephen Curry | 0.6836 | 0.6799 | **0.6746** | 0.6778 |
| LeBron James | 0.6187 | 0.6141 | 0.6114 | **0.6027** |
| Kevin Durant | 0.6536 | 0.6484 | 0.6456 | **0.6393** |

- **H1, spatial advantage: partly supported.** The location-only GP has the lowest log loss of the location models for all three players and significantly beats the binned baseline, but is statistically indistinguishable from logistic RBF. Across the 30-player study it beats intercept-only for all 30, binned EB for 23/30 and logistic RBF for 26/30.
- **H2, low-data robustness: not supported.** On rookie seasons, the GP stays about as stable as a shrinkage baseline rather than degrading more gracefully. Unregularised logistic RBF is the one that breaks down at small sample sizes.
- **H3, context helps: for players with varied shot types.** Context improves log loss for LeBron and Durant but not Curry, and the gain is driven almost entirely by whether the shot was a dunk. Across 30 players, context helps 23/30, mostly interior scorers.
- **Honest caveat:** discrimination is weak for every model (best ROC-AUC ≈ 0.71). Location and light context explain only a small part of whether a shot goes in, especially for perimeter shooters.

Full results, limitations and discussion are in the [thesis](paper/reading-the-court.pdf).

## Repository layout

```
data/       per-player shot CSVs (created by preprocess_players.py)
results/    saved metrics (CSV) and figures for every experiment
  full/        H1 + H3, three focal players
  h2_limited/  H2 rookie-season experiment
  broad/       30-player generalisation study
paper/      thesis PDF
*.py        pipeline scripts (run from the repo root)
```

## Reproducing the results

**1. Install**
```bash
pip install -r requirements.txt
```

**2. Get the data.** Download *NBA Shot Locations 1997–2020* from [Kaggle](https://www.kaggle.com/datasets/jonathangmwl/nba-shot-locations) and place `NBA Shot Locations 1997 - 2020.csv` in `data/`. The raw file is not committed (818 MB).

**3. Run the pipeline** (from the repo root)

| Step | Script | What it does |
|---|---|---|
| Prepare | `preprocess_players.py` | Extracts per-player shot sets with the train/test split |
| H1 | `baselines.py`, `gp_location.py` | Baselines and location-only GP |
| H3 | `gp_context.py`, `diagnostic_random_restarts.py` | Context GP and output-scale sensitivity check |
| H2 | `gp_h2_limited_data.py` | Rookie-season limited-data experiment |
| Analysis | `model_comparison.py`, `spatial_stratification.py`, `unified_comparison.py` | Wilcoxon, BIC/AIC, per-region metrics, summary tables |
| Broad study | `broad_study.py` → `broad_context.py` → `broad_generalisation_stats.py` | 30-player replication |
| Figures | `visualize.py` | Shot charts |

Shared code lives in `kernels.py` (GP model and training loop) and `gp_utils.py` (data loading, metrics, plots). Scripts with a `DATASET` switch take `"full"` (three focal players) or `"broad"` (30 players).

## Built with

Python · PyTorch · GPyTorch · scikit-learn · SciPy · pandas · NumPy · Matplotlib
