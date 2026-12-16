# Machine_Learning_Group12

90-day repeat-purchase prediction (Machine Learning 2026/2027, Group 12).

## Repository structure

```
Machine_Learning_Group12/
├── data/                                                   # Raw datasets: train, test, clients and Kaggle sample submission
├── Homework/                                               # Homework notebooks and its assignment PDF
├── Final_Project/ # Final project
│   ├── notebooks/
│   │   ├── 01_exploration.ipynb                            # EDA
│   │   ├── 02_preprocessing_benchmarks.ipynb               # Preprocessing + baseline benchmarks
│   │   ├── 03_feature_selection.ipynb                      # Feature selection
│   │   ├── 04_models_and_tuning.ipynb                      # Model comparison and hyperparameter tuning
│   │   ├── 05_open_ended_section.ipynb                     # Open-ended section
│   │   ├── 06_final_evaluation_and_deployment.ipynb        # Final evaluation and test predictions
│   │   ├── project_setup.py                                # Shared helpers: paths, preprocessing pipeline, scoring
│   │   ├── selection_setup.py                              # Feature-selection strategy used inside the pipeline
│   │   └── tuning_setup.py                                 # Fold scoring helpers for tuning (notebook 04)
│   ├── logs/                                               # JSON logs of preprocessing, selection and model results
│   └── *.pdf                                               # Project assignment
├── submissions/                                            # Copies of the CSVs submitted to Kaggle (see purpose.md)
├── moodle_submissions/                                     # Files delivered on Moodle (handout + zipped notebook)
└── environment.yml                                         # Conda environment
```

Section references below read `01 - 1.9` = notebook 01, section 1.9.

---

## I. Identifying Business Needs

### Overview and goals

**Everything & Then Some, Ltd.** is a wholesale company that wants to improve customer retention and target its marketing. For every purchase, we predict whether the same customer buys again within 90 days (`repeat_purchase_90d`, binary classification). The predicted probabilities rank customers by their chance of returning; the labels are submitted to Kaggle, which scores them with F1.

Goals:
- beat the *always-positive* baseline: 56% of purchases are followed by another, so answering "yes" to everyone already scores F1 of 0.72;
- make every preprocessing and modelling choice measured and free of leakage, so that the validation score predicts the score on the later test period.

### Overall process

| Notebook | Step | Output read by the next notebooks |
|---|---|---|
| 01 | Exploration: data quality, missingness, distributions, relations with the target | fix table (last cell) |
| 02 | Preprocessing benchmarks: every choice tested against its alternatives | `logs/preprocessing_log.json` (a `PrepConfig`) |
| 03 | Feature selection strategy | `logs/selection_log.json` |
| 04 | Logistic regression, KNN, bagging, boosting and MLP, each tuned | one log per model in `logs/` |
| 05 | Open-ended section | – |
| 06 | Refit the chosen model on all labelled rows and predict `test.csv` | `submissions/` |

The code shared by the notebooks lives in `project_setup.py` (folds, cleaning, preprocessing chain, benchmark helpers), `selection_setup.py` and `tuning_setup.py`.

### Model assessment approach

We use **time-ordered cross-validation with a 90-day purge** instead of random K-fold, LOO or a random holdout:
- the same customer appears in many rows (median 4, up to 277). In a random split, a customer's later rows sit in training, and their `days_since_previous_purchase` and rolling counts reveal whether an earlier validation row returned within 90 days (01 - 1.8.3);
- the test set is a later period (May 2025 – Oct 2026; the training data ends in Feb 2025).

How it works (02 - 1.2):
- **8 expanding-window folds** (`TimeSeriesSplit`) on the 6 469 informative rows sorted by date. Each validation block is the next ~718 purchases (about one year).
- **Purge:** a training row whose 90-day label window reaches the validation block is removed from training.
- Every fitted value (cleaning parameters, encodings, scalers, selectors) is learned on the training rows of the fold only.
- **Paired comparisons:** all options are scored on the same blocks, and we report the mean fold-by-fold difference ± its SEM. An option replaces the reference only if it gains >= 2 paired SEM on F1 or ROC-AUC and loses >= 2 SEM nowhere. Ties keep the simpler option.
- **Nested CV for tuning** (04): hyperparameters and threshold are chosen on inner purged time-ordered folds inside each outer training set. The outer block is scored once.
- **Deployment** (06) refits on all labelled rows; the purge only matters for validation.

---

## II. Data Exploration and Preprocessing

### Data received

| File | Content |
|---|---|
| `train.csv` | 6,534 purchases x 39 columns, Jul 2015 – Feb 2025, 610 customers, target rate 55.9% |
| `test.csv` | 986 purchases, May 2025 – Oct 2026, 206 customers (94.5% also in train) |
| `clientes.csv` | 1,143 customers x 13 fields (region, joining year, address, ...) |

The columns describe the current purchase (amounts, cost, discounts, number of lines and invoices), the customer's history (`prior_*`, tenure, days since the previous purchase), rolling 30/90/180/365-day counts and spend, 6 categoricals (payment, salesperson, zone, transport, warehouse, document series), identifiers, the date and `random_noise`.

### Key insights (notebook 01)

- **65 rows carry only identifiers and the target** (1.4).
- **Invalid values:** a `1e9` placeholder in `prior_mean_purchase_value` and `spend_365d`, a `-4` placeholder in `days_since_previous_purchase` and `prior_mean_gap_days`, sign errors, and inflated amounts with more than 2 decimals in `spend_365d` and `prior_max_purchase_value` (1.6–1.7).
- **`Custo == 0` in 486 rows** with a positive sale: a cost that was not recorded. These rows return more often (0.677 vs 0.550) (1.6.3.2, 1.9).
- **Two kinds of missing values:** structural (the customer's history is too short for the statistic to exist) and ~3% random-looking blanks, which exact identities or the customer's own earlier rows can recover (1.9).
- **Strong right skew** in almost every numeric column; `Total Portes` and `Total Desc_ Global` are mostly zeros (1.5.1).
- **Categoricals** are dominated by one level. `document_series` tracks the period, `warehouse` is 99.7% one level, and `commercial_zone` is redundant with `commercial_region` (1.5.2, 1.11.3–1.11.4).
- **Strongest signals:** purchase frequency and regularity (rolling counts ρ = 0.35–0.44, mean gap ρ = −0.42). The value of the current purchase says little (1.11.2). Among the categoricals, transport, payment and salesperson are the most associated with the target (Cramér's V 0.20–0.24).
- **Redundancy:** current amounts are near-copies (ρ >= 0.99) and the rolling windows are nested (1.11.1).
- **Repeated customers** call for time-ordered validation (1.8.3). Classes are only mildly imbalanced, so no resampling (1.10).

### Preprocessing decisions

Everything is implemented in `project_setup.py`, and `pp.preprocess` applies it in this order: clean -> engineered features -> outlier treatment -> encoding. Scaling is a step of each model pipeline. The final matrix has **38 columns and no missing value**, so no model needs an imputer.

| # | Issue | Treatment | Explored / tested in | Defined in |
|---|---|---|---|---|
| 1 | 65 rows with no feature | Dropped before modelling; an empty test row would get the training majority class (`test.csv` has none) | 01 - 1.4, 1.4.2 | 01 fix table; 06 - 1.2 |
| 2 | `ID`, `customer_id`, `purchase_date`, `random_noise` | Not predictors (`customer_id` and the date only order the folds and drive the history lookups) | 01 - 1.8.1, 1.8.3; 03 - 1.3 | 03 - 1.3 |
| 3 | `1e9` and `-4` placeholders, negative gaps | Set to NaN, then rebuilt (rows 5–8) | 01 - 1.6.1, 1.7 | 01 fix table; checked in 02 - 2.1 |
| 4 | Negative `spend_365d`; amounts with > 2 decimals in `spend_365d`, `prior_max_purchase_value` | Absolute value; inflated values set to NaN, then rebuilt (rows 8–9) | 01 - 1.6.1, 1.6.3.1 | 01 fix table |
| 5 | `prior_mean_purchase_value` (placeholder, negatives, blanks) | Recomputed as `prior_total_spend / prior_purchase_count` | 01 - 1.6.3, 1.7, 1.9 | 01 fix table |
| 6 | Blank `days_since_previous_purchase` | `tenure` with 1 prior purchase; `tenure − mean_gap x (k − 1)` with >= 2; otherwise the gap to the customer's previous purchase date, also when it is in the same validation/test block; rounded to days | 01 - 1.7, 1.9 | 01 fix table; 02 - 2.1 (same-block rule) |
| 7 | Blank `prior_mean_gap_days` | `(tenure − days_since) / (k − 1)` | 01 - 1.7, 1.9 | 01 fix table |
| 8 | Blank `spend_365d` | 0 with no purchase in 365 days; `spend_180d` if the 180- and 365-day counts match; otherwise the 365-day rolling sum of earlier training purchases, clipped to [`spend_180d`, `prior_total_spend`] | 01 - 1.7, 1.9 | 01 fix table; 02 - 2.1 (clip) |
| 9 | Blank `prior_max_purchase_value` | Largest of the earlier `Total a Pagar`, the earlier `prior_max_purchase_value` and `prior_mean_purchase_value`, capped at `prior_total_spend` | 01 - 1.6.3.1 | 01 fix table |
| 10 | Structural blanks in 7 history statistics | 0, plus the flags `is_first_purchase`, `history_lt_2`, `history_lt_3` | 01 - 1.9, 1.12.1; 02 - 4.1 | 01 fix table; 02 - 4.1 |
| 11 | `Custo == 0` | `median(Custo / Total Liquido) x Total Liquido`, plus the flag `custo_unknown` | 01 - 1.6.3.2, 1.9; 02 - 2.3 (6 variants) | 02 - 2.3 |
| 12 | Blank `payment_type`, `salesperson`, `transport_method` | The customer's last known value, otherwise the training mode | 01 - 1.9; 02 - 2.4 (3 variants) | 02 - 2.4 |
| 13 | Blank `warehouse` | Training mode (the column is later dropped by the encoder) | 01 - 1.9 | 01 fix table |
| 14 | `commercial_zone` level never seen in training (209 test rows) | The customer's last known seen level; otherwise left unseen (frequency 0) | 02 - 2.1 | 02 - 2.1; 06 - 1.2 |
| 15 | `clientes.csv` fields | Keep `customer_since_year` and `commercial_region` (fewer than 10 training customers, blank or absent -> `"Other"`); drop the rest | 01 - 1.8.2; 02 - 4.2 | 01 - 1.8.2; 02 - 4.2 |
| 16 | Engineered features | Keep the 3 short-history flags and `custo_unknown`; drop `years_as_customer` and `has_desc_global` | 01 - 1.12; 02 - 4.1 | 02 - 4.1 |
| 17 | Skew and outliers | `log1p` on 15 monetary and 4 time columns (negatives clipped to 0 first); counts and the zero-heavy `Total Portes`, `Total Desc_ Global` untouched; no row dropped | 01 - 1.5.1; 02 - 3.1–3.6 (7 treatments) | 02 - 3.4–3.6 |
| 18 | Categorical encoding | Count / frequency for `payment_type`, `salesperson`, `transport_method`, `commercial_zone`, `commercial_region` (unseen level -> 0); `warehouse` and `document_series` dropped | 01 - 1.5.2, 1.11.3–1.11.4; 02 - 5.1–5.2, 6.1 (6 encoders) | 02 - 5.2, 6.1 |
| 19 | Scaling | Min-max on the non-binary columns, inside the model pipeline; none for tree models | 02 - 6 (4 scalers); 04 - 2.5.2 | 02 - 6; 04 - 1.3 |
| 20 | Leakage | Every fitted value (cost ratio, modes, kept levels and regions, encodings, scalers) is learned on the training rows of each fold; lookups only go back in time and only read training rows | 02 - 1.2, 2.1 | 02 - 1.2, 2.1 |

---

## III. Binary Classification & Optimization

### Assessment strategy and metrics

- The folds and nested CV of section I. The reference is the always-positive baseline (F1 0.721, ROC-AUC 0.5).
- **F1** (primary): the Kaggle metric.
- **ROC-AUC:** ranking quality, independent of the threshold.
- **Balanced accuracy:** shows what a lower threshold costs on the customers who do not return, which F1 ignores.
- **Brier score** and reliability curves to judge calibration; precision and recall as diagnostics.
- **Threshold:** read for F1 from the precision–recall curve (0.20 to 0.80). Youden's J on the ROC curve raises balanced accuracy but costs about 0.04 F1, so it was rejected (04 - 2.3.3, 2.5.3).
- Each model has two scores: the **development score** (configuration and threshold chosen on the 8 validation blocks, so slightly optimistic) and the **nested score** (the whole tuning procedure, which never sees the outer block).

### Feature selection strategy and results (notebook 03)

The result is a **rule, not a list of columns** (`FeatureSelectionStrategy`), refitted on the training rows of every fit:
1. **Constant check:** drops nothing on this data (2.1).
2. **Redundancy:** |Spearman| >= 0.98, the less relevant copy is dropped (`Total Liquido`, `Total a Pagar`). Stricter thresholds of 0.95, 0.90 and 0.80 lose 3.2–3.7 SEM of F1 (2.2, 2.4).
3. **Five voters:** relevance (|ρ| >= 0.10, or $\chi^2$ p < 0.05 for 0/1 columns), RFECV, forward SFS, L1 and elastic net, with widths and penalties chosen on inner purged folds. A column is kept with a net vote >= 1 (2.3–5).
4. **Width rule:** best inner score. The one-SE rule collapsed to 2–6 columns in the small folds and lost 2.5 SEM of ROC-AUC (5.1–5.2).

**Results:** the vote keeps ~23 of the 38 columns and ties with all columns at best (logistic regression −0.0055 ROC-AUC, 1.96 SEM; trees within noise). `random_noise` is never relevant (1.3). Tested again with each final model in 04, selection gains for none: the logistic regression and KNN lose a little (−0.0055 ROC-AUC and −0.0071 F1, both under 2 SEM), while bagging (−0.0001 F1; the top 20 columns by tree importance, +0.0020) and AdaBoost (+0.0012 F1) stay within noise (04 - 2.1.1, 2.3.9 and the model logs). **Every final model uses all 38 columns.**

### Optimization efforts (notebook 04)

Every algorithm follows the same steps: default model -> one hyperparameter at a time -> threshold -> joint search in nested CV -> calibration (sigmoid, isotonic).

| Algorithm | Search | Result |
|---|---|---|
| Logistic regression (2.1) | Grid: L1 / L2 / elastic net x C = 0.1–10, threshold 0.30–0.70 | No gain over the default (nested F1 0.7484 vs 0.7491). Kept: L2, C = 1, threshold 0.5 |
| KNN (2.2) | Neighbours, weights, distance; nested search | 61 neighbours, Manhattan distance, distance weights, threshold 0.44. F1 0.708 -> 0.756 |
| Bagging (2.3) | 36-combination grid, then a 250-draw randomized search over 12 settings ranked by best F1 | Both tie with the simple candidate: 100 trees, `min_samples_leaf = 25`, threshold 0.41. The default overfits (training F1 0.98, validation 0.68) |
| Boosting (2.4) | AdaBoost, Gradient Boosting and HistGB; randomized search per family | AdaBoost with stumps, 110 estimators, learning rate 0.5, threshold 0.44 |
| MLP (2.5) | One at a time, then a 150-draw randomized search (L-BFGS and Adam) | L-BFGS, `alpha = 10`, one layer of 100 ReLU units, threshold 0.41. The strong penalty removes the overfitting (2.5.7) |

- **Calibration** improved neither the Brier score nor F1 for any model, so all stay uncalibrated.
- Bagging the logistic regression (+0.003 F1, a threshold effect) was not kept (2.3.8).
- In the logistic-regression, bagging and MLP searches the best combinations tie within the inner-fold noise, so the simpler candidate is kept whenever the search does not beat it.

### Comparison of candidate models

Development and nested scores from `logs/*_log.json`:

| Model | Threshold | F1 | ROC-AUC | Balanced acc. | Nested F1 | Nested ROC-AUC |
|---|---|---|---|---|---|---|
| Always positive | – | 0.7208 | 0.5000 | 0.5000 | – | – |
| Logistic regression | 0.50 | 0.7491 | 0.7871 | 0.7175 | 0.7484 | 0.7811 |
| KNN | 0.44 | 0.7559 | 0.7819 | 0.6757 | 0.7421 | 0.7774 |
| Bagging | 0.41 | 0.7508 | 0.7798 | 0.6533 | 0.7426 | 0.7793 |
| AdaBoost | 0.44 | 0.7458 | 0.7728 | 0.6303 | 0.7262 | 0.7622 |
| **MLP** | 0.41 | **0.7571** | **0.7906** | 0.6752 | 0.7461 | **0.7856** |

- Every model beats the baseline mainly in **ranking** (ROC-AUC 0.77–0.79 vs 0.5); the F1 gains are small (+0.025 to +0.036).
- The **MLP** is best on F1 and ROC-AUC, but its gain over the logistic regression (+0.008 F1) is only 1.5 SEM, and more than half of it comes from the lower threshold (+0.003 F1 at 0.5) (04 - 2.5.6).
- The lower thresholds (0.41–0.44) buy F1 with balanced accuracy: at 0.41 the bagging and the MLP say "yes" to about 70% of customers  2.3.3, 2.5.3).
- Three rounds of bagging tuning and two MLP searches all end at F1 ≈ 0.75 and ROC-AUC ≈ 0.78–0.79. The limit is the signal in the 38 columns, which the linear model already captures.
- The logistic regression's development score involves no choice made on the validation blocks. The other models picked their threshold there, so their nested scores are the fairer comparison.

Notebook 06 deploys the model whose log `DEPLOY_LOG_PATH` names; every submission is recorded in `submissions/versions_record.csv`.
