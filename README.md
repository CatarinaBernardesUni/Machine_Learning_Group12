# Machine_Learning_Group12

90-day repeat-purchase prediction (Machine Learning 2026/2027, Group 12).

## Repository structure

```
Machine_Learning_Group12/
├── data/                                                   # Raw datasets: train, test, clients and Kaggle sample submission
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
│   │   └── tuning_setup.py                                 # Selection procedure and fold scoring helpers for tuning (notebook 04)
│   ├── logs/                                               # JSON logs of preprocessing, selection and model results
│   └── *.pdf                                               # Project assignment
├── submissions/                                            # CSVs submitted to Kaggle, written by notebook 06, and versions_record.csv
└── environment.yml                                         # Conda environment
```

Section references below read `01 - 1.9` = notebook 01, section 1.9.

## Environment and how to run

The results were produced with Python 3.13.5 and the exact package versions pinned in `environment.yml` (scikit-learn 1.9.0, pandas 3.0.3, numpy 2.4.6, ...). Create and activate the environment:

```
conda env create -f environment.yml
conda activate machine_learning_group12
```

Then:
- open the notebooks from `Final_Project/notebooks/` (data, logs and submissions are read and written through paths relative to that folder);
- run them in order, 01 -> 06: each notebook reads the logs written by the previous ones (see the table in section I);
- notebook 04 saves its search results in `Final_Project/notebooks/tuning_cache/`. A second run reads them instead of searching again; delete the folder to recompute everything.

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
- **Paired comparisons:** all options are scored on the same blocks, and we report the mean fold-by-fold difference +/- its SEM. An option replaces the reference only if it gains >= 2 paired SEM on F1 or ROC-AUC and loses >= 2 SEM nowhere. Ties keep the simpler option.
- **Nested CV for tuning** (04): hyperparameters, threshold and calibration are chosen on inner purged time-ordered folds inside each outer training set. The outer block is scored once. The logged model comes from the same search run once on all the training rows, unless the search does not beat the default model (the logistic regression keeps its default; section III).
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

"01 fix table" below is the last cell of notebook 01, *List of things to fix in the next section*.

| # | Issue | Treatment | Explored / tested in | Defined in |
|---|---|---|---|---|
| 1 | 65 rows with no feature | Dropped before modelling; an empty test row would get the training majority class (`test.csv` has none) | 01 - 1.4, 1.4.2 | 01 fix table; 06 - 1.2 |
| 2 | `ID`, `customer_id`, `purchase_date`, `random_noise` | Not predictors (`customer_id` and the date only order the folds and drive the history lookups) | 01 - 1.8.1, 1.8.3; 03 - 1.3 | 03 - 1.3 |
| 3 | `1e9` and `-4` placeholders, negative gaps | Set to NaN, then rebuilt (rows 5–8) | 01 - 1.6.1, 1.7 | 01 fix table; checked in 02 - 2.1 |
| 4 | Negative `spend_365d`; amounts with > 2 decimals in `spend_365d`, `prior_max_purchase_value` | Absolute value; inflated values set to NaN, then rebuilt (rows 8–9) | 01 - 1.6.1, 1.6.3.1 | 01 fix table |
| 5 | `prior_mean_purchase_value` (placeholder, negatives, blanks) | Recomputed as `prior_total_spend / prior_purchase_count` | 01 - 1.6.3, 1.7, 1.9 | 01 fix table |
| 6 | Blank `days_since_previous_purchase` | `tenure` with 1 prior purchase; `tenure − mean_gap x (k − 1)` with >= 2; otherwise the gap to the customer's previous purchase date, also when it is in the same validation/test block; rounded to days | 01 - 1.7, 1.9 | 01 fix table; 02 - 2.1 (same-block rule) |
| 7 | Blank `prior_mean_gap_days` | `(tenure − days_since) / (k − 1)` | 01 - 1.7, 1.9 | 01 fix table |
| 8 | Blank `spend_365d` | 0 with no purchase in 365 days; `spend_180d` if the 180- and 365-day counts match; otherwise the 365-day rolling sum of the customer's earlier purchases, clipped to [`spend_180d`, `prior_total_spend`] | 01 - 1.7, 1.9 | 01 fix table; 02 - 2.1 (clip) |
| 9 | Blank `prior_max_purchase_value` | Largest of the earlier `Total a Pagar`, the earlier `prior_max_purchase_value` and `prior_mean_purchase_value`, capped at `prior_total_spend` | 01 - 1.6.3.1 | 01 fix table |
| 10 | Structural blanks in 7 history statistics | 0, plus the flags `is_first_purchase`, `history_lt_2`, `history_lt_3` | 01 - 1.9, 1.12.1; 02 - 4.1 | 01 fix table; 02 - 4.1 |
| 11 | `Custo == 0` | `median(Custo / Total Liquido) x Total Liquido`, plus the flag `custo_unknown` | 01 - 1.6.3.2, 1.9; 02 - 2.3 (6 variants) | 02 - 2.3 |
| 12 | Blank `payment_type`, `salesperson`, `transport_method` | The customer's last known value, otherwise the training mode | 01 - 1.9; 02 - 2.4 (3 variants) | 02 - 2.4 |
| 13 | Blank `warehouse` | Training mode (the column is later dropped by the encoder) | 01 - 1.9 | 01 fix table |
| 14 | `commercial_zone` level never seen in training (209 test rows) | The customer's last known seen level (199 of the 209 rows); otherwise left unseen (frequency 0, 10 rows) | 02 - 2.1 | 02 - 2.1; 06 - 1.2 |
| 15 | `clientes.csv` fields | Keep `customer_since_year` and `commercial_region` (fewer than 10 training customers, blank or absent -> `"Other"`); drop the rest | 01 - 1.8.2; 02 - 4.2 | 01 - 1.8.2; 02 - 4.2 |
| 16 | Engineered features | Keep the 3 short-history flags and `custo_unknown`; drop `years_as_customer` and `has_desc_global` | 01 - 1.12; 02 - 4.1 | 02 - 4.1 |
| 17 | Skew and outliers | `log1p` on 15 monetary and 4 time columns (negatives clipped to 0 first); counts and the zero-heavy `Total Portes`, `Total Desc_ Global` untouched; no row dropped | 01 - 1.5.1; 02 - 3.1–3.6 (7 treatments) | 02 - 3.4–3.6 |
| 18 | Categorical encoding | Frequency encoding (the `count / frequency` encoder: each level becomes its share of the training rows, unseen level -> 0) for `payment_type`, `salesperson`, `transport_method`, `commercial_zone`, `commercial_region`; it replaced the baseline one-hot encoding (62 -> 38 columns); `warehouse` and `document_series` dropped | 01 - 1.5.2, 1.11.3–1.11.4; 02 - 5.1–5.2, 6.1 (6 encoders) | 02 - 5.2, 6.1 |
| 19 | Scaling | Min-max on the non-binary columns, inside the model pipeline; none for tree models | 02 - 6 (min-max, robust, standard, none); 04 - 2.5.2 | 02 - 6; `pp.scale_step` and the `ts.make_*` pipelines (04 - 2.2.1, 2.5) |
| 20 | Leakage | Every fitted value (cost ratio, modes, kept levels and regions, encodings, scalers) is learned on the training rows of each fold; lookups only go back in time and only read training rows | 02 - 1.2, 2.1 | 02 - 1.2, 2.1 |

---

## III. Binary Classification & Optimization

### Assessment strategy and metrics

- The folds and nested CV of section I. The reference is the always-positive baseline (F1 0.721, ROC-AUC 0.5).
- **F1** (primary): the Kaggle metric.
- **ROC-AUC:** ranking quality, independent of the threshold.
- **Balanced accuracy:** shows what a lower threshold costs on the customers who do not return, which F1 ignores.
- **Brier score** and reliability curves to judge calibration; precision and recall as diagnostics.
- **Threshold:** a tuned setting, chosen for F1 on the inner out-of-fold probabilities among the 61 cut-offs from 0.20 to 0.80 (`ts.THRESHOLD_GRID`). 0.5 gets no preference. On the out-of-time predictions of each logged model, Youden's J on the ROC curve raises balanced accuracy but costs 0.02–0.04 F1 against 0.5 (0.11 for the MLP, whose network in fold 1 gives every customer about the same probability), so F1 is read from the precision–recall side (04 - 2.1.4, 2.2.4, 2.3.4, 2.4.4, 2.5.4; diagnostics). The logistic regression keeps 0.5: the threshold chosen on its inner folds does not pass the rule against 0.5 (2.1.4).
- **Scores:** for KNN, bagging, boosting and the MLP, every score in the log (F1, ROC-AUC, balanced accuracy, Brier) is the **nested** estimate of the selection procedure: no choice inside it sees the outer block. The search spaces of the bagging and the MLP were set after reading the outer blocks (04 - 2.3.2, 2.5.2), a step the estimate does not repeat, so those two can be slightly optimistic (04 - 1.2). The logistic regression (2.1) keeps the default model, because its search does not beat it: its log gives the out-of-time score of that fixed model, which chooses nothing on the blocks, and the nested score of its grid search, whose grid was set the same way (2.1.2–2.1.3).

### Feature selection strategy and results (notebook 03)

The result is a **rule, not a list of columns** (`FeatureSelectionStrategy`), refitted on the training rows of every fit:
1. **Constant check:** drops nothing on this data (2.1).
2. **Redundancy:** |Spearman| >= 0.98, the less relevant copy is dropped (`Total Liquido`, `Total a Pagar`). Stricter thresholds of 0.95, 0.90 and 0.80 lose 2.9–3.7 SEM of F1 (2.2, 2.4).
3. **Five voters:** relevance (|ρ| >= 0.10 for measurements, Cramér's V >= 0.10 for 0/1 columns), RFECV, forward SFS, L1 and elastic net, with widths and penalties chosen on inner purged folds. A column is kept with a net vote >= 1 (2.3–5).
4. **Width rule:** best inner score, for the RFECV width and the L1 and elastic-net penalties. The one-SE rule collapsed to 2–6 columns in the small folds and lost 2.5 SEM of ROC-AUC (5.1–5.2).

**Results:** the vote keeps ~25 of the 38 columns and ties with all columns at best (logistic regression −0.0062 ROC-AUC, 1.8 SEM; trees within noise). `random_noise` is never relevant (1.3). Tested again in 04 with each final model (the logistic regression at 0.5, the others with the threshold chosen on the inner folds), selection gains 2 SEM of F1 only for the bagging:

| Model | ΔF1 (SEM) | ΔROC-AUC (SEM) | Section |
|---|---|---|---|
| Logistic regression | −0.0026 (0.0019) | −0.0062 (0.0035) | 03 - 5.2, cited in 04 - 2.1.1 |
| KNN | +0.0222 (0.0199) | −0.0063 (0.0032) | 04 - 2.2.5 |
| **Bagging** | **+0.0049 (0.0021)** | +0.0003 (0.0015) | 04 - 2.3.5 |
| Boosting (HistGB) | +0.0014 (0.0016) | +0.0006 (0.0036) | 04 - 2.4.5 |
| MLP | −0.0072 (0.0032) | −0.0073 (0.0029) | 04 - 2.5.5 |

**The bagging fits the notebook 03 selection inside its pipeline** (2.3 SEM of F1, better in 6 of 8 folds, ROC-AUC unchanged); its threshold is chosen again with the selection inside every fit (0.43). The evidence is thin: the bagging settings were searched on all the columns, so the check is not nested (the nested estimate of the whole procedure, selection included, is F1 0.7443 against 0.7379 on all the columns; 04 - 2.3.5), and on the candidate of 2.3.6 the same vote stays at 1.7 SEM. A selection by the trees' own importance does not pass: +0.0092 F1 in the nested check, 1.5 SEM (04 - 2.3.6). **Every other final model uses all 38 columns.**

### Optimization efforts (notebook 04)

All five models are tuned by one procedure (04 - 1.2, `ts.inner_choice` in `tuning_setup.py`), first applied to the logistic regression (2.1.3). It runs the same search twice, with the same space, scorer, number of draws and seed (steps 1 and 2), then compares it with the default model (step 3):
1. **Final choice** (`ts.final_search`): one search on all 6,469 training rows, with time-ordered purged inner folds. On those inner folds only, it ranks every combination by its best F1 over the 61 thresholds, then chooses the calibration of the winner (none, sigmoid or isotonic; a tie keeps none) and its threshold. The winner, refitted on all the training rows, is the logged model.
2. **Estimate** (`ts.nested_search`): the same search inside each of the 8 outer folds, scored once on its validation block. Its means are the scores in the log.
3. **Against the default**, with the rule of the logistic regression's grid search (2.1.3): the estimate is paired by fold with the default model of the section at threshold 0.5 (`ts.versus_defaults`, which applies `pp.decide`). The tuned model is kept only if it gains 2 SEM in F1 or ROC-AUC and loses 2 SEM in neither; otherwise the default stays.

Each search space covers the settings of its model's one-at-a-time analysis (2.2.2 to 2.5.2). The default models, the one-at-a-time sweeps, the threshold curves and the calibration checks on the outer blocks are **diagnostics**: they help to read the models but choose nothing.

| Algorithm | Search space | Logged model (final search on all training rows) |
|---|---|---|
| Logistic regression (2.1) | Grid of 15: L2 / L1 / elastic net (`l1_ratio` 0.5) x 5 values of C from 0.1 to 10 | The search picks L1, C = 3, threshold 0.40, no calibration, but does not beat the default (nested F1 0.7439, ROC-AUC 0.7844 against 0.7490, 0.7869; 2.1.3). Kept: the default, L2, C = 1, threshold 0.5 |
| KNN (2.2) | Grid of 72: `n_neighbors` 1–151 (12 values), uniform or distance weights, `p` = 1, 2, 3 | 61 neighbours, Manhattan distance, distance weights, threshold 0.39 |
| Bagging (2.3) | 250 random draws over 12 settings of the bagging and its trees (2.3.3) | 100 trees of depth ≤ 6 with ≤ 16 leaves of ≥ 75 rows, entropy, light pruning, 56% of the rows and 61% of the columns per tree, the notebook 03 selection, threshold 0.43 |
| Boosting (2.4) | One combined search over the three families: 60 random draws each for Gradient Boosting and HistGB, and AdaBoost's whole space of 30, so 150 combinations; the family is chosen on the inner folds like any other setting | HistGB: 130 iterations, learning rate 0.03, ≤ 7 leaves, L2 penalty 1, 63 bins, threshold 0.39 |
| MLP (2.5) | 150 random draws (L-BFGS or Adam, then penalty, layers, activation, iterations and Adam's own settings) | L-BFGS, logistic activation, `alpha` = 0.80, layers of 32 and 16 units, at most 100 iterations, threshold 0.44. No overfitting (2.5.6) |

**Against the default** (step 3), paired by outer fold. Every tuned model passes the rule of 2.1.3, so the tuned models are logged:

| Model | Default at 0.5 (F1, ROC-AUC) | Tuned, nested (F1, ROC-AUC) | ΔF1 (SEM) | ΔROC-AUC (SEM) | Passes on |
|---|---|---|---|---|---|
| KNN | 0.7088, 0.7193 | 0.7436, 0.7631 | +0.0348 (0.0033) | +0.0438 (0.0121) | F1 and ROC-AUC |
| Bagging | 0.6767, 0.6747 | 0.7379, 0.7791 | +0.0613 (0.0133) | +0.1044 (0.0141) | F1 and ROC-AUC |
| Boosting vs AdaBoost | 0.7138, 0.7603 | 0.7421, 0.7794 | +0.0283 (0.0128) | +0.0190 (0.0044) | F1 and ROC-AUC |
| Boosting vs Gradient Boosting | 0.7076, 0.7462 | 0.7421, 0.7794 | +0.0345 (0.0177) | +0.0331 (0.0112) | ROC-AUC |
| Boosting vs HistGB | 0.7061, 0.7518 | 0.7421, 0.7794 | +0.0360 (0.0182) | +0.0276 (0.0098) | ROC-AUC |
| MLP | 0.7282, 0.7770 | 0.7507, 0.7831 | +0.0225 (0.0151) | +0.0061 (0.0030) | ROC-AUC |

- In the final search of every model the best combinations are within 0.0012–0.0033 of each other, while the inner score moves by about 0.02 between inner folds. The search chooses between near-ties, and its choice changes from one outer fold to the next. The nested estimate includes that noise.
- **Calibration** is chosen inside each search. Every final search kept none. On the logged model of each section (04 - 1.2), sigmoid and isotonic lower the Brier score beyond noise for no model; in fold 1, with 580 training rows, isotonic lowers the ROC-AUC of the bagging from 0.731 to 0.701 and flattens the MLP to 0.500 (04 - 2.1.5, 2.2.4, 2.3.4, 2.4.4, 2.5.4).
- Bagging the logistic regression (at best +0.0025 F1, SEM 0.0029, a threshold effect) was not kept (2.3.6).

### Comparison of candidate models

Scores from `logs/*_log.json`. For KNN, bagging, boosting and the MLP every score is the nested estimate of their search; for the bagging it is the nested estimate of the whole procedure, selection included (04 - 2.3.5; on all the columns: F1 0.7379, ROC-AUC 0.7791). For the logistic regression they are the scores of the fixed default model on the 8 blocks (its Brier score is from 04 - 2.1.5); the nested estimate of its grid search is F1 0.7439 and ROC-AUC 0.7844.

| Model | Threshold | F1 | ROC-AUC | Balanced acc. | Brier |
|---|---|---|---|---|---|
| Always positive | – | 0.7208 | 0.5000 | 0.5000 | – |
| Logistic regression | 0.50 | 0.7490 | **0.7869** | **0.7173** | **0.1876** |
| KNN | 0.39 | 0.7436 | 0.7631 | 0.6369 | 0.1993 |
| Bagging | 0.43 | 0.7443 | 0.7821 | 0.6677 | 0.1918 |
| Boosting (HistGB) | 0.39 | 0.7421 | 0.7794 | 0.6180 | 0.1917 |
| MLP | 0.44 | **0.7507** | 0.7831 | 0.6706 | 0.1898 |

- Every model beats the baseline mainly in **ranking** (ROC-AUC 0.76–0.79 against 0.5); the F1 gains are small (+0.017 to +0.030).
- The **MLP** has the highest F1 and the **logistic regression** the best score in every other column; the two are level. Against the logistic regression the MLP gains +0.0017 F1 (SEM 0.0084, better in 5 of the 8 folds) and loses 0.0038 ROC-AUC (SEM 0.0045, better in 4). The bagging on all the columns is below it: −0.0111 F1 (SEM 0.0081) and −0.0078 ROC-AUC (SEM 0.0038, 2 SEM) (04 - 2.5.5).
- The tuned thresholds (0.39–0.44) trade balanced accuracy for F1: 0.62–0.67 against 0.72 for the logistic regression at 0.5. F1 never rewards a correct "no", and 56% of the purchases are followed by another.
- All four searches end at nested F1 0.74–0.75 and ROC-AUC 0.76–0.79. The limit is the signal in the 38 columns, which the linear model already captures.
- The scores of the four tuned models include every choice of their search (settings, calibration, threshold). The logistic regression's score involves no choice made on the validation blocks. The two are therefore comparable.

**On Kaggle we therefore selected the MLP (`mlp_log.json`) and the logistic regression (`logreg_log.json`).** On the public leaderboard they keep the same order: F1 0.78787 for the MLP and 0.78590 for the logistic regression. The MLP is our final solution: it is the model section 1 deploys, and its predictions are the CSV saved in 1.4 (in the submissions folder these final models correspond respectively to ``submissions\ML_Group_12_Version35.csv`` and ``submissions\ML_Group_12_Version32.csv``.)

---

## IV. Open-Ended Section (notebook 05)
 
Notebook 05 asks three questions about the logged models, on the same 8 blocks and thresholds as notebook 04 (its scores are a little optimistic, since the settings were chosen on these folds; they are only used to compare options with each other):
1. **What information predicts a repeat purchase?** (05 - 1) The models are retrained on feature groups. The customer's history carries most of the signal: three RFM columns (days since the last purchase, number and value of past purchases) reach F1 0.733–0.741, while the current purchase alone puts four of the five models below always-positive. Removing any one group rarely costs 2 SEM, because the groups overlap.
2. **What do the models use, and where do they fail?** (05 - 2) Permutation importance ranks recent spending and frequency as the top group for every model. The models only help customers with 3 or more past purchases (83% of the purchases: 27–30% errors against 39% for always-positive). On first purchases, of which only 28% return, every model errs more than "always negative". 16% of the purchases are wrong for all five models, mostly regular customers who stop buying.
3. **How can the model be used on a new purchase?** (05 - 3) A small `ipywidgets` interface: pick a `test.csv` purchase and the logistic regression (refitted on all labelled rows) shows its probability, its decision at 0.5, the three features that moved it most, and a warning when the customer has fewer than 3 past purchases.
