from __future__ import annotations

import inspect
import json
import re
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

RANDOM_STATE = 2026
TOL = 0.001 # tolerance for amounts stored in cents
PLACEHOLDER = 1e9 # placeholder found in 01 (prior_mean_purchase_value, spend_365d)
N_SPLITS = 8 # time-ordered folds used for every benchmark
PURGE_DAYS = 90 # the label looks 90 days ahead
LOGREG_MAX_ITER = 20_000 # cap of the logistic-regression; every fit must converge below it
# (fold 1 under robust scaling needs ~3,800 iterations, ~6,400 in the slowest outlier alternative, and unscaled
# data ~9,100; the former cap of 2,000 stopped fits early, and a fit stopped at a cap depends on where the
# optimiser happens to be)

# --------------------------------------------------------------------------
# Column roles (from the data description, section 1 of notebook 01)
# --------------------------------------------------------------------------
ID_COL, CUSTOMER, TARGET = "ID", "customer_id", "repeat_purchase_90d"
DATE, NOISE = "purchase_date", "random_noise"
NOT_FEATURES = [TARGET, ID_COL, CUSTOMER, DATE, NOISE]

CURRENT_MONETARY = ["Total a Pagar", "Total Bruto", "Total Liquido", "Total Imp_",
                    "Total Portes", "Total Desc_ Global", "Total Desc_ Linha", "Custo"]
HISTORICAL_TIMING = ["days_since_previous_purchase", "customer_tenure_days",
                     "prior_purchase_count", "prior_mean_gap_days", "prior_std_gap_days"]
HISTORICAL_VALUE = ["prior_total_spend", "prior_mean_purchase_value", "prior_std_purchase_value",
                    "prior_min_purchase_value", "prior_max_purchase_value"]
ROLLING_SPEND = ["spend_30d", "spend_90d", "spend_180d", "spend_365d"]
ROLLING_FREQUENCY = ["purchase_count_30d", "purchase_count_90d", "purchase_count_180d", "purchase_count_365d"]
PURCHASE_DETAIL = ["N_ Detalhes", "invoice_count_current_purchase"]
NON_NEGATIVE = (CURRENT_MONETARY + PURCHASE_DETAIL + HISTORICAL_TIMING + HISTORICAL_VALUE
                + ROLLING_FREQUENCY + ROLLING_SPEND) # amounts and counts that cannot be negative
CATEGORICAL = ["payment_type", "salesperson", "commercial_zone", "transport_method",
               "warehouse", "document_series"]

ZERO_HEAVY = ["Total Portes", "Total Desc_ Global"] # kept apart from outlier rules
MONETARY_CONTINUOUS = [c for c in CURRENT_MONETARY + HISTORICAL_VALUE + ROLLING_SPEND
                       if c not in ZERO_HEAVY] # 15 columns
TIME_CONTINUOUS = ["days_since_previous_purchase", "customer_tenure_days",
                   "prior_mean_gap_days", "prior_std_gap_days"] # 4 columns

# --------------------------------------------------------------------------
# Loading and folds
# --------------------------------------------------------------------------

def load_data(data_dir):
    """Read train.csv and clientes.csv. test.csv is loaded seperatly when we need it"""
    data_dir = Path(data_dir)
    return pd.read_csv(data_dir / "train.csv"), pd.read_csv(data_dir / "clientes.csv")


def split_empty_rows(train_raw):
    """Separate the rows that carry no feature at all (01, section 1.4).

    Returns the informative rows, indexed by `ID` and sorted by purchase date
    (ties keep ID order), and the IDs of the empty rows.
    """
    feature_cols = [c for c in train_raw.columns if c not in (ID_COL, CUSTOMER, TARGET)]
    empty = train_raw[feature_cols].isna().all(axis=1)
    informative = train_raw.loc[~empty].copy()
    informative[DATE] = pd.to_datetime(informative[DATE])
    informative = (informative.set_index(ID_COL).sort_index()
                   .sort_values(DATE, kind="stable"))
    assert informative.index.is_unique
    return informative, train_raw.loc[empty, ID_COL]


def make_time_folds(df, n_splits=N_SPLITS, purge_days=PURGE_DAYS):
    """Expanding-window folds from `TimeSeriesSplit` on a date-sorted frame.

    Each fold is a dict:
      train   - rows before the validation block whose 90-day label window ends
                before the block starts (the purge);
      val     - the validation block;
      history - every row before the validation block (features only: used by
                `clean` to look up a customer's earlier purchases).
    """
    folds = []
    for tr_i, va_i in TimeSeriesSplit(n_splits=n_splits).split(df):
        history, val = df.iloc[tr_i], df.iloc[va_i]
        val_start = val[DATE].min()
        train = history[history[DATE] < val_start - pd.Timedelta(days=purge_days)]
        folds.append({"id": len(folds), "train": train, "val": val, "history": history})
    return folds


class PurgedTimeSeriesSplit:
    """The same purged folds, usable as the `cv` argument of scikit-learn selectors."""

    def __init__(self, dates, n_splits=N_SPLITS, purge_days=PURGE_DAYS):
        self.dates = pd.to_datetime(pd.Series(np.asarray(dates))).to_numpy()
        self.n_splits, self.purge = n_splits, np.timedelta64(purge_days, "D")

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        for tr_i, va_i in TimeSeriesSplit(n_splits=self.n_splits).split(X):
            cutoff = self.dates[va_i].min() - self.purge
            yield tr_i[self.dates[tr_i] < cutoff], va_i


# --------------------------------------------------------------------------
# Cleaning (the fix table of notebook 01, section 1.11)
# --------------------------------------------------------------------------
STRUCTURAL_MIN_HISTORY = {   # prior purchases a statistic needs in order to exist
    "days_since_previous_purchase": 1, "prior_mean_purchase_value": 1,
    "prior_min_purchase_value": 1, "prior_max_purchase_value": 1,
    "prior_std_purchase_value": 2, "prior_mean_gap_days": 2, "prior_std_gap_days": 3,
}
FILL_FROM_CUSTOMER = ["payment_type", "salesperson", "transport_method"]
FILL_FROM_MODE = ["warehouse"]
# a level the training rows never had is replaced by the customer's last known level: commercial_zone is a
# customer attribute (0.7% of customers ever change it)
UNSEEN_FROM_CUSTOMER = ["commercial_zone"]
MIN_CUSTOMERS_PER_REGION = 10


def has_extra_decimals(s):
    """True where an amount has more than 2 decimals (amounts are recorded in cents)."""
    return s.notna() & ~np.isclose(s * 100, np.round(s * 100), rtol=0, atol=TOL)


def fit_cleaner(train_df, clients_df):
    """Learn everything `clean` has to estimate, from the training rows only."""
    positive_cost = (train_df["Custo"] > 0) & (train_df["Total Liquido"] > 0)
    train_customers = clients_df[clients_df[CUSTOMER].isin(train_df[CUSTOMER])]
    region_counts = train_customers["commercial_region"].value_counts()
    return {
        "custo_ratio": (train_df.loc[positive_cost, "Custo"]
                        / train_df.loc[positive_cost, "Total Liquido"]).median(),
        "custo_median": train_df.loc[positive_cost, "Custo"].median(),
        "modes": {c: train_df[c].mode()[0] for c in FILL_FROM_CUSTOMER + FILL_FROM_MODE},
        "levels": {c: train_df[c].dropna().unique().tolist() for c in UNSEEN_FROM_CUSTOMER},
        "regions_kept": region_counts[region_counts >= MIN_CUSTOMERS_PER_REGION].index.tolist(),
    }


def clean(df, params, clients_df, history=None, *, custo="ratio", cat_fill="customer"):
    """Apply every decision of the fix table to `df` (informative rows, indexed by ID).

    `custo`     what to do with `Custo == 0` (a cost that was not recorded):
                "ratio" -> ratio x Total Liquido, "median" -> training median
                cost, "keep_zero" -> leave the zero.
    `cat_fill`  how to fill blank payment_type / salesperson / transport_method:
                "customer" -> the customer's last known value (then the mode),
                "mode" -> the training mode, "own_level" -> a level "Missing".

    When `history` is given, the rows of `df` are QUERY rows: they receive values
    but are never a source for any lookup, so a validation or test row is only
    ever filled from earlier training/history rows. The one exception is the
    purchase DATE: the gap to the previous purchase is measured to the customer's
    previous purchase wherever it is, including an earlier row of the same
    validation/test block (a date is known once the purchase has happened; it
    carries no target). When `history` is None (the training part itself) rows
    are sources for the LATER rows of the same customer, never for themselves.
    Every lookup is backward in time (shift(1) / closed="left") and no target
    value is used.
    """
    if history is None:
        ctx, query = df, pd.Series(False, index=df.index)
    else:
        assert not df.index.isin(history.index).any(), "history and df must not share IDs"
        ctx = pd.concat([history, df])
        query = pd.Series(ctx.index.isin(df.index), index=ctx.index)

    c = ctx.assign(**{DATE: pd.to_datetime(ctx[DATE]), "_query": query})
    c = c.sort_index(kind="stable").sort_values([CUSTOMER, DATE], kind="stable")
    is_source = ~c["_query"]
    cust = c[CUSTOMER]
    k = c["prior_purchase_count"]

    def earlier(s, how="last"):
        """Value of `s` at the most recent EARLIER source row of the same customer."""
        s = s.where(is_source)
        if how == "max":
            return s.groupby(cust).transform(lambda x: x.cummax().ffill().shift(1))
        return s.groupby(cust).transform(lambda x: x.ffill().shift(1))

    # placeholders and impossible values -> NaN (absolute value when only the sign was wrong)
    c["days_since_previous_purchase"] = c["days_since_previous_purchase"].where(lambda s: s >= 0)
    c["prior_mean_gap_days"] = c["prior_mean_gap_days"].where(lambda s: s >= 0)
    spend_365 = c["spend_365d"].abs()
    c["spend_365d"] = spend_365.mask(spend_365.eq(PLACEHOLDER) | has_extra_decimals(spend_365))
    c["prior_max_purchase_value"] = c["prior_max_purchase_value"].mask(
        has_extra_decimals(c["prior_max_purchase_value"]))
    c["prior_mean_purchase_value"] = (c["prior_total_spend"] / k).where(k > 0)

    # blanks that must exist are rebuilt with the exact relations found in 01
    tenure, ds, mg = c["customer_tenure_days"], c["days_since_previous_purchase"], c["prior_mean_gap_days"]
    # every earlier purchase date counts, query rows included: skipping a previous purchase in the same
    # validation/test block left the gap blank or measured it to an older purchase (preprocessing log)
    gap_to_previous = (c[DATE] - c[DATE].groupby(cust).shift(1)).dt.days
    ds_fill = np.select([k.eq(1), k.ge(2) & mg.notna()],
                        [tenure, tenure - mg * (k - 1)], default=gap_to_previous)
    c["days_since_previous_purchase"] = ds.where(ds.notna() | k.eq(0),
                                                 pd.Series(ds_fill, c.index).round())
    ds = c["days_since_previous_purchase"]
    c["prior_mean_gap_days"] = mg.where(mg.notna() | k.le(1), (tenure - ds) / (k - 1))

    paid_source = c["Total a Pagar"].where(is_source, 0)
    rolling_365 = (paid_source.set_axis(pd.DatetimeIndex(c[DATE])).groupby(cust.to_numpy())
                   .rolling("365D", closed="left", min_periods=1).sum().fillna(0).to_numpy())
    rolling_365 = pd.Series(rolling_365, c.index).clip(c["spend_180d"], c["prior_total_spend"])
    spend_fill = np.select([k.eq(0) | c["purchase_count_365d"].eq(0),
                            c["purchase_count_365d"].eq(c["purchase_count_180d"])],
                           [0, c["spend_180d"]], default=rolling_365)
    c["spend_365d"] = c["spend_365d"].fillna(pd.Series(spend_fill, c.index))

    max_fill = pd.concat([earlier(c["Total a Pagar"], "max"),
                          earlier(c["prior_max_purchase_value"], "max"),
                          c["prior_mean_purchase_value"]], axis=1).max(axis=1)
    c["prior_max_purchase_value"] = c["prior_max_purchase_value"].fillna(
        max_fill.clip(upper=c["prior_total_spend"]).where(k > 0))

    # structural blanks (history too short): the statistic cannot exist yet -> 0.
    # The "history too short" flags are created in add_engineered_features.
    for col, needed in STRUCTURAL_MIN_HISTORY.items():
        c[col] = c[col].where(k >= needed, 0)

    # Custo == 0 means "cost not recorded"
    zero_cost = c["Custo"].eq(0)
    c["custo_unknown"] = zero_cost.astype("int8")
    if custo == "ratio":
        c["Custo"] = c["Custo"].mask(zero_cost, params["custo_ratio"] * c["Total Liquido"])
    elif custo == "median":
        c["Custo"] = c["Custo"].mask(zero_cost, params["custo_median"])
    elif custo != "keep_zero":
        raise ValueError(f"unknown custo option: {custo!r}")

    # categorical blanks
    for col in FILL_FROM_CUSTOMER:
        if cat_fill == "customer":
            c[col] = c[col].fillna(earlier(c[col])).fillna(params["modes"][col])
        elif cat_fill == "mode":
            c[col] = c[col].fillna(params["modes"][col])
        elif cat_fill == "own_level":
            c[col] = c[col].fillna("Missing")
        else:
            raise ValueError(f"unknown cat_fill option: {cat_fill!r}")
    for col in FILL_FROM_MODE:
        c[col] = c[col].fillna(params["modes"][col])

    # levels never seen in the training rows (query rows only): the customer's last known level, when there is one;
    # a customer with no earlier purchase keeps the new level, which the encoder treats as unseen
    for col in UNSEEN_FROM_CUSTOMER:
        unseen = c["_query"] & c[col].notna() & ~c[col].isin(params["levels"][col])
        c[col] = c[col].mask(unseen, earlier(c[col]).where(lambda s: s.isin(params["levels"][col]))).fillna(c[col])

    # customer fields from clientes.csv: region grouped (blank / rare -> "Other")
    customer_fields = clients_df.set_index(CUSTOMER)[["customer_since_year", "commercial_region"]].copy()
    in_kept = customer_fields["commercial_region"].isin(params["regions_kept"])
    customer_fields["commercial_region"] = customer_fields["commercial_region"].where(in_kept, "Other")
    c = c.join(customer_fields, on=CUSTOMER)
    c["commercial_region"] = c["commercial_region"].fillna("Other")   # customer absent from clientes.csv

    return c.loc[df.index].drop(columns="_query")


# --------------------------------------------------------------------------
# Feature engineering (stateless: nothing here is fitted)
# --------------------------------------------------------------------------
RATIO_GROUPS = {
    "rhythm": ["overdue_ratio"],
    "activity_shares": ["share_30_of_90", "share_90_of_365"],
    "price_margin": ["discount_rate", "margin_rate"],
}


def _safe_ratio(num, den, upper=None, lower=0.0):
    out = (num / den.where(den > 0)).fillna(0.0)
    return out.clip(lower=lower, upper=upper)


def add_engineered_features(df, *, short_history=True, years_as_customer=True,
                            has_desc_global=True, ratio_groups=()):
    """Create derived features without modifying the input frame.

    Run this BEFORE any outlier treatment: the ratios must be built from the
    cleaned amounts, not from log-transformed ones.
    """
    out = df.copy()
    if short_history:
        out["is_first_purchase"] = out["prior_purchase_count"].eq(0).astype("int8")
        out["history_lt_2"] = out["prior_purchase_count"].lt(2).astype("int8")
        out["history_lt_3"] = out["prior_purchase_count"].lt(3).astype("int8")
    if years_as_customer:
        year = pd.to_datetime(out[DATE], errors="coerce").dt.year
        out["years_as_customer"] = (year - out["customer_since_year"]).clip(lower=0)
    if has_desc_global:
        out["has_desc_global"] = out["Total Desc_ Global"].fillna(0).gt(0).astype("int8")

    if "rhythm" in ratio_groups:      # how overdue is the customer, given their own rhythm?
        out["overdue_ratio"] = _safe_ratio(out["days_since_previous_purchase"],
                                           out["prior_mean_gap_days"], upper=10.0)
    if "activity_shares" in ratio_groups:   # is the activity recent or old?
        out["share_30_of_90"] = _safe_ratio(out["purchase_count_30d"], out["purchase_count_90d"], upper=1.0)
        out["share_90_of_365"] = _safe_ratio(out["purchase_count_90d"], out["purchase_count_365d"], upper=1.0)
    if "price_margin" in ratio_groups:      # discount depth and margin of the current purchase
        out["discount_rate"] = _safe_ratio(out["Total Desc_ Linha"], out["Total Bruto"], upper=1.0)
        out["margin_rate"] = 1.0 - _safe_ratio(out["Custo"], out["Total Liquido"], upper=2.0)
    return out


# --------------------------------------------------------------------------
# Outlier treatments: each is (train, test) -> (train, test), fitted on train only
# --------------------------------------------------------------------------

def outside_fences(frame, columns, rule="iqr", k=1.5):
    """True for rows with at least one named column beyond its fences (a missing value is inside)."""
    v = frame[columns]
    if rule == "iqr":
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    else:                                   # z-score, population std (ddof=0)
        mean, sd = v.mean(), v.std(ddof=0)
        low, high = mean - k * sd, mean + k * sd
    within = v.ge(low) & v.le(high)
    return ~(within | v.isna()).all(axis=1)


def keep_everything(train, test):
    return train, test


def drop_outside(train, test, columns, rule, k):
    """Drop the TRAINING rows flagged as outliers; the validation/test rows stay."""
    return train[~outside_fences(train, columns, rule, k)], test


def winsorize(train, test, columns, lower=0.00, upper=0.99):
    """Clip to the TRAINING quantiles."""
    low, high = train[columns].quantile(lower), train[columns].quantile(upper)
    train, test = train.copy(), test.copy()
    train[columns] = train[columns].clip(low, high, axis=1)
    test[columns] = test[columns].clip(low, high, axis=1)
    return train, test


def log1p_of(train, test, columns):
    """log1p with negatives clipped to zero first. It fits nothing, so it cannot leak."""
    train, test = train.copy(), test.copy()
    train[columns] = np.log1p(train[columns].clip(lower=0))
    test[columns] = np.log1p(test[columns].clip(lower=0))
    return train, test


TREATED = MONETARY_CONTINUOUS + TIME_CONTINUOUS
TREATMENTS = {
    "keep everything": keep_everything,
    "drop IQR 1.5x": partial(drop_outside, columns=TREATED, rule="iqr", k=1.5),
    "drop |z| > 3": partial(drop_outside, columns=TREATED, rule="zscore", k=3),
    "winsorize 0/99": partial(winsorize, columns=TREATED),
    "log1p (monetary)": partial(log1p_of, columns=MONETARY_CONTINUOUS),
    "log1p (monetary + time)": partial(log1p_of, columns=TREATED),
    "log1p (monetary + time + zero-heavy)": partial(log1p_of, columns=TREATED + ZERO_HEAVY),
}


# --------------------------------------------------------------------------
# Categorical encoders: fit(train) -> transform(any frame) -> numeric frame
# --------------------------------------------------------------------------
ENCODED_COLUMNS = ["payment_type", "salesperson", "transport_method",
                   "commercial_zone", "commercial_region"]
ALL_CATEGORICAL = ENCODED_COLUMNS + ["warehouse", "document_series"]   # all are removed after encoding
MIN_CUSTOMERS_PER_LEVEL = 10
RECENT_YEARS = 2
ONE_HOT_RECENT = ["salesperson", "payment_type", "transport_method"]
ONE_HOT_CUSTOMER = ["commercial_region"]


def level_suffix(level):
    """Short column suffix: 'VLOOKUP Master 4' -> '4', 'Region RG17: ...' -> 'RG17'."""
    found = re.search(r"RG\d+|\d+", level)
    return found.group() if found else re.sub(r"\W+", "_", level)


class Encoder:
    """Protocol: fit on training rows, transform any rows; targets only through fit_transform_train."""
    name = "encoder"

    def fit(self, df):
        return self

    def transform(self, df):
        raise NotImplementedError

    def fit_transform_train(self, df):
        return self.fit(df).transform(df)


class RuleBasedOneHot(Encoder):
    """The homework encoding (2.5.2): the BASELINE every alternative is compared with.

    * salesperson / payment_type / transport_method: a dummy only for levels with
      >= 10 training customers that were still used in the last 2 training years;
    * commercial_region: a dummy for levels with >= 10 training customers
      ("Other" is the reference);
    * commercial_zone: one flag "not the main zone";
    * warehouse and document_series are dropped (2.5.1).
    Levels that were not kept, or never seen, fall in the reference group (all zeros).
    `extra` optionally adds the two dropped columns back (to test that decision).
    """
    name = "baseline (rule-based one-hot)"

    def __init__(self, extra=()):
        self.extra = tuple(extra)

    def fit(self, df):
        last_year = df[DATE].dt.year.max()
        levels = {}
        for col in ONE_HOT_RECENT:
            g = df.groupby(col).agg(customers=(CUSTOMER, "nunique"),
                                    last_year=(DATE, lambda s: s.dt.year.max()))
            keep = (g["customers"] >= MIN_CUSTOMERS_PER_LEVEL) & (g["last_year"] > last_year - RECENT_YEARS)
            levels[col] = g.index[keep].tolist()
        for col in ONE_HOT_CUSTOMER:
            customers = df.groupby(col)[CUSTOMER].nunique()
            levels[col] = [lvl for lvl in customers.index[customers >= MIN_CUSTOMERS_PER_LEVEL]
                           if lvl != "Other"]
        for col in self.extra:           # simple frequency rule for the two columns normally dropped
            counts = df[col].value_counts()
            levels[col] = counts.index[counts >= 50].tolist()
        self.levels_, self.main_zone_ = levels, df["commercial_zone"].mode()[0]
        return self

    def transform(self, df):
        out = df.copy()
        out["commercial_zone_not_main"] = out["commercial_zone"].ne(self.main_zone_).astype("int8")
        for col, kept in self.levels_.items():
            for level in kept:
                out[f"{col}_{level_suffix(level)}"] = out[col].eq(level).astype("int8")
        return out.drop(columns=ALL_CATEGORICAL)


class OneHotFrequent(Encoder):
    """One dummy per level with >= `min_rows` training rows; the rest share one 'infrequent' dummy."""
    name = "one-hot (levels with >= 50 rows)"

    def __init__(self, min_rows=50):
        self.min_rows = min_rows

    def fit(self, df):
        self.enc_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=self.min_rows,
                                  sparse_output=False, dtype=np.int8).fit(df[ENCODED_COLUMNS].astype(str))
        return self

    def transform(self, df):
        dummies = pd.DataFrame(self.enc_.transform(df[ENCODED_COLUMNS].astype(str)),
                               columns=self.enc_.get_feature_names_out(ENCODED_COLUMNS), index=df.index)
        return pd.concat([df.drop(columns=ALL_CATEGORICAL), dummies], axis=1)


class FrequencyEncoder(Encoder):
    """Each level becomes its share of the training rows (unseen level -> 0)."""
    name = "count / frequency"

    def fit(self, df):
        self.maps_ = {c: df[c].value_counts(normalize=True) for c in ENCODED_COLUMNS}
        return self

    def transform(self, df):
        out = df.drop(columns=ALL_CATEGORICAL)
        for c in ENCODED_COLUMNS:
            out[f"{c}_freq"] = df[c].map(self.maps_[c]).fillna(0.0).astype(float)
        return out


class OrdinalCodes(Encoder):
    """Each level becomes an integer code (unseen level -> -1). Meaningless for a linear model, free for trees."""
    name = "ordinal codes"

    def fit(self, df):
        self.enc_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
            df[ENCODED_COLUMNS].astype(str))
        return self

    def transform(self, df):
        codes = pd.DataFrame(self.enc_.transform(df[ENCODED_COLUMNS].astype(str)),
                             columns=[f"{c}_code" for c in ENCODED_COLUMNS], index=df.index)
        return pd.concat([df.drop(columns=ALL_CATEGORICAL), codes], axis=1)


class GroupedTargetEncoder(Encoder):
    """Smoothed target mean per level, with out-of-fold encodings for the training rows.

    The out-of-fold folds are grouped BY CUSTOMER, so a training row is never
    encoded with the targets of its own customer: this is the leak the homework
    ruled out by hand, and the reason a naive target encoder would flatter itself.
    Validation/test rows use the maps fitted on all the training rows; an unseen
    level gets the training prior. Only `fit_transform_train` ever reads the target.
    """
    name = "target (customer-grouped out-of-fold)"

    def __init__(self, smoothing=20.0, n_splits=5):
        self.smoothing, self.n_splits = smoothing, n_splits

    def _maps(self, df):
        prior = df[TARGET].mean()
        maps = {}
        for c in ENCODED_COLUMNS:
            g = df.groupby(c)[TARGET].agg(["sum", "count"])
            maps[c] = (g["sum"] + self.smoothing * prior) / (g["count"] + self.smoothing)
        return maps, prior

    def _apply(self, df, maps, prior):
        out = pd.DataFrame(index=df.index)
        for c in ENCODED_COLUMNS:
            out[f"{c}_te"] = df[c].map(maps[c]).fillna(prior).astype(float)
        return out

    def fit(self, df):
        self.maps_, self.prior_ = self._maps(df)
        return self

    def transform(self, df):
        return pd.concat([df.drop(columns=ALL_CATEGORICAL), self._apply(df, self.maps_, self.prior_)], axis=1)

    def fit_transform_train(self, df):
        self.fit(df)
        oof = pd.DataFrame(index=df.index, columns=[f"{c}_te" for c in ENCODED_COLUMNS], dtype=float)
        n_groups = min(self.n_splits, df[CUSTOMER].nunique())
        for fit_i, apply_i in GroupKFold(n_splits=n_groups).split(df, groups=df[CUSTOMER]):
            maps, prior = self._maps(df.iloc[fit_i])
            oof.iloc[apply_i] = self._apply(df.iloc[apply_i], maps, prior).to_numpy()
        return pd.concat([df.drop(columns=ALL_CATEGORICAL), oof], axis=1)


ENCODERS = {
    "baseline": RuleBasedOneHot,
    "baseline + warehouse + document_series": partial(RuleBasedOneHot, extra=("warehouse", "document_series")),
    "one-hot (frequent levels)": OneHotFrequent,
    "count / frequency": FrequencyEncoder,
    "ordinal codes": OrdinalCodes,
    "target (customer-grouped)": GroupedTargetEncoder,
}


# --------------------------------------------------------------------------
# The whole chain, as one configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PrepConfig:
    """Every preprocessing decision of notebook 02 as a value.

    The defaults are the homework's choices, so `PrepConfig()` is the pipeline
    that was submitted; each benchmark changes ONE field of it.
    """
    custo: str = "ratio" # ratio | median | keep_zero
    custo_flag: bool = True # keep the custo_unknown indicator
    cat_fill: str = "customer" # customer | mode | own_level
    short_history: bool = True # is_first_purchase, history_lt_2, history_lt_3
    years_as_customer: bool = True
    has_desc_global: bool = True
    customer_since_year: bool = True # the joining year from clientes.csv (a calendar value)
    ratio_groups: tuple = () # new candidates: rhythm / activity_shares / price_margin
    outliers: str = "log1p (monetary + time)"
    encoding: str = "baseline"
    scaler: str = "minmax" # applied inside the model pipeline (scale-sensitive models)

    def to_dict(self):
        d = asdict(self)
        d["ratio_groups"] = list(self.ratio_groups)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["ratio_groups"] = tuple(d.get("ratio_groups", ()))
        return cls(**d)

    def with_(self, **changes):
        return replace(self, **changes)


def preprocess(train_df, apply_df, history_df, clients_df, config=PrepConfig(),
               _clean_cache=None, _fold_id=None):
    """The full chain, fitted on `train_df` ONLY and applied to `apply_df`.

    Order: clean -> engineer -> outlier treatment -> encode. Scaling is left to
    the model pipeline. `apply_df` rows are cleaned using only the earlier
    purchases in `history_df`. Returns the two encoded frames (identifiers, date
    and target are kept in them; use `to_matrix` to get the predictors).
    `_clean_cache` (with `_fold_id`) is an optional dict used by the benchmarks to
    avoid cleaning the same fold twice with the same cleaning options.
    """
    key = (_fold_id, config.custo, config.cat_fill)
    use_cache = _clean_cache is not None and _fold_id is not None
    if use_cache and key in _clean_cache:
        tr, ap = _clean_cache[key]
    else:
        params = fit_cleaner(train_df, clients_df)
        tr = clean(train_df, params, clients_df, custo=config.custo, cat_fill=config.cat_fill)
        ap = clean(apply_df, params, clients_df, history=history_df,
                   custo=config.custo, cat_fill=config.cat_fill)
        if use_cache:
            _clean_cache[key] = (tr, ap)
    fe = dict(short_history=config.short_history, years_as_customer=config.years_as_customer,
              has_desc_global=config.has_desc_global, ratio_groups=config.ratio_groups)
    tr, ap = add_engineered_features(tr, **fe), add_engineered_features(ap, **fe)
    tr, ap = TREATMENTS[config.outliers](tr, ap)
    enc = ENCODERS[config.encoding]()
    tr_enc = enc.fit_transform_train(tr)
    ap_enc = enc.transform(ap)
    if not config.custo_flag:
        tr_enc, ap_enc = tr_enc.drop(columns="custo_unknown"), ap_enc.drop(columns="custo_unknown")
    if not config.customer_since_year: # dropped last: years_as_customer is built from it
        tr_enc, ap_enc = tr_enc.drop(columns="customer_since_year"), ap_enc.drop(columns="customer_since_year")
    return tr_enc, ap_enc


def to_matrix(df):
    """The numeric predictor matrix: no identifier, date, target or noise column."""
    cols = [c for c in df.columns if c not in NOT_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    return df[cols].astype(float)


# --------------------------------------------------------------------------
# Models used as measuring instruments, and the paired benchmark
# --------------------------------------------------------------------------
SCALERS = {"none": None, "minmax": MinMaxScaler, "robust": RobustScaler, "standard": StandardScaler}


def _non_binary(frame):
    return [c for c in frame.columns if frame[c].nunique() > 2]


def make_logreg(scaler="robust"):
    """Scaler on the non-binary columns -> logistic regression.

    No imputer: `preprocess` leaves no missing value in the training, validation or test rows, and a
    model must not fill one silently. If one ever appears, the fit fails and the preprocessing is fixed.
    """
    steps = []
    if SCALERS[scaler] is not None:
        steps.append(("scale", ColumnTransformer([("s", SCALERS[scaler](), _non_binary)],
                                                 remainder="passthrough",
                                                 verbose_feature_names_out=False).set_output(transform="pandas")))
    steps.append(("lr", LogisticRegression(max_iter=LOGREG_MAX_ITER, random_state=RANDOM_STATE)))
    return Pipeline(steps)


def make_hgb():
    return HistGradientBoostingClassifier(random_state=RANDOM_STATE)


def sem(values):
    """Standard error of the mean: how far the mean would move on other folds."""
    # ddof=1 (sample std): the k fold scores are a sample, and we want the spread
    # of the population they come from. Their mean was estimated from the same k
    # values, which uses up one degree of freedom, so ddof=0 would underestimate
    # the spread. With few folds (k=5: variance 20% too small) that bias
    # would shrink the SEM and make differences look more significant than they are.
    values = np.asarray(values, dtype=float)
    return values.std(ddof=1) / np.sqrt(len(values))


def score_fit(model, X_tr, y_tr, X_va, y_va):
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_va)[:, 1]
    out = {"F1": f1_score(y_va, proba >= 0.5), "AUC": roc_auc_score(y_va, proba)}
    last = model[-1] if isinstance(model, Pipeline) else model
    out["iters"] = float(np.max(last.n_iter_)) if hasattr(last, "n_iter_") else np.nan
    return out


def run_alternative(folds, clients_df, alternative, instruments, cache=None):
    """Score every arm (a `PrepConfig`) on every time-ordered fold, with every instrument.

    `instruments` maps a name to a zero-argument factory returning a fresh model
    (a factory may also take the arm's config: pass a callable with one argument).
    Returns {arm: {"F1"/"AUC"/"iters": {instrument: array over folds},
                   "n_train": array, "train_rate": array, "n_features": int}}.
    """
    cache = {} if cache is None else cache
    results = {}
    for arm, config in alternative.items():
        per = {m: {name: [] for name in instruments} for m in ("F1", "AUC", "iters")}
        n_train, rate, width = [], [], []
        for fold in folds:
            tr, ap = preprocess(fold["train"], fold["val"], fold["history"], clients_df, config,
                                cache, fold["id"])
            X_tr, y_tr, X_va, y_va = to_matrix(tr), tr[TARGET], to_matrix(ap), ap[TARGET]
            assert list(X_tr.columns) == list(X_va.columns)
            n_train.append(len(tr)); rate.append(y_tr.mean()); width.append(X_tr.shape[1])
            for name, factory in instruments.items():
                model = factory(config) if inspect.signature(factory).parameters else factory()
                for m, v in score_fit(model, X_tr, y_tr, X_va, y_va).items():
                    per[m][name].append(v)
        results[arm] = {m: {n: np.array(v) for n, v in d.items()} for m, d in per.items()}
        results[arm]["n_train"], results[arm]["train_rate"] = np.array(n_train), np.array(rate)
        results[arm]["n_features"] = int(round(np.mean(width)))
    return results


def paired_board(results, instrument, reference, z=2.0):
    """Mean score and PAIRED difference to `reference`, with its standard error.

    The pairing is by fold: every arm is scored on the same validation block, so
    the difficulty of the block cancels in the subtraction. `read` says '+', '-'
    or '=' per metric: '=' whenever |difference| < z x SEM (no difference).
    """
    ref, rows = results[reference], {}
    for arm, res in results.items():
        row, read = {}, []
        for m in ("F1", "AUC"):
            d = res[m][instrument] - ref[m][instrument]
            s = sem(d) if arm != reference else 0.0
            row[m] = res[m][instrument].mean()
            row[f"d{m}"], row[f"SEM {m}"] = d.mean(), s
            row[f"wins {m}"] = f"{int((d > 0).sum())}/{len(d)}" if arm != reference else "-"
            read.append(f"{m} " + ("=" if arm == reference or s == 0 or abs(d.mean()) < z * s
                                   else ("+" if d.mean() > 0 else "-")))
        row["read"] = " | ".join(read)
        rows[arm] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def decide(results, reference, z=2.0):
    """The decision rule, fixed BEFORE looking at any board.

    An alternative replaces the reference only if
      (1) on at least one instrument it gains >= z paired SEM on F1 or on ROC-AUC, and
      (2) on no instrument and for neither metric does it lose >= z paired SEM.
    Ties therefore keep the reference: switching on noise only adds variance.
    If several alternatives pass, the notebook takes the simplest one unless
    another beats it by >= z paired SEM.
    """
    rows = {}
    for arm, res in results.items():
        if arm == reference:
            continue
        gains, losses = [], []
        for inst in res["F1"]:
            for m in ("F1", "AUC"):
                d = res[m][inst] - results[reference][m][inst]
                s = sem(d)
                zz = d.mean() / s if s > 0 else 0.0
                if zz >= z:
                    gains.append(f"{inst} {m} {zz:+.1f}")
                if zz <= -z:
                    losses.append(f"{inst} {m} {zz:+.1f}")
        rows[arm] = {"gains >= 2 SEM": "; ".join(gains) or "-",
                     "losses >= 2 SEM": "; ".join(losses) or "-",
                     "passes the rule": bool(gains) and not losses}
    return pd.DataFrame.from_dict(rows, orient="index")


def plot_paired(results, reference, instruments, colors=("#606C38", "#DDA15E"), z=2.0):
    """Paired difference to the reference per arm, with a +-z SEM bar: the picture of 'difference vs noise'."""
    import matplotlib.pyplot as plt
    alternative = [a for a in results if a != reference]
    row_h = max(2.2, 0.55 * len(alternative) + 1.2)
    fig, axes = plt.subplots(len(instruments), 2, figsize=(12, row_h * len(instruments) + 0.8),
                             squeeze=False, sharey=True, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.08, wspace=0.06)
    for i, inst in enumerate(instruments):
        for j, m in enumerate(("F1", "AUC")):
            ax = axes[i][j]
            d = [results[a][m][inst] - results[reference][m][inst] for a in alternative]
            mean = np.array([x.mean() for x in d]); err = z * np.array([sem(x) for x in d])
            outside = np.abs(mean) > err
            ax.errorbar(mean, np.arange(len(alternative)), xerr=err, fmt="none", ecolor="0.6", capsize=3, lw=1.2)
            ax.scatter(mean, np.arange(len(alternative)), c=np.where(outside, colors[0], colors[1]), zorder=3, s=36)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_yticks(np.arange(len(alternative)), alternative)
            ax.set_title(f"{inst}: change in {m} vs '{reference}'", fontsize=10)
    axes[0][0].invert_yaxis() # shared y axis: invert once, so the first arm is on top
    fig.suptitle(f"Change vs '{reference}'", fontsize=11)
    fig.supxlabel(f"paired difference over folds (bars: +-{z:g} paired SEM)", fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=colors[0], label="bar excludes 0"),
               Line2D([], [], marker="o", ls="", color=colors[1], label="within noise")]
    fig.legend(handles=handles, loc="outside upper right", fontsize=8, frameon=False, ncols=2)
    plt.show()


# --------------------------------------------------------------------------
# Decision log: how notebook 02 hands its result to notebooks 03 to 06
# --------------------------------------------------------------------------

def write_decision_log(path, decisions, config):
    """Save the decisions (each with a stated reason) and the final `PrepConfig` as JSON."""
    for d in decisions:
        if not str(d.get("reason", "")).strip():
            raise ValueError(f"decision {d.get('decision')!r} has no stated reason")
    payload = {"n_splits": N_SPLITS, "purge_days": PURGE_DAYS, "config": config.to_dict(),
               "decisions": [{**d, "rows_affected": int(d["rows_affected"])} for d in decisions]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_config(path):
    """The `PrepConfig` saved by `write_decision_log`."""
    return PrepConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8"))["config"])