import warnings
warnings.filterwarnings("ignore")

import os
import gc
import time
import numpy as np
import pandas as pd
from pathlib import Path

# ML Libraries
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

# Sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance

# Neural Net
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Optuna
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Encoders
from category_encoders import TargetEncoder, CatBoostEncoder, LeaveOneOutEncoder

# SHAP
import shap

# Calibration
from sklearn.calibration import calibration_curve
from scipy.special import expit

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_DIR = Path("./data")
OUTPUT_DIR = Path("./outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

N_FOLDS = 5
RANDOM_SEED = 42
N_SEEDS = 3          # seed averaging
OPTUNA_TRIALS = 100  # per model
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

np.random.seed(RANDOM_SEED)


# ═══════════════════════════════════════════════════════════════
# 1. MEMORY OPTIMIZATION
# ═══════════════════════════════════════════════════════════════

def reduce_memory(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Downcast numeric columns to reduce memory footprint."""
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type).startswith("int"):
                for dtype in [np.int8, np.int16, np.int32, np.int64]:
                    if np.iinfo(dtype).min <= c_min and c_max <= np.iinfo(dtype).max:
                        df[col] = df[col].astype(dtype)
                        break
            else:
                for dtype in [np.float16, np.float32, np.float64]:
                    if np.finfo(dtype).min <= c_min and c_max <= np.finfo(dtype).max:
                        df[col] = df[col].astype(dtype)
                        break
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    if verbose:
        print(f"Memory reduced: {start_mem:.1f}MB → {end_mem:.1f}MB ({100*(start_mem-end_mem)/start_mem:.1f}% reduction)")
    return df


# ═══════════════════════════════════════════════════════════════
# 2. SECONDARY TABLE AGGREGATIONS
# ═══════════════════════════════════════════════════════════════

def aggregate_bureau(data_dir: Path) -> pd.DataFrame:
    """Aggregate bureau and bureau_balance tables."""
    bureau = reduce_memory(pd.read_csv(data_dir / "bureau.csv"))
    bb = reduce_memory(pd.read_csv(data_dir / "bureau_balance.csv"))

    # Bureau balance aggregations
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS_BALANCE_MEAN=("MONTHS_BALANCE", "mean"),
        BB_MONTHS_BALANCE_MIN=("MONTHS_BALANCE", "min"),
        BB_STATUS_C_COUNT=("STATUS", lambda x: (x == "C").sum()),
        BB_STATUS_X_COUNT=("STATUS", lambda x: (x == "X").sum()),
    )
    bureau = bureau.join(bb_agg, on="SK_ID_BUREAU", how="left")
    del bb; gc.collect()

    # Bureau aggregations
    num_cols = bureau.select_dtypes(include=np.number).columns.tolist()
    num_cols = [c for c in num_cols if c not in ["SK_ID_CURR", "SK_ID_BUREAU"]]
    agg_dict = {col: ["mean", "max", "min", "sum"] for col in num_cols}
    bureau_agg = bureau.groupby("SK_ID_CURR").agg(agg_dict)
    bureau_agg.columns = ["BUREAU_" + "_".join(c).upper() for c in bureau_agg.columns]
    bureau_agg["BUREAU_COUNT"] = bureau.groupby("SK_ID_CURR").size()
    bureau_agg["BUREAU_ACTIVE_COUNT"] = bureau[bureau.CREDIT_ACTIVE == "Active"].groupby("SK_ID_CURR").size()
    bureau_agg.reset_index(inplace=True)
    del bureau; gc.collect()
    return bureau_agg


def aggregate_previous(data_dir: Path) -> pd.DataFrame:
    """Aggregate previous_application table."""
    prev = reduce_memory(pd.read_csv(data_dir / "previous_application.csv"))
    prev["APP_CREDIT_PERC"] = prev["AMT_APPLICATION"] / (prev["AMT_CREDIT"] + 1e-6)
    num_cols = prev.select_dtypes(include=np.number).columns.tolist()
    num_cols = [c for c in num_cols if c != "SK_ID_CURR"]
    agg_dict = {col: ["mean", "max", "min", "sum"] for col in num_cols}
    prev_agg = prev.groupby("SK_ID_CURR").agg(agg_dict)
    prev_agg.columns = ["PREV_" + "_".join(c).upper() for c in prev_agg.columns]
    prev_agg["PREV_COUNT"] = prev.groupby("SK_ID_CURR").size()
    prev_agg["PREV_REFUSED_RATIO"] = (
        prev[prev.NAME_CONTRACT_STATUS == "Refused"].groupby("SK_ID_CURR").size()
        / prev.groupby("SK_ID_CURR").size()
    ).fillna(0)
    prev_agg.reset_index(inplace=True)
    del prev; gc.collect()
    return prev_agg


def aggregate_pos_cash(data_dir: Path) -> pd.DataFrame:
    pos = reduce_memory(pd.read_csv(data_dir / "POS_CASH_balance.csv"))
    agg = pos.groupby("SK_ID_CURR").agg(
        POS_MONTHS_BALANCE_MEAN=("MONTHS_BALANCE", "mean"),
        POS_CNT_INSTALMENT_MEAN=("CNT_INSTALMENT", "mean"),
        POS_SK_DPD_MAX=("SK_DPD", "max"),
        POS_SK_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
        POS_COUNT=("SK_ID_PREV", "count"),
    ).reset_index()
    del pos; gc.collect()
    return agg


def aggregate_installments(data_dir: Path) -> pd.DataFrame:
    inst = reduce_memory(pd.read_csv(data_dir / "installments_payments.csv"))
    inst["PAYMENT_DIFF"] = inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]
    inst["DAYS_DIFF"] = inst["DAYS_INSTALMENT"] - inst["DAYS_ENTRY_PAYMENT"]
    inst["LATE_PAYMENT"] = (inst["DAYS_DIFF"] > 0).astype(int)
    agg = inst.groupby("SK_ID_CURR").agg(
        INST_PAYMENT_DIFF_MEAN=("PAYMENT_DIFF", "mean"),
        INST_PAYMENT_DIFF_SUM=("PAYMENT_DIFF", "sum"),
        INST_DAYS_DIFF_MEAN=("DAYS_DIFF", "mean"),
        INST_LATE_PAYMENT_MEAN=("LATE_PAYMENT", "mean"),
        INST_COUNT=("SK_ID_PREV", "count"),
    ).reset_index()
    del inst; gc.collect()
    return agg


def aggregate_credit_card(data_dir: Path) -> pd.DataFrame:
    cc = reduce_memory(pd.read_csv(data_dir / "credit_card_balance.csv"))
    cc["BALANCE_LIMIT_RATIO"] = cc["AMT_BALANCE"] / (cc["AMT_CREDIT_LIMIT_ACTUAL"] + 1e-6)
    agg = cc.groupby("SK_ID_CURR").agg(
        CC_BALANCE_MEAN=("AMT_BALANCE", "mean"),
        CC_BALANCE_MAX=("AMT_BALANCE", "max"),
        CC_SK_DPD_MAX=("SK_DPD", "max"),
        CC_BALANCE_LIMIT_RATIO_MEAN=("BALANCE_LIMIT_RATIO", "mean"),
        CC_COUNT=("SK_ID_PREV", "count"),
    ).reset_index()
    del cc; gc.collect()
    return agg


# ═══════════════════════════════════════════════════════════════
# 3. MAIN FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain feature engineering on application table."""

    # ── A. DAYS_EMPLOYED anomaly ──────────────────────────────
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    # ── B. Ratio features ────────────────────────────────────
    df["CREDIT_INCOME_RATIO"]  = df["AMT_CREDIT"]  / (df["AMT_INCOME_TOTAL"] + 1e-6)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1e-6)
    df["GOODS_CREDIT_RATIO"]   = df["AMT_GOODS_PRICE"] / (df["AMT_CREDIT"] + 1e-6)
    df["CREDIT_TERM"]          = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1e-6)
    df["PAYMENT_RATE"]         = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1e-6)
    df["INCOME_PER_CHILD"]     = df["AMT_INCOME_TOTAL"] / (df["CNT_CHILDREN"] + 1)
    df["INCOME_PER_PERSON"]    = df["AMT_INCOME_TOTAL"] / (df["CNT_FAM_MEMBERS"] + 1)
    df["EMPLOYED_BIRTH_RATIO"] = df["DAYS_EMPLOYED"] / (df["DAYS_BIRTH"] + 1e-6)

    # ── C. Age & employment buckets ──────────────────────────
    df["AGE_YEARS"]       = -df["DAYS_BIRTH"] / 365
    df["EMPLOYED_YEARS"]  = -df["DAYS_EMPLOYED"] / 365
    df["AGE_BIN"]         = pd.cut(df["AGE_YEARS"], bins=5, labels=False)

    # ── D. External source aggregations ─────────────────────
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    df["EXT_SOURCE_MEAN"]  = df[ext_cols].mean(axis=1)
    df["EXT_SOURCE_MIN"]   = df[ext_cols].min(axis=1)
    df["EXT_SOURCE_MAX"]   = df[ext_cols].max(axis=1)
    df["EXT_SOURCE_STD"]   = df[ext_cols].std(axis=1)
    df["EXT_SOURCE_PROD"]  = df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]

    # ── E. Document flags ────────────────────────────────────
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENT_COUNT"] = df[doc_cols].sum(axis=1)

    # ── F. Contact flags ─────────────────────────────────────
    contact_cols = ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]
    contact_cols = [c for c in contact_cols if c in df.columns]
    df["CONTACT_COUNT"] = df[contact_cols].sum(axis=1)

    # ── G. Missing value indicators ─────────────────────────
    important_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
                      "AMT_GOODS_PRICE", "OWN_CAR_AGE", "DAYS_EMPLOYED",
                      "AMT_ANNUITY", "CNT_FAM_MEMBERS"]
    for col in important_cols:
        if col in df.columns:
            df[f"{col}_MISSING"] = df[col].isna().astype(np.int8)

    return df


def group_median_impute(train: pd.DataFrame, test: pd.DataFrame, group_col: str, target_col: str) -> tuple:
    """Fill NaN in target_col using group median from train."""
    medians = train.groupby(group_col)[target_col].median()
    train[target_col] = train[target_col].fillna(train[group_col].map(medians))
    test[target_col]  = test[target_col].fillna(test[group_col].map(medians))
    global_median = train[target_col].median()
    train[target_col].fillna(global_median, inplace=True)
    test[target_col].fillna(global_median, inplace=True)
    return train, test


# ═══════════════════════════════════════════════════════════════
# 4. CATEGORICAL ENCODING (LEAKAGE-FREE)
# ═══════════════════════════════════════════════════════════════

def kfold_target_encode(train: pd.DataFrame, test: pd.DataFrame,
                        cat_cols: list, target: str, n_splits: int = 5) -> tuple:
    """
    K-Fold target encoding to prevent leakage.
    OOF encoding for train; full-train encoding for test.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    for col in cat_cols:
        new_col = f"{col}_TARGET_ENC"
        train[new_col] = np.nan
        global_mean = train[target].mean()

        # OOF encode train
        for fold_idx, (trn_idx, val_idx) in enumerate(skf.split(train, train[target])):
            enc = TargetEncoder(cols=[col], smoothing=10)
            enc.fit(train.iloc[trn_idx][[col]], train.iloc[trn_idx][target])
            train.loc[train.index[val_idx], new_col] = enc.transform(
                train.iloc[val_idx][[col]]
            )[col].values

        # Encode test using full training set
        enc = TargetEncoder(cols=[col], smoothing=10)
        enc.fit(train[[col]], train[target])
        test[new_col] = enc.transform(test[[col]])[col].values

        # Fill any remaining NaN
        train[new_col].fillna(global_mean, inplace=True)
        test[new_col].fillna(global_mean, inplace=True)

    return train, test


def frequency_encode(train: pd.DataFrame, test: pd.DataFrame, cat_cols: list) -> tuple:
    """Frequency encoding for high-cardinality categoricals."""
    for col in cat_cols:
        freq_map = train[col].value_counts(normalize=True)
        train[f"{col}_FREQ_ENC"] = train[col].map(freq_map).fillna(0)
        test[f"{col}_FREQ_ENC"]  = test[col].map(freq_map).fillna(0)
    return train, test


# ═══════════════════════════════════════════════════════════════
# 5. ADVERSARIAL VALIDATION
# ═══════════════════════════════════════════════════════════════

def adversarial_validation(train: pd.DataFrame, test: pd.DataFrame,
                            feature_cols: list) -> list:
    """
    Train a classifier to distinguish train vs test.
    Features with high importance → distribution shift → remove.
    Returns list of columns to drop.
    """
    print("\n--- Adversarial Validation ---")
    adv_df = pd.concat([
        train[feature_cols].assign(_IS_TEST=0),
        test[feature_cols].assign(_IS_TEST=1),
    ]).fillna(-999).reset_index(drop=True)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    auc_scores = []
    importances = np.zeros(len(feature_cols))

    for trn_idx, val_idx in skf.split(adv_df[feature_cols], adv_df["_IS_TEST"]):
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                  num_leaves=31, random_state=RANDOM_SEED, n_jobs=-1)
        clf.fit(adv_df.iloc[trn_idx][feature_cols], adv_df.iloc[trn_idx]["_IS_TEST"])
        preds = clf.predict_proba(adv_df.iloc[val_idx][feature_cols])[:, 1]
        auc = roc_auc_score(adv_df.iloc[val_idx]["_IS_TEST"], preds)
        auc_scores.append(auc)
        importances += clf.feature_importances_

    print(f"Adversarial AUC: {np.mean(auc_scores):.4f} (ideal ≈ 0.50)")

    # Flag top leaky features
    imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False)
    # Drop features where adversarial importance is very high (top 1% threshold)
    threshold = imp_df["importance"].quantile(0.99)
    leaky = imp_df[imp_df["importance"] > threshold]["feature"].tolist()
    print(f"Flagged {len(leaky)} potentially leaky features.")
    return leaky


# ═══════════════════════════════════════════════════════════════
# 6. FEATURE SELECTION
# ═══════════════════════════════════════════════════════════════

def remove_correlated_features(df: pd.DataFrame, threshold: float = 0.9) -> list:
    """Return list of columns to drop due to high correlation."""
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    print(f"Removing {len(to_drop)} highly correlated features (threshold={threshold})")
    return to_drop


def shap_feature_selection(model, X_val: pd.DataFrame, top_n: int = 150) -> list:
    """Return top_n features by mean |SHAP| value."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_shap = np.abs(shap_values).mean(axis=0)
    feat_imp = pd.Series(mean_shap, index=X_val.columns).sort_values(ascending=False)
    selected = feat_imp.head(top_n).index.tolist()
    print(f"SHAP selection: keeping top {len(selected)} features")
    return selected


# ═══════════════════════════════════════════════════════════════
# 7. PERFORMANCE BOOST ADD-ONS
# ═══════════════════════════════════════════════════════════════

def add_cluster_features(train: pd.DataFrame, test: pd.DataFrame,
                         feature_cols: list, n_clusters: int = 8) -> tuple:
    """KMeans cluster ID as a feature."""
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    X_train = imp.fit_transform(train[feature_cols])
    X_test  = imp.transform(test[feature_cols])
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    train["KMEANS_CLUSTER"] = km.fit_predict(X_train)
    test["KMEANS_CLUSTER"]  = km.predict(X_test)
    return train, test


def add_pca_features(train: pd.DataFrame, test: pd.DataFrame,
                     feature_cols: list, n_components: int = 10) -> tuple:
    """Top PCA components as features."""
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imp.fit_transform(train[feature_cols]))
    X_test  = scaler.transform(imp.transform(test[feature_cols]))
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    pca_train = pca.fit_transform(X_train)
    pca_test  = pca.transform(X_test)
    for i in range(n_components):
        train[f"PCA_{i}"] = pca_train[:, i]
        test[f"PCA_{i}"]  = pca_test[:, i]
    print(f"PCA {n_components} components explain {pca.explained_variance_ratio_.sum():.1%} variance")
    return train, test


# ═══════════════════════════════════════════════════════════════
# 8. MODELS
# ═══════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────
# 8A. LightGBM (with Optuna tuning)
# ──────────────────────────────────────────────

def tune_lightgbm(X: pd.DataFrame, y: pd.Series, n_trials: int = OPTUNA_TRIALS) -> dict:
    """Optuna Bayesian optimization for LightGBM."""
    def objective(trial):
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "n_estimators": 2000,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.4, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        }
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        scores = []
        for trn_idx, val_idx in skf.split(X, y):
            model = lgb.LGBMClassifier(**params, n_jobs=-1, random_state=RANDOM_SEED)
            model.fit(
                X.iloc[trn_idx], y.iloc[trn_idx],
                eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
            )
            preds = model.predict_proba(X.iloc[val_idx])[:, 1]
            scores.append(roc_auc_score(y.iloc[val_idx], preds))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
                                 pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"LightGBM best AUC: {study.best_value:.5f}")
    return study.best_params


def train_lightgbm_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame,
                       params: dict, n_folds: int = N_FOLDS, seed: int = RANDOM_SEED):
    """Train LightGBM with stratified K-fold, return OOF and test predictions."""
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"  Fold {fold+1}/{n_folds}", end="  ")
        model = lgb.LGBMClassifier(
            **params, n_estimators=5000, learning_rate=0.02,
            n_jobs=-1, random_state=seed
        )
        model.fit(
            X.iloc[trn_idx], y.iloc[trn_idx],
            eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)],
        )
        oof_preds[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / n_folds
        fold_auc = roc_auc_score(y.iloc[val_idx], oof_preds[val_idx])
        print(f"AUC: {fold_auc:.5f}")

    oof_auc = roc_auc_score(y, oof_preds)
    print(f"LightGBM OOF AUC: {oof_auc:.5f}\n")
    return oof_preds, test_preds, oof_auc


# ──────────────────────────────────────────────
# 8B. XGBoost
# ──────────────────────────────────────────────

def tune_xgboost(X: pd.DataFrame, y: pd.Series, n_trials: int = OPTUNA_TRIALS) -> dict:
    def objective(trial):
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "n_estimators": 1000,
            "use_label_encoder": False,
            "tree_method": "hist",
        }
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        scores = []
        for trn_idx, val_idx in skf.split(X, y):
            model = xgb.XGBClassifier(**params, n_jobs=-1, random_state=RANDOM_SEED)
            model.fit(
                X.iloc[trn_idx], y.iloc[trn_idx],
                eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
                early_stopping_rounds=50, verbose=False,
            )
            preds = model.predict_proba(X.iloc[val_idx])[:, 1]
            scores.append(roc_auc_score(y.iloc[val_idx], preds))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"XGBoost best AUC: {study.best_value:.5f}")
    return study.best_params


def train_xgboost_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame,
                      params: dict, n_folds: int = N_FOLDS, seed: int = RANDOM_SEED):
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"  Fold {fold+1}/{n_folds}", end="  ")
        model = xgb.XGBClassifier(
            **params, n_estimators=5000, learning_rate=0.02,
            tree_method="hist", n_jobs=-1, random_state=seed,
            use_label_encoder=False, eval_metric="auc",
        )
        model.fit(
            X.iloc[trn_idx], y.iloc[trn_idx],
            eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
            early_stopping_rounds=100, verbose=False,
        )
        oof_preds[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / n_folds
        print(f"AUC: {roc_auc_score(y.iloc[val_idx], oof_preds[val_idx]):.5f}")

    oof_auc = roc_auc_score(y, oof_preds)
    print(f"XGBoost OOF AUC: {oof_auc:.5f}\n")
    return oof_preds, test_preds, oof_auc


# ──────────────────────────────────────────────
# 8C. CatBoost
# ──────────────────────────────────────────────

def train_catboost_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame,
                       cat_features: list, n_folds: int = N_FOLDS, seed: int = RANDOM_SEED):
    """CatBoost with native categorical handling."""
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    params = dict(
        iterations=3000, learning_rate=0.05, depth=6,
        l2_leaf_reg=3, bagging_temperature=1,
        random_strength=1, border_count=128,
        loss_function="Logloss", eval_metric="AUC",
        auto_class_weights="Balanced",
        early_stopping_rounds=100, verbose=False,
        random_seed=seed,
    )

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"  Fold {fold+1}/{n_folds}", end="  ")
        trn_pool = Pool(X.iloc[trn_idx], y.iloc[trn_idx], cat_features=cat_features)
        val_pool = Pool(X.iloc[val_idx], y.iloc[val_idx], cat_features=cat_features)
        test_pool = Pool(X_test, cat_features=cat_features)

        model = CatBoostClassifier(**params)
        model.fit(trn_pool, eval_set=val_pool)
        oof_preds[val_idx] = model.predict_proba(val_pool)[:, 1]
        test_preds += model.predict_proba(test_pool)[:, 1] / n_folds
        print(f"AUC: {roc_auc_score(y.iloc[val_idx], oof_preds[val_idx]):.5f}")

    oof_auc = roc_auc_score(y, oof_preds)
    print(f"CatBoost OOF AUC: {oof_auc:.5f}\n")
    return oof_preds, test_preds, oof_auc


# ──────────────────────────────────────────────
# 8D. Deep Neural Tabular Model
# ──────────────────────────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.Dropout(dropout),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class TabularNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, n_blocks: int = 4,
                 dropout: float = 0.3):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.head(self.blocks(self.input_layer(x))).squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.0):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=torch.tensor(self.pos_weight, device=logits.device),
            reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


def train_nn_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame,
                n_folds: int = N_FOLDS, seed: int = RANDOM_SEED,
                epochs: int = 50, batch_size: int = 2048):
    """Train tabular neural network with K-fold CV."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Training on: {device}")

    # Impute + scale
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_arr = scaler.fit_transform(imp.fit_transform(X))
    X_test_arr = scaler.transform(imp.transform(X_test))
    y_arr = y.values.astype(np.float32)
    pos_weight = (y_arr == 0).sum() / (y_arr == 1).sum()

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    torch.manual_seed(seed)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_arr, y_arr)):
        print(f"  Fold {fold+1}/{n_folds}", end="  ")
        X_trn = torch.tensor(X_arr[trn_idx], dtype=torch.float32)
        y_trn = torch.tensor(y_arr[trn_idx], dtype=torch.float32)
        X_val = torch.tensor(X_arr[val_idx], dtype=torch.float32).to(device)

        loader = DataLoader(TensorDataset(X_trn, y_trn), batch_size=batch_size, shuffle=True)
        model = TabularNN(X_arr.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = FocalLoss(gamma=2.0, pos_weight=pos_weight)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_auc, best_preds = 0, None
        for epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_preds = torch.sigmoid(model(X_val)).cpu().numpy()
            auc = roc_auc_score(y_arr[val_idx], val_preds)
            if auc > best_auc:
                best_auc, best_preds = auc, val_preds

        oof_preds[val_idx] = best_preds
        # Test predictions
        X_tst = torch.tensor(X_test_arr, dtype=torch.float32).to(device)
        model.eval()
        with torch.no_grad():
            test_preds += torch.sigmoid(model(X_tst)).cpu().numpy() / n_folds
        print(f"Best AUC: {best_auc:.5f}")

    oof_auc = roc_auc_score(y, oof_preds)
    print(f"NN OOF AUC: {oof_auc:.5f}\n")
    return oof_preds, test_preds, oof_auc


# ═══════════════════════════════════════════════════════════════
# 9. STACKING META-LEARNER
# ═══════════════════════════════════════════════════════════════

def train_meta_learner(oof_matrix: np.ndarray, y: np.ndarray,
                        test_matrix: np.ndarray) -> tuple:
    """
    Train a stacking meta-learner on OOF predictions.
    Uses Logistic Regression + small LightGBM + Ridge ensemble.
    """
    print("--- Meta-Learner Training ---")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    meta_oof = np.zeros(len(y))
    meta_test = np.zeros(len(test_matrix))

    # Logistic Regression meta
    lr = LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_SEED)
    for trn_idx, val_idx in skf.split(oof_matrix, y):
        lr.fit(oof_matrix[trn_idx], y[trn_idx])
        meta_oof[val_idx] += lr.predict_proba(oof_matrix[val_idx])[:, 1] / 2
        meta_test += lr.predict_proba(test_matrix)[:, 1] / (N_FOLDS * 2)

    # Small LightGBM meta
    lgbm_meta = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        random_state=RANDOM_SEED, n_jobs=-1
    )
    for trn_idx, val_idx in skf.split(oof_matrix, y):
        lgbm_meta.fit(oof_matrix[trn_idx], y[trn_idx])
        meta_oof[val_idx] += lgbm_meta.predict_proba(oof_matrix[val_idx])[:, 1] / 2
        meta_test += lgbm_meta.predict_proba(test_matrix)[:, 1] / (N_FOLDS * 2)

    meta_auc = roc_auc_score(y, meta_oof)
    print(f"Meta-Learner OOF AUC: {meta_auc:.5f}")
    return meta_oof, meta_test, meta_auc


# ═══════════════════════════════════════════════════════════════
# 10. CALIBRATION
# ═══════════════════════════════════════════════════════════════

def isotonic_calibrate(oof_preds: np.ndarray, y: np.ndarray,
                        test_preds: np.ndarray) -> np.ndarray:
    """Isotonic regression calibration on OOF predictions."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_preds, y)
    return iso.predict(test_preds)


# ═══════════════════════════════════════════════════════════════
# 11. FULL PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_pipeline():
    t0 = time.time()

    # ── Load data ────────────────────────────────────────────
    print("=" * 60)
    print("Loading data...")
    train = reduce_memory(pd.read_csv(DATA_DIR / "application_train.csv"))
    test  = reduce_memory(pd.read_csv(DATA_DIR / "application_test.csv"))
    print(f"Train: {train.shape}, Test: {test.shape}")

    # ── Secondary table aggregations ─────────────────────────
    print("\nAggregating secondary tables...")
    bureau_agg = aggregate_bureau(DATA_DIR)
    prev_agg   = aggregate_previous(DATA_DIR)
    pos_agg    = aggregate_pos_cash(DATA_DIR)
    inst_agg   = aggregate_installments(DATA_DIR)
    cc_agg     = aggregate_credit_card(DATA_DIR)

    for agg_df in [bureau_agg, prev_agg, pos_agg, inst_agg, cc_agg]:
        train = train.merge(agg_df, on=ID_COL, how="left")
        test  = test.merge(agg_df,  on=ID_COL, how="left")
    del bureau_agg, prev_agg, pos_agg, inst_agg, cc_agg
    gc.collect()
    print(f"After merges — Train: {train.shape}, Test: {test.shape}")

    # ── Feature engineering ──────────────────────────────────
    print("\nFeature engineering...")
    train = engineer_features(train)
    test  = engineer_features(test)

    # ── Group-median imputation ──────────────────────────────
    for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        train, test = group_median_impute(train, test, "OCCUPATION_TYPE", col)

    # ── Categorical handling ─────────────────────────────────
    cat_cols = train.select_dtypes("object").columns.tolist()
    cat_cols = [c for c in cat_cols if c != ID_COL]
    high_card = [c for c in cat_cols if train[c].nunique() > 10]
    low_card  = [c for c in cat_cols if train[c].nunique() <= 10]

    print(f"Categorical cols: {len(cat_cols)} (high-card: {len(high_card)}, low-card: {len(low_card)})")

    # Frequency encode high-cardinality
    train, test = frequency_encode(train, test, high_card)

    # Target encode (K-fold, no leakage)
    print("Target encoding...")
    train, test = kfold_target_encode(train, test, cat_cols, TARGET, n_splits=N_FOLDS)

    # Label encode for models that need numeric
    for col in cat_cols:
        train[col] = pd.factorize(train[col])[0]
        test[col]  = pd.factorize(test[col])[0]

    # ── Feature selection: remove correlated ─────────────────
    feature_cols = [c for c in train.columns if c not in [TARGET, ID_COL]]
    train_feats = train[feature_cols].fillna(-999)
    corr_drop = remove_correlated_features(train_feats)
    feature_cols = [c for c in feature_cols if c not in corr_drop]
    print(f"Features after correlation filter: {len(feature_cols)}")

    # ── Adversarial validation ───────────────────────────────
    leaky_cols = adversarial_validation(train, test, feature_cols)
    feature_cols = [c for c in feature_cols if c not in leaky_cols]

    # ── Add-on features (PCA + KMeans) ───────────────────────
    pca_feat_cols = feature_cols[:50]  # use top 50 numeric features for PCA
    train, test = add_pca_features(train, test, pca_feat_cols, n_components=8)
    train, test = add_cluster_features(train, test, pca_feat_cols, n_clusters=8)
    feature_cols += [f"PCA_{i}" for i in range(8)] + ["KMEANS_CLUSTER"]

    # ── Prepare final arrays ─────────────────────────────────
    X = train[feature_cols]
    y = train[TARGET].astype(int)
    X_test = test[feature_cols]
    print(f"\nFinal feature count: {len(feature_cols)}")
    print(f"Class balance: {y.mean():.3%} positive")

    # ═══════════════════════════════════════════════════════════
    # MULTI-SEED TRAINING
    # ═══════════════════════════════════════════════════════════

    seeds = [RANDOM_SEED + i * 7 for i in range(N_SEEDS)]

    # OOF storage across seeds
    all_lgb_oof   = np.zeros(len(X))
    all_xgb_oof   = np.zeros(len(X))
    all_cat_oof   = np.zeros(len(X))
    all_nn_oof    = np.zeros(len(X))
    all_lgb_test  = np.zeros(len(X_test))
    all_xgb_test  = np.zeros(len(X_test))
    all_cat_test  = np.zeros(len(X_test))
    all_nn_test   = np.zeros(len(X_test))

    # ── Tune LightGBM once ───────────────────────────────────
    print("\n" + "=" * 60)
    print("Tuning LightGBM (Optuna)...")
    lgb_params = tune_lightgbm(X, y, n_trials=OPTUNA_TRIALS)

    # ── Tune XGBoost once ───────────────────────────────────
    print("\nTuning XGBoost (Optuna)...")
    xgb_params = tune_xgboost(X, y, n_trials=OPTUNA_TRIALS)

    cat_feature_indices = [i for i, c in enumerate(feature_cols) if X[c].dtype == "object"]

    for seed_i, seed in enumerate(seeds):
        print(f"\n{'=' * 60}")
        print(f"SEED {seed_i+1}/{N_SEEDS}  (seed={seed})")

        print("\n--- LightGBM ---")
        lgb_oof, lgb_test, lgb_auc = train_lightgbm_cv(X, y, X_test, lgb_params, seed=seed)
        all_lgb_oof  += lgb_oof  / N_SEEDS
        all_lgb_test += lgb_test / N_SEEDS

        print("--- XGBoost ---")
        xgb_oof, xgb_test, xgb_auc = train_xgboost_cv(X, y, X_test, xgb_params, seed=seed)
        all_xgb_oof  += xgb_oof  / N_SEEDS
        all_xgb_test += xgb_test / N_SEEDS

        print("--- CatBoost ---")
        cat_oof, cat_test, cat_auc = train_catboost_cv(
            X, y, X_test, cat_feature_indices, seed=seed
        )
        all_cat_oof  += cat_oof  / N_SEEDS
        all_cat_test += cat_test / N_SEEDS

        print("--- Neural Network ---")
        nn_oof, nn_test, nn_auc = train_nn_cv(X, y, X_test, seed=seed)
        all_nn_oof  += nn_oof  / N_SEEDS
        all_nn_test += nn_test / N_SEEDS

    # ─── Final OOF AUCs ─────────────────────────────────────
    lgb_final_auc = roc_auc_score(y, all_lgb_oof)
    xgb_final_auc = roc_auc_score(y, all_xgb_oof)
    cat_final_auc = roc_auc_score(y, all_cat_oof)
    nn_final_auc  = roc_auc_score(y, all_nn_oof)

    print(f"\n{'=' * 60}")
    print("Seed-Averaged OOF AUCs:")
    print(f"  LightGBM : {lgb_final_auc:.5f}")
    print(f"  XGBoost  : {xgb_final_auc:.5f}")
    print(f"  CatBoost : {cat_final_auc:.5f}")
    print(f"  NN       : {nn_final_auc:.5f}")

    # ═══════════════════════════════════════════════════════════
    # STACKING
    # ═══════════════════════════════════════════════════════════
    print("\n--- Stacking ---")
    oof_matrix  = np.column_stack([all_lgb_oof,  all_xgb_oof,  all_cat_oof,  all_nn_oof])
    test_matrix = np.column_stack([all_lgb_test, all_xgb_test, all_cat_test, all_nn_test])

    meta_oof, meta_test, meta_auc = train_meta_learner(oof_matrix, y.values, test_matrix)

    # ═══════════════════════════════════════════════════════════
    # WEIGHTED BLEND (OOF-based weights)
    # ═══════════════════════════════════════════════════════════
    aucs = np.array([lgb_final_auc, xgb_final_auc, cat_final_auc, nn_final_auc])
    weights = aucs / aucs.sum()
    print(f"\nWeighted blend weights: LGB={weights[0]:.3f} XGB={weights[1]:.3f} "
          f"CAT={weights[2]:.3f} NN={weights[3]:.3f}")

    blend_oof  = (weights * oof_matrix).sum(axis=1)
    blend_test = (weights * test_matrix).sum(axis=1)
    blend_auc  = roc_auc_score(y, blend_oof)
    print(f"Blend OOF AUC: {blend_auc:.5f}")

    # ── Final: 70% meta + 30% blend ─────────────────────────
    final_oof  = 0.7 * meta_oof  + 0.3 * blend_oof
    final_test = 0.7 * meta_test + 0.3 * blend_test
    final_auc  = roc_auc_score(y, final_oof)
    print(f"Final OOF AUC (meta+blend): {final_auc:.5f}")

    # ═══════════════════════════════════════════════════════════
    # CALIBRATION
    # ═══════════════════════════════════════════════════════════
    print("\n--- Isotonic Calibration ---")
    final_test_calibrated = isotonic_calibrate(final_oof, y.values, final_test)

    # ═══════════════════════════════════════════════════════════
    # SUBMISSION
    # ═══════════════════════════════════════════════════════════
    final_test_calibrated = np.clip(final_test_calibrated, 0.001, 0.999)

    submission = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET: final_test_calibrated
    })
    sub_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"\nSubmission saved to: {sub_path}")
    print(f"Prediction range: [{final_test_calibrated.min():.4f}, {final_test_calibrated.max():.4f}]")
    print(f"Mean prediction: {final_test_calibrated.mean():.4f}")

    elapsed = (time.time() - t0) / 60
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete in {elapsed:.1f} minutes")
    print(f"Final OOF AUC: {final_auc:.5f}")
    print("=" * 60)

    return submission

if __name__ == "__main__":
    # Install dependencies if needed:
    # pip install lightgbm xgboost catboost optuna shap category_encoders torch scikit-learn pandas numpy
    submission = run_pipeline()
    print(submission.head())
