import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import BayesianRidge, HuberRegressor, LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_DIR = Path(__file__).resolve().parent
RAW_CSV = PROJECT_DIR / "2-pengambilan_data" / "data" / "data_kualitas_udara_mendenrejo.csv"
PREPARED_CSV = PROJECT_DIR / "4-data_preparation" / "data" / "data_prepared.csv"
MODEL_DIR = PROJECT_DIR / "5-modeling" / "models"
EVAL_DIR = PROJECT_DIR / "6-evaluation" / "results"
DEPLOY_DIR = PROJECT_DIR / "7-deployment"
DEPLOY_MODEL_DIR = DEPLOY_DIR / "models"

# 7 fitur kausal lintas-polutan (tanpa CH4 karena hanya memiliki 8/365 hari observasi satelit asli)
CLASSIFIER_FEATURES = [
    "CO",
    "NO2",
    "SO2",
    "CO_roll3",
    "CO_roll7",
    "NO2_roll3",
    "SO2_roll3",
]
REGRESSOR_FEATURES = ["CO", "NO2", "SO2"]
CLASS_NAMES = ["Baik / Normal", "Waspada / Tinggi"]


def build_supervised_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Menyusun dataset supervised kausal (t -> t+1) dari data_prepared.csv tanpa kebocoran data.
    Sekaligus menyertakan penanda apakah target hari t+1 merupakan observasi satelit asli
    (bukan titik hasil interpolasi) dari data mentah Sentinel-5P.
    """
    if not PREPARED_CSV.is_file():
        raise FileNotFoundError(f"Berkas data_prepared.csv tidak ditemukan: {PREPARED_CSV}")

    df = pd.read_csv(PREPARED_CSV, parse_dates=["DATE_TIME"]).sort_values("DATE_TIME").reset_index(drop=True)
    if RAW_CSV.is_file():
        raw = pd.read_csv(RAW_CSV, parse_dates=["DATE_TIME"]).sort_values("DATE_TIME").reset_index(drop=True)
        co_obs = raw["CO"].notna().astype(int)
    else:
        co_obs = pd.Series(np.ones(len(df), dtype=int))

    frame = pd.DataFrame({"DATE_TIME": df["DATE_TIME"]})
    frame["CO"] = df["CO"]
    frame["NO2"] = df["NO2"]
    frame["SO2"] = df["SO2"]
    frame["CO_roll3"] = df["CO"].rolling(3).mean()
    frame["CO_roll7"] = df["CO"].rolling(7).mean()
    frame["NO2_roll3"] = df["NO2"].rolling(3).mean()
    frame["SO2_roll3"] = df["SO2"].rolling(3).mean()
    frame["target_CO_next"] = df["CO"].shift(-1)
    frame["target_CO_next_observed"] = co_obs.shift(-1)

    frame = frame.dropna().reset_index(drop=True)
    split_idx = int(len(frame) * 0.8)
    train_df = frame.iloc[:split_idx].reset_index(drop=True)
    test_df = frame.iloc[split_idx:].reset_index(drop=True)
    return frame, train_df, test_df


def _build_classifiers() -> dict:
    return {
        "RandomForest_d4": RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=8, class_weight="balanced", random_state=42
        ),
        "LogReg_L2": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42),
        ),
        "SVC_RBF": make_pipeline(
            StandardScaler(),
            SVC(C=1.0, class_weight="balanced", probability=True, random_state=42),
        ),
        "ExtraTrees_d4": ExtraTreesClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=8, class_weight="balanced", random_state=42
        ),
        "LGBM_Regularized": LGBMClassifier(
            n_estimators=80,
            max_depth=3,
            num_leaves=6,
            learning_rate=0.05,
            min_child_samples=15,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        ),
    }


def _build_regressors() -> dict:
    return {
        "BayesianRidge": make_pipeline(StandardScaler(), BayesianRidge()),
        "RidgeCV": make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1.0, 5.0, 10.0, 50.0, 100.0])),
        "HuberRegressor": make_pipeline(StandardScaler(), HuberRegressor(max_iter=500)),
        "RandomForestReg_d4": RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=42
        ),
    }


def train_models() -> dict:
    full_df, train_df, test_df = build_supervised_dataset()

    # Ambang kategori kualitas udara CO dihitung MURNI dari data latih (0% kebocoran test)
    co_threshold = float(np.median(train_df["target_CO_next"]))
    y_train_reg = train_df["target_CO_next"].to_numpy()
    y_train_cls = (y_train_reg >= co_threshold).astype(int)

    X_train_cls = train_df[CLASSIFIER_FEATURES].to_numpy()
    X_train_reg = train_df[REGRESSOR_FEATURES].to_numpy()

    # 5-Block Contiguous Temporal CV pada Train Set dengan Embargo 2 Hari
    blocks = np.array_split(np.arange(len(train_df)), 5)
    cls_results = []
    best_cls_name = None
    best_cls_est = None
    best_cls_score = -1.0

    for name, candidate in _build_classifiers().items():
        oof_true, oof_pred, fold_tr_acc = [], [], []
        for blk in blocks:
            embargo = set(range(max(0, int(blk[0]) - 2), min(len(train_df), int(blk[-1]) + 3)))
            tr_i = np.array([i for i in range(len(train_df)) if i not in embargo])

            # Ambang fold dihitung ulang di dalam train fold
            th_fold = float(np.median(y_train_reg[tr_i]))
            y_tr_f = (y_train_reg[tr_i] >= th_fold).astype(int)
            y_va_f = (y_train_reg[blk] >= th_fold).astype(int)

            est = clone(candidate).fit(X_train_cls[tr_i], y_tr_f)
            fold_tr_acc.append(accuracy_score(y_tr_f, est.predict(X_train_cls[tr_i])))
            oof_pred.extend(est.predict(X_train_cls[blk]))
            oof_true.extend(y_va_f)

        tr_acc = float(np.mean(fold_tr_acc))
        cv_acc = float(accuracy_score(oof_true, oof_pred))
        cv_bacc = float(balanced_accuracy_score(oof_true, oof_pred))
        cv_f1 = float(f1_score(oof_true, oof_pred, average="macro", zero_division=0))
        gap = float(tr_acc - cv_acc)
        sel_score = cv_f1 - max(0.0, gap - 0.10) * 0.5

        cls_results.append(
            {
                "model": name,
                "train_accuracy_mean": tr_acc,
                "cv_accuracy": cv_acc,
                "cv_balanced_accuracy": cv_bacc,
                "cv_macro_f1": cv_f1,
                "train_val_gap": gap,
                "selection_score": float(sel_score),
            }
        )
        if sel_score > best_cls_score:
            best_cls_score = sel_score
            best_cls_name = name
            best_cls_est = candidate

    reg_results = []
    best_reg_name = None
    best_reg_est = None
    best_reg_r2 = -1e9

    for name, candidate in _build_regressors().items():
        oof_true_r, oof_pred_r = [], []
        for blk in blocks:
            embargo = set(range(max(0, int(blk[0]) - 2), min(len(train_df), int(blk[-1]) + 3)))
            tr_i = np.array([i for i in range(len(train_df)) if i not in embargo])
            est = clone(candidate).fit(X_train_reg[tr_i], y_train_reg[tr_i])
            oof_pred_r.extend(est.predict(X_train_reg[blk]))
            oof_true_r.extend(y_train_reg[blk])

        oof_true_arr = np.asarray(oof_true_r)
        oof_pred_arr = np.asarray(oof_pred_r)
        cv_r2 = float(r2_score(oof_true_arr, oof_pred_arr))
        cv_rmse = float(np.sqrt(mean_squared_error(oof_true_arr, oof_pred_arr)))
        cv_mae = float(mean_absolute_error(oof_true_arr, oof_pred_arr))
        cv_mape = float(np.mean(np.abs((oof_true_arr - oof_pred_arr) / (oof_true_arr + 1e-9))) * 100.0)
        reg_results.append(
            {
                "model": name,
                "cv_r2": cv_r2,
                "cv_rmse": cv_rmse,
                "cv_mae": cv_mae,
                "cv_mape_pct": cv_mape,
            }
        )
        if cv_r2 > best_reg_r2:
            best_reg_r2 = cv_r2
            best_reg_name = name
            best_reg_est = candidate

    final_clf = clone(best_cls_est).fit(X_train_cls, y_train_cls)
    final_reg = clone(best_reg_est).fit(X_train_reg, y_train_reg)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "best_classifier": best_cls_name,
        "best_regressor": best_reg_name,
        "co_threshold_mol_m2": co_threshold,
        "class_names": CLASS_NAMES,
        "classifier_features": CLASSIFIER_FEATURES,
        "regressor_features": REGRESSOR_FEATURES,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "train_date_range": [str(train_df["DATE_TIME"].min().date()), str(train_df["DATE_TIME"].max().date())],
        "test_date_range": [str(test_df["DATE_TIME"].min().date()), str(test_df["DATE_TIME"].max().date())],
        "train_feature_means": {c: float(train_df[c].mean()) for c in CLASSIFIER_FEATURES},
    }

    comparison = {"classification": cls_results, "regression": reg_results}
    with (MODEL_DIR / "model_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    with (MODEL_DIR / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    joblib.dump(final_clf, MODEL_DIR / "air_quality_classifier.joblib", compress=3)
    joblib.dump(final_reg, MODEL_DIR / "co_regressor.joblib", compress=3)

    for fname in ("air_quality_classifier.joblib", "co_regressor.joblib", "model_metadata.json"):
        shutil.copy2(MODEL_DIR / fname, DEPLOY_MODEL_DIR / fname)

    print(f"Klasifikasi terpilih: {best_cls_name} (CV Macro-F1={best_cls_score:.4f}, Threshold CO={co_threshold:.6f} mol/m2)")
    print(f"Regresi terpilih    : {best_reg_name} (CV R2={best_reg_r2:.4f})")
    return {"metadata": metadata, "comparison": comparison}


def evaluate_models() -> dict:
    _, train_df, test_df = build_supervised_dataset()
    with (MODEL_DIR / "model_metadata.json").open(encoding="utf-8") as f:
        meta = json.load(f)

    clf = joblib.load(MODEL_DIR / "air_quality_classifier.joblib")
    reg = joblib.load(MODEL_DIR / "co_regressor.joblib")
    th = float(meta["co_threshold_mol_m2"])

    X_tr_c = train_df[CLASSIFIER_FEATURES].to_numpy()
    y_tr_r = train_df["target_CO_next"].to_numpy()
    y_tr_c = (y_tr_r >= th).astype(int)

    X_te_c = test_df[CLASSIFIER_FEATURES].to_numpy()
    y_te_r = test_df["target_CO_next"].to_numpy()
    y_te_c = (y_te_r >= th).astype(int)

    tr_preds = clf.predict(X_tr_c)
    te_preds = clf.predict(X_te_c)
    te_probs = clf.predict_proba(X_te_c)[:, 1]

    obs_mask = test_df["target_CO_next_observed"].to_numpy() == 1
    reg_preds = reg.predict(test_df[REGRESSOR_FEATURES].to_numpy())
    pers_preds = test_df["CO"].to_numpy()

    metrics = {
        "best_classifier": meta["best_classifier"],
        "best_regressor": meta["best_regressor"],
        "co_threshold_mol_m2": th,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "observed_test_samples": int(obs_mask.sum()),
        "train_accuracy": float(accuracy_score(y_tr_c, tr_preds)),
        "test_accuracy": float(accuracy_score(y_te_c, te_preds)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_te_c, te_preds)),
        "test_macro_f1": float(f1_score(y_te_c, te_preds, average="macro", zero_division=0)),
        "test_weighted_f1": float(f1_score(y_te_c, te_preds, average="weighted", zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_te_c, te_probs)),
        "observed_only_test_accuracy": float(accuracy_score(y_te_c[obs_mask], te_preds[obs_mask])),
        "observed_only_test_roc_auc": float(roc_auc_score(y_te_c[obs_mask], te_probs[obs_mask])),
        "confusion_matrix": confusion_matrix(y_te_c, te_preds, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_te_c, te_preds, labels=[0, 1], target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
        "regression_test_rmse": float(np.sqrt(mean_squared_error(y_te_r, reg_preds))),
        "regression_test_mae": float(mean_absolute_error(y_te_r, reg_preds)),
        "regression_test_mape_pct": float(np.mean(np.abs((y_te_r - reg_preds) / y_te_r)) * 100.0),
        "regression_test_r2": float(r2_score(y_te_r, reg_preds)),
        "persistence_test_r2": float(r2_score(y_te_r, pers_preds)),
        "persistence_test_mae": float(mean_absolute_error(y_te_r, pers_preds)),
    }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with (EVAL_DIR / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame(
        {
            "DATE_TIME": test_df["DATE_TIME"],
            "actual_CO_next": y_te_r,
            "predicted_CO_next": reg_preds,
            "observed_satellite": test_df["target_CO_next_observed"].astype(int),
            "actual_class": y_te_c,
            "predicted_class": te_preds,
            "prob_waspada": te_probs,
        }
    ).to_csv(EVAL_DIR / "test_predictions.csv", index=False)

    print(
        f"Test Acc={metrics['test_accuracy']*100:.2f}% (Obs-Only={metrics['observed_only_test_accuracy']*100:.2f}%), "
        f"BalAcc={metrics['test_balanced_accuracy']*100:.2f}%, MacroF1={metrics['test_macro_f1']*100:.2f}%, ROC-AUC={metrics['test_roc_auc']:.4f}"
    )
    print(
        f"Regresi Test CO: MAE={metrics['regression_test_mae']:.6f}, RMSE={metrics['regression_test_rmse']:.6f}, "
        f"MAPE={metrics['regression_test_mape_pct']:.2f}%, R2={metrics['regression_test_r2']:.4f} (Persistence R2={metrics['persistence_test_r2']:.4f})"
    )
    return metrics


if __name__ == "__main__":
    train_models()
    evaluate_models()

