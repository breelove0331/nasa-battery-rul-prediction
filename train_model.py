from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =========================
# 0. Settings
# =========================

DATA_PATH = "battery_rul_dataset.csv"
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"

GROUP_COL = "battery_id"
TARGET_COL = "RUL"
RANDOM_STATE = 42

# Main clean baseline. B0007 is excluded from the main result because its EOL
# label is sensitive to the tolerance rule and degraded validation stability.
CLEAN_ID_BATTERIES = [
    "B0005",
    "B0006",
    "B0018",
]

# Sensitivity case: include B0007 to show how a borderline EOL label affects
# model stability. This is useful for portfolio discussion, not the main claim.
SENSITIVITY_ID_BATTERIES = [
    "B0005",
    "B0006",
    "B0007",
    "B0018",
]

# Same nominal 24C / 2A setting, but different batch and trajectory.
OOD_TEST_BATTERIES = [
    "B0036",
]


NUMERIC_FEATURE_CANDIDATES = [
    "Capacity",
    "SOH",
    "capacity_fade",
    "capacity_fade_ratio",
    "elapsed_time_days",
    "cycle_per_day",
    "ambient_temperature",
    "model_discharge_current",
    "cutoff_voltage",
    "eol_effective_threshold",
    "capacity_margin_to_eol",
    "Re",
    "Rct",
    "current_x_temperature",
    "current_x_cutoff_voltage",
    "current_x_capacity_margin",
    "Re_x_current",
    "Re_x_temperature",
    "Rct_x_current",
    "Rct_x_temperature",
]

CATEGORICAL_FEATURE_CANDIDATES = [
    "protocol_group",
    "discharge_method",
    "model_discharge_current_group",
]


# =========================
# 1. Load / Feature Selection
# =========================

def load_dataset():
    df = pd.read_csv(DATA_PATH)

    required_cols = [
        GROUP_COL,
        TARGET_COL,
        "cycle",
    ]
    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df["cycle"] = pd.to_numeric(df["cycle"], errors="coerce")
    df = df.dropna(subset=[GROUP_COL, TARGET_COL, "cycle"]).copy()
    df = df.sort_values([GROUP_COL, "cycle"]).reset_index(drop=True)

    return df


def select_features(df):
    numeric_features = [
        col for col in NUMERIC_FEATURE_CANDIDATES
        if col in df.columns
    ]
    categorical_features = [
        col for col in CATEGORICAL_FEATURE_CANDIDATES
        if col in df.columns
    ]

    if not numeric_features and not categorical_features:
        raise ValueError("No usable feature columns were found.")

    return numeric_features, categorical_features


def subset_existing_batteries(df, batteries):
    available = set(df[GROUP_COL].unique())
    return [
        battery_id for battery_id in batteries
        if battery_id in available
    ]


# =========================
# 2. Model
# =========================

def build_model(numeric_features, categorical_features):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    regressor = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", regressor),
        ]
    )


def predict_with_interval(model, X):
    preprocessor = model.named_steps["preprocess"]
    regressor = model.named_steps["model"]

    X_transformed = preprocessor.transform(X)
    tree_predictions = np.vstack(
        [
            estimator.predict(X_transformed)
            for estimator in regressor.estimators_
        ]
    )

    return {
        "predicted_RUL": tree_predictions.mean(axis=0),
        "predicted_RUL_p10": np.quantile(tree_predictions, 0.10, axis=0),
        "predicted_RUL_p50": np.quantile(tree_predictions, 0.50, axis=0),
        "predicted_RUL_p90": np.quantile(tree_predictions, 0.90, axis=0),
    }


# =========================
# 3. Evaluation
# =========================

def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }


def run_leave_one_battery_out(
    df,
    numeric_features,
    categorical_features,
    batteries,
    experiment_name,
):
    id_batteries = subset_existing_batteries(df, batteries)
    id_df = df[df[GROUP_COL].isin(id_batteries)].copy()

    if len(id_batteries) < 2:
        raise ValueError(f"At least two batteries are required for {experiment_name}.")

    feature_cols = numeric_features + categorical_features
    logo = LeaveOneGroupOut()

    result_rows = []
    pred_frames = []

    for fold, (train_idx, test_idx) in enumerate(
        logo.split(id_df[feature_cols], id_df[TARGET_COL], groups=id_df[GROUP_COL]),
        start=1,
    ):
        train_df = id_df.iloc[train_idx].copy()
        test_df = id_df.iloc[test_idx].copy()
        test_battery = test_df[GROUP_COL].iloc[0]

        model = build_model(numeric_features, categorical_features)
        model.fit(train_df[feature_cols], train_df[TARGET_COL])

        interval_pred = predict_with_interval(model, test_df[feature_cols])
        y_pred = interval_pred["predicted_RUL"]
        metrics = regression_metrics(test_df[TARGET_COL], y_pred)

        result_rows.append(
            {
                "experiment": experiment_name,
                "fold": fold,
                "test_battery": test_battery,
                "n_train": len(train_df),
                "n_test": len(test_df),
                **metrics,
            }
        )

        pred_df = test_df[[GROUP_COL, "cycle", TARGET_COL]].copy()
        pred_df["experiment"] = experiment_name
        pred_df["fold"] = fold

        for col, values in interval_pred.items():
            pred_df[col] = values

        pred_frames.append(pred_df)

    return pd.DataFrame(result_rows), pd.concat(pred_frames, ignore_index=True)


def run_ood_test(df, numeric_features, categorical_features):
    id_batteries = subset_existing_batteries(df, CLEAN_ID_BATTERIES)
    ood_batteries = subset_existing_batteries(df, OOD_TEST_BATTERIES)

    if not id_batteries:
        raise ValueError("No ID training batteries were found.")

    if not ood_batteries:
        raise ValueError("No OOD test batteries were found.")

    train_df = df[df[GROUP_COL].isin(id_batteries)].copy()
    test_df = df[df[GROUP_COL].isin(ood_batteries)].copy()

    feature_cols = numeric_features + categorical_features
    model = build_model(numeric_features, categorical_features)
    model.fit(train_df[feature_cols], train_df[TARGET_COL])

    interval_pred = predict_with_interval(model, test_df[feature_cols])
    y_pred = interval_pred["predicted_RUL"]
    metrics = regression_metrics(test_df[TARGET_COL], y_pred)

    result_df = pd.DataFrame(
        [
            {
                "experiment": "ood_holdout",
                "train_batteries": ",".join(id_batteries),
                "test_batteries": ",".join(ood_batteries),
                "n_train": len(train_df),
                "n_test": len(test_df),
                **metrics,
            }
        ]
    )

    pred_df = test_df[[GROUP_COL, "cycle", TARGET_COL]].copy()
    pred_df["experiment"] = "ood_holdout"

    for col, values in interval_pred.items():
        pred_df[col] = values

    return model, result_df, pred_df


# =========================
# 4. Outputs
# =========================

def plot_predictions(prediction_df, file_name, title):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    batteries = sorted(prediction_df[GROUP_COL].unique().tolist())
    fig, axes = plt.subplots(
        len(batteries),
        1,
        figsize=(10, max(4, 3 * len(batteries))),
        sharex=False,
    )

    if len(batteries) == 1:
        axes = [axes]

    for ax, battery_id in zip(axes, batteries):
        bdf = prediction_df[prediction_df[GROUP_COL] == battery_id].copy()

        ax.plot(
            bdf["cycle"],
            bdf[TARGET_COL],
            marker="o",
            label="Actual RUL",
        )
        ax.plot(
            bdf["cycle"],
            bdf["predicted_RUL"],
            marker="s",
            label="Predicted RUL",
        )

        if {
            "predicted_RUL_p10",
            "predicted_RUL_p90",
        }.issubset(bdf.columns):
            ax.fill_between(
                bdf["cycle"],
                bdf["predicted_RUL_p10"],
                bdf["predicted_RUL_p90"],
                alpha=0.2,
                label="Prediction interval (10-90%)",
            )

        ax.set_title(f"{battery_id}")
        ax.set_xlabel("Discharge cycle")
        ax.set_ylabel("RUL")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(title)
    plt.tight_layout()

    output_path = FIGURE_DIR / file_name
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved figure: {output_path}")


def save_feature_importance(model, numeric_features, categorical_features):
    preprocessor = model.named_steps["preprocess"]
    regressor = model.named_steps["model"]

    feature_names = []
    feature_names.extend(numeric_features)

    if categorical_features:
        onehot = (
            preprocessor
            .named_transformers_["cat"]
            .named_steps["onehot"]
        )
        feature_names.extend(
            onehot.get_feature_names_out(categorical_features).tolist()
        )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": regressor.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    output_path = OUTPUT_DIR / "ood_model_feature_importance.csv"
    importance_df.to_csv(output_path, index=False)

    print(f"Saved feature importance: {output_path}")


def print_summary(df, numeric_features, categorical_features):
    print("\nDataset shape:")
    print(df.shape)

    print("\nRows by battery:")
    print(df[GROUP_COL].value_counts().sort_index())

    print("\nClean ID batteries:")
    print(subset_existing_batteries(df, CLEAN_ID_BATTERIES))

    print("\nSensitivity ID batteries:")
    print(subset_existing_batteries(df, SENSITIVITY_ID_BATTERIES))

    print("\nOOD test batteries:")
    print(subset_existing_batteries(df, OOD_TEST_BATTERIES))

    print("\nNumeric features:")
    print(numeric_features)

    print("\nCategorical features:")
    print(categorical_features)

    print("\nMissing values in selected features:")
    print(df[numeric_features + categorical_features].isna().sum())


# =========================
# 5. Main
# =========================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    modeling_batteries = SENSITIVITY_ID_BATTERIES + OOD_TEST_BATTERIES
    df = df[df[GROUP_COL].isin(modeling_batteries)].copy()

    numeric_features, categorical_features = select_features(df)
    print_summary(df, numeric_features, categorical_features)

    clean_id_result, clean_id_predictions = run_leave_one_battery_out(
        df,
        numeric_features,
        categorical_features,
        CLEAN_ID_BATTERIES,
        "clean_id_leave_one_battery_out",
    )

    sensitivity_result, sensitivity_predictions = run_leave_one_battery_out(
        df,
        numeric_features,
        categorical_features,
        SENSITIVITY_ID_BATTERIES,
        "sensitivity_with_B0007_leave_one_battery_out",
    )

    ood_model, ood_result, ood_predictions = run_ood_test(
        df,
        numeric_features,
        categorical_features,
    )

    clean_id_result_path = OUTPUT_DIR / "clean_id_leave_one_battery_cv_result.csv"
    clean_id_pred_path = OUTPUT_DIR / "clean_id_leave_one_battery_cv_predictions.csv"
    sensitivity_result_path = OUTPUT_DIR / "sensitivity_with_B0007_cv_result.csv"
    sensitivity_pred_path = OUTPUT_DIR / "sensitivity_with_B0007_cv_predictions.csv"
    ood_result_path = OUTPUT_DIR / "ood_holdout_result.csv"
    ood_pred_path = OUTPUT_DIR / "ood_holdout_predictions.csv"

    clean_id_result.to_csv(clean_id_result_path, index=False)
    clean_id_predictions.to_csv(clean_id_pred_path, index=False)
    sensitivity_result.to_csv(sensitivity_result_path, index=False)
    sensitivity_predictions.to_csv(sensitivity_pred_path, index=False)
    ood_result.to_csv(ood_result_path, index=False)
    ood_predictions.to_csv(ood_pred_path, index=False)

    print("\nClean ID Leave-One-Battery-Out result:")
    print(clean_id_result)
    print("\nClean ID mean:")
    print(clean_id_result[["MAE", "RMSE", "R2"]].mean())

    print("\nSensitivity with B0007 result:")
    print(sensitivity_result)
    print("\nSensitivity with B0007 mean:")
    print(sensitivity_result[["MAE", "RMSE", "R2"]].mean())

    print("\nOOD holdout result:")
    print(ood_result)

    plot_predictions(
        clean_id_predictions,
        "clean_id_leave_one_battery_cv_predictions.png",
        "Clean In-distribution RUL Prediction",
    )
    plot_predictions(
        sensitivity_predictions,
        "sensitivity_with_B0007_cv_predictions.png",
        "Sensitivity Test: Clean ID + B0007",
    )
    plot_predictions(
        ood_predictions,
        "ood_holdout_prediction_interval.png",
        "OOD Holdout RUL Prediction with RandomForest Interval",
    )

    save_feature_importance(
        ood_model,
        numeric_features,
        categorical_features,
    )

    print("\nSaved outputs:")
    print(clean_id_result_path)
    print(clean_id_pred_path)
    print(sensitivity_result_path)
    print(sensitivity_pred_path)
    print(ood_result_path)
    print(ood_pred_path)


if __name__ == "__main__":
    main()
