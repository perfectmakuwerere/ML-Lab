import logging
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data import PROCESSED_DIR, PROJECT_ROOT, RANDOM_STATE
from src.features import build_preprocessor, split_X_y

logger = logging.getLogger(__name__)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MLFLOW_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "churn-stage4-model-comparison"

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "brier": "neg_brier_score",   # how good the probabilities are (lower = better)
}
MAIN_METRIC = "pr_auc"

def get_candidates(y: pd.Series) -> dict:
    neg_pos_ratio = (y == 0).sum() / (y == 1).sum()
    return {
       
        "baseline_dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=20, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),

        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=neg_pos_ratio,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        ),
     }
def make_pipeline(classifier) -> Pipeline:
    """Same preprocessing for every model, so the comparison is fair."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", classifier),
    ])

def evaluate(name: str, classifier, X: pd.DataFrame, y: pd.Series, cv) -> dict:
    """5-fold CV for one model. Returns mean and std of every metric."""
    pipeline = make_pipeline(classifier)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=1)

    result = {"model": name}
    for metric in SCORING:
        values = scores[f"test_{metric}"]
        if metric == "brier":
            values = -values          # sklearn returns it negative; flip back
        result[f"{metric}_mean"] = values.mean()
        result[f"{metric}_std"] = values.std()
    result["fit_seconds"] = scores["fit_time"].mean()

    with mlflow.start_run(run_name=name):
        mlflow.log_param("model", name)
        mlflow.log_params({f"clf__{k}": v for k, v in classifier.get_params().items()
                           if isinstance(v, (int, float, str, bool)) or v is None})
        mlflow.log_param("cv_folds", cv.get_n_splits())
        mlflow.log_metrics({k: v for k, v in result.items() if k != "model"})

    logger.info("%-20s PR-AUC %.3f ± %.3f | ROC-AUC %.3f ± %.3f",
                name, result["pr_auc_mean"], result["pr_auc_std"],
                result["roc_auc_mean"], result["roc_auc_std"])
    return result
def main() -> None:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    X, y = split_X_y(train)
    logger.info("Training data %s, churn rate %.3f", X.shape, y.mean())

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    # Same 5 folds for every model, so they're compared on identical splits
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = [evaluate(name, clf, X, y, cv) for name, clf in get_candidates(y).items()]

    table = (pd.DataFrame(results)
             .sort_values(f"{MAIN_METRIC}_mean", ascending=False)
             .reset_index(drop=True))
    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    print("\n", table.round(3).to_string(index=False), "\n")

    # Pick the winner by mean PR-AUC and retrain it on ALL training data.
    # (CV models each saw only 80%; the final model should see 100%.)
    best_name = table.loc[0, "model"]
    best_pipeline = make_pipeline(get_candidates(y)[best_name])
    best_pipeline.fit(X, y)

    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)
    logger.info("Best model: %s -> saved to %s", best_name, model_path)


if __name__ == "__main__":
    main()