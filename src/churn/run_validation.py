"""Run the nested cross-validation and store the out-of-fold predictions.

    python -m churn.run_validation                 # all models, about 10 minutes on 4 cores
    python -m churn.run_validation "CatBoost"      # one model
    python -m churn.run_validation "TabPFN v2"     # needs: pip install -e ".[tabpfn]"
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd

from churn.config import RESULTS_DIR
from churn.data_loader import get_feature_target, load_raw, one_row_per_customer
from churn.models import SEARCH_SPACE, nested_cv, outer_splits


TABPFN_URL = "https://storage.googleapis.com/tabpfn-v2-model-files/05152025/tabpfn-v2-classifier.ckpt"
TABPFN_FILE = Path(os.environ.get("TABPFN_V2_FILE", "~/.cache/tabpfn/tabpfn-v2-classifier.ckpt")).expanduser()


def result_file(name: str):
    return RESULTS_DIR / f"oof_{name.lower().replace(' ', '_')}.csv.gz"


def tabpfn_cv(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """TabPFN v2, a pretrained transformer for small tables. It needs no tuning.

    The v2 weights are open. The weights of version 2.5 and later need a licence
    agreement, so this project does not use them.
    """
    from tabpfn import TabPFNClassifier

    from churn.config import CATEGORICAL_COLS, RANDOM_SEED

    if not TABPFN_FILE.exists():
        raise FileNotFoundError(f"Download {TABPFN_URL} to {TABPFN_FILE} first.")
    X = X.copy()
    X[CATEGORICAL_COLS] = X[CATEGORICAL_COLS].apply(lambda s: s.astype("category").cat.codes)
    parts = []
    for fold, (train, test) in enumerate(outer_splits(X, y)):
        model = TabPFNClassifier(
            model_path=str(TABPFN_FILE),
            categorical_features_indices=[X.columns.get_loc(c) for c in CATEGORICAL_COLS],
            n_estimators=4,
            ignore_pretraining_limits=True,
            random_state=RANDOM_SEED,
        ).fit(X.iloc[train].to_numpy(float), y.iloc[train])
        prob = model.predict_proba(X.iloc[test].to_numpy(float))[:, 1]
        parts.append(
            pd.DataFrame({"model": "TabPFN v2", "fold": fold, "row": test, "y": y.iloc[test].to_numpy(), "prob": prob})
        )
    return pd.concat(parts, ignore_index=True)


def main(names: list[str]) -> None:
    X, y = get_feature_target(one_row_per_customer(load_raw()))
    for name in names:
        start = time.time()
        oof = tabpfn_cv(X, y) if name == "TabPFN v2" else nested_cv(name, X, y)
        oof.round({"prob": 6}).to_csv(result_file(name), index=False)
        print(f"{name}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(SEARCH_SPACE))
