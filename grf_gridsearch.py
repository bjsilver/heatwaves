"""Grid search bisquare LST feature combinations and optional GRF parameters."""
#%%
import itertools
import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.utils.parallel import Parallel
import grf_optimisation as optimization
from constants import CLIMATOLOGY_SCORE_THRESHOLD
from grf_fit import default_model_params, N_JOBS_MODELS, RF_FEATURES


LST_BISQUARE_FEATURES = [
    "LST_day_bisq_10px", "LST_day_bisq_20px",
    "LST_day_bisq_40px", "LST_day_bisq_80px",
]


def _normalize_candidate(name, value, defaults):
    integer_parameters = {
        "band_width", "n_estimators", "min_samples_leaf", "max_depth",
        "min_samples_split",
    }
    if name in integer_parameters:
        numeric_value = float(value)
        if not np.isfinite(numeric_value):
            raise ValueError(f"{name} candidates must be finite.")
        return int(round(numeric_value))
    if name == "elevation_alpha":
        numeric_value = float(value)
        if not np.isfinite(numeric_value) or numeric_value < 0:
            raise ValueError("elevation_alpha candidates must be finite and non-negative.")
        return numeric_value

    default_value = defaults["model_hyperparameters"][name]
    if isinstance(default_value, float):
        numeric_value = float(value)
        if not np.isfinite(numeric_value):
            raise ValueError(f"{name} candidates must be finite.")
        return numeric_value
    return value


def normalize_grid_params(raw_params, model_type):
    """Apply selected grid values to a fresh copy of the model defaults."""
    model_params = default_model_params(model_type)
    allowed_names = {"band_width", "elevation_alpha"}
    allowed_names.update(model_params["model_hyperparameters"])
    unknown_names = set(raw_params) - allowed_names
    if unknown_names:
        raise ValueError(f"Unknown {model_type} parameter(s): {sorted(unknown_names)}")

    for name, value in raw_params.items():
        normalized = _normalize_candidate(name, value, model_params)
        if name in {"band_width", "elevation_alpha"}:
            model_params[name] = normalized
        else:
            model_params["model_hyperparameters"][name] = normalized
    return model_params


def _parameter_grid_values(parameter_grid, model_type):
    values_by_name = {}
    defaults = default_model_params(model_type)
    allowed_names = {"band_width", "elevation_alpha"}
    allowed_names.update(defaults["model_hyperparameters"])
    unknown_names = set(parameter_grid) - allowed_names
    if unknown_names:
        raise ValueError(f"Unknown {model_type} parameter(s): {sorted(unknown_names)}")

    for name, values in parameter_grid.items():
        if isinstance(values, (str, bytes)):
            raise ValueError(f"Grid values for {name} must be a non-empty iterable.")
        try:
            candidates = list(values)
        except TypeError as exc:
            raise ValueError(
                f"Grid values for {name} must be a non-empty iterable."
            ) from exc
        if not candidates:
            raise ValueError(f"Grid values for {name} must not be empty.")
        values_by_name[name] = [
            _normalize_candidate(name, value, defaults) for value in candidates
        ]
    return values_by_name


def run_grid_search(
    model_type="rf",
    parameter_grid=None,
    folds=optimization.N_FOLDS,
    time_stride=optimization.TIME_STRIDE,
):
    """Evaluate each non-empty bisquare feature subset with station-level k-fold CV.

    Other default features are retained. Optional ``parameter_grid`` values are
    evaluated for each feature subset; omitted model parameters use defaults.
    All subsets use the same complete-case data and station folds.
    """
    if model_type not in ("rf", "xgb"):
        raise ValueError("model_type must be 'rf' or 'xgb'.")
    if folds < 1 or time_stride < 1:
        raise ValueError("folds and time_stride must be positive.")
    if parameter_grid is None:
        parameter_grid = {}

    grid_values = _parameter_grid_values(parameter_grid, model_type)
    names = list(grid_values)
    combinations = []
    seen_configs = set()
    base_features = [name for name in RF_FEATURES if name != "LST_day_bisq"]
    for size in range(1, len(LST_BISQUARE_FEATURES) + 1):
        for subset in itertools.combinations(LST_BISQUARE_FEATURES, size):
            features = base_features + list(subset)
            for values in itertools.product(*(grid_values[name] for name in names)):
                model_params = normalize_grid_params(dict(zip(names, values)), model_type)
                key = json.dumps(
                    {"model_type": model_type, "model_params": model_params, "features": features},
                    sort_keys=True,
                )
                if key not in seen_configs:
                    combinations.append((key, model_params, features))
                    seen_configs.add(key)

    out_csv = os.path.join(
        optimization.GRF_RESULTS_DIR,
        f"grf_test/{model_type}_lst_bisquare_gridsearch.csv",
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    settings = {
        "folds": folds,
        "time_stride": time_stride,
        "seed": optimization.SEED,
        "model_type": model_type,
        "parameter_grid": grid_values,
        "default_model": default_model_params(model_type),
        "base_features": base_features,
        "lst_bisquare_features": LST_BISQUARE_FEATURES,
        "climatology_score_threshold": CLIMATOLOGY_SCORE_THRESHOLD,
        "lst_correlation_threshold": "-inf",
        "elevation_threshold": "inf",
    }
    df = optimization.get_climatologically_valid_data(
        climatology_score_threshold=CLIMATOLOGY_SCORE_THRESHOLD,
        lst_correlation_threshold=-np.inf,
        elevation_threshold=np.inf,
    )
    missing_features = sorted(set(LST_BISQUARE_FEATURES) - set(df.columns))
    if missing_features:
        raise ValueError(
            f"Missing bisquare LST columns: {missing_features}. "
            "Rebuild the interpolated data cache with the new variables."
        )
    rfd = optimization.prepare_data(df, time_stride)
    in_ids, test_folds = optimization.split_in_basin(
        rfd, folds, optimization.SEED
    )
    settings["test_folds"] = [
        [str(sid) for sid in fold] for fold in test_folds
    ]
    settings["station_ids"] = sorted(
        str(sid) for sid in rfd.index.get_level_values("station_id").unique()
    )
    settings_key = json.dumps(settings, sort_keys=True)

    results = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
    if len(results):
        if "settings_key" not in results or "config_key" not in results:
            raise ValueError(f"Existing results in {out_csv} cannot be resumed safely.")
        if not results["settings_key"].eq(settings_key).all():
            raise ValueError(
                f"Existing results in {out_csv} use different settings; "
                "move them before starting a new search."
            )
    done = set(results["config_key"]) if len(results) else set()
    print(
        f"In-basin stations: {len(in_ids)}, folds: {len(test_folds)}, "
        f"parameter combinations: {len(combinations)}, observations: {len(rfd):,}",
        flush=True,
    )
    with Parallel(n_jobs=N_JOBS_MODELS, backend="threading") as parallel:
        for index, (key, model_params, features) in enumerate(combinations, start=1):
            if key in done:
                print(f"Skipping completed combination {index}/{len(combinations)}.")
                continue
            start = time.perf_counter()
            print(
                f"\n=== Grid combination {index}/{len(combinations)} ===\n"
                f"features={features}\nmodel_params={model_params}",
                flush=True,
            )
            metrics = optimization.evaluate_metrics(
                rfd, test_folds, model_type, model_params, parallel, features=features
            )
            row = optimization.flat_result_row(
                model_type, model_params, metrics, settings_key
            )
            row["features"] = json.dumps(features)
            row["config_key"] = key
            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
            results.to_csv(out_csv, index=False)
            done.add(key)
            print(
                f"Completed RMSE={metrics['rmse']:.4f} "
                f"({time.perf_counter() - start:.1f}s)",
                flush=True,
            )

    if results.empty:
        raise ValueError("The parameter grid did not produce any configurations.")
    best_row = results.loc[results["rmse"].idxmin()]
    print(f"\nBest RMSE: {best_row['rmse']:.4f}")
    print(f"Best features: {best_row['features']}")
    print(f"Results CSV: {out_csv}")
    return results

#%%
if __name__ == "__main__":
    run_grid_search(model_type="rf")

#%%

def load_grid_search_results(model_type="rf"):
    """Load the results of a previous grid search."""
    out_csv = os.path.join(
        optimization.GRF_RESULTS_DIR,
        f"grf_test/{model_type}_lst_bisquare_gridsearch.csv",
    )
    if not os.path.exists(out_csv):
        raise FileNotFoundError(f"No grid search results found at {out_csv}.")
    return pd.read_csv(out_csv)

