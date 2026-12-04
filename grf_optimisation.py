"""Bayesian optimisation of the elevation-aware geographically weighted tree model."""
#%%
import json
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from bayes_opt import BayesianOptimization
from sklearn.utils.parallel import Parallel

from constants import GRF_RESULTS_DIR, CLIMATOLOGY_SCORE_THRESHOLD
from grf_data import get_climatologically_valid_data
from grf_fit import (
    AMAZON_BASIN, az_crs, N_JOBS_MODELS, RF_FEATURES,
    add_aux_time_features, default_model_params, fit_baseline_and_calculate_residuals,
    fit_model, predict_tmax,
)
import matplotlib.pyplot as plt


# Minimal fixed settings
N_FOLDS = 10
TIME_STRIDE = 1
SEED = 0
INIT_POINTS = 25
N_ITER = 500
RF_PBOUNDS = {
    "band_width": (10, 80),
    "n_estimators": (10, 80),
    "min_samples_leaf": (2, 40),
    "max_depth": (10, 60),
    "max_features": (0.1, 1.0),
    "min_samples_split": (2, 20),
}

XGB_PBOUNDS = {
    "band_width": (10, 80),
    "n_estimators": (100, 600),
    "max_depth": (3, 14),
    "learning_rate": (0.01, 0.5),
    "subsample": (0.2, 1.0),
    "colsample_bytree": (0.2, 1.0),
}

ELEVATION_ALPHA_PBOUNDS = {"elevation_alpha": (0.0, 10000)}


def prepare_data(df, time_stride):
    rfd = df.copy()
    rfd = rfd.dropna()
    rfd = gpd.GeoDataFrame(
        rfd,
        geometry=gpd.points_from_xy(rfd["easting"], rfd["northing"]),
        crs=az_crs,
    )
    rfd = rfd.reset_index().set_index(["station_id", "datetime"])
    rfd = add_aux_time_features(rfd)

    if time_stride > 1:
        dates = rfd.index.get_level_values("datetime")
        keep = ((dates - dates.min()).days % time_stride) == 0
        rfd = rfd[keep]
    return rfd


def split_in_basin(rfd, n_folds, seed):
    basin_geom = AMAZON_BASIN.geometry.iloc[0]
    station_geom = rfd.groupby("station_id")["geometry"].first()
    in_ids = station_geom.index[station_geom.geometry.within(basin_geom)]

    if n_folds < 1:
        raise ValueError("At least one fold is required.")
    if len(in_ids) < n_folds:
        raise ValueError(
            f"Cannot create {n_folds} station folds from {len(in_ids)} in-basin stations."
        )
    if rfd.index.get_level_values("station_id").nunique() < 2:
        raise ValueError("At least two stations are required for cross-validation.")

    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(np.asarray(in_ids))
    test_folds = np.array_split(shuffled_ids, n_folds)
    if max(map(len, test_folds)) >= rfd.index.get_level_values("station_id").nunique():
        raise ValueError("Each fold must leave at least one station in the training data.")
    return in_ids, test_folds


def evaluate_metrics(rfd, test_folds, model_type, model_params, parallel, features=None):
    if features is None:
        features = RF_FEATURES
    station_level = rfd.index.get_level_values("station_id")

    obs_all, pred_all, fold_rmse = [], [], []
    n_folds = len(test_folds)
    for fold_i, fold_ids in enumerate(test_folds, start=1):
        fold_start = time.perf_counter()
        fold_ids = np.asarray(fold_ids)
        print(
            f"  fold {fold_i}/{n_folds} stations={list(fold_ids)} starting",
            flush=True,
        )
        is_test = station_level.isin(fold_ids)
        test = rfd[is_test]
        train = rfd[~is_test]
        if test.empty or train.empty:
            raise ValueError("Every CV fold must have non-empty training and test data.")

        train, baseline, ref_elev = fit_baseline_and_calculate_residuals(train)
        model = fit_model(
            train, features=features, model_type=model_type, parallel=parallel,
            **model_params,
        )
        predictions = predict_tmax(
            test, model, baseline, ref_elev, features=features, parallel=parallel
        )
        obs = predictions["obs"].to_numpy(dtype=float)
        pred = predictions["pred"].to_numpy(dtype=float)

        obs_all.append(obs)
        pred_all.append(pred)
        this_fold_rmse = np.sqrt(np.mean((pred - obs) ** 2))
        fold_rmse.append(this_fold_rmse)
        fold_secs = time.perf_counter() - fold_start
        running_mean = float(np.mean(fold_rmse))
        print(
            f"  fold {fold_i}/{n_folds} done rmse={this_fold_rmse:.4f} "
            f"running_mean={running_mean:.4f} time={fold_secs:.1f}s",
            flush=True,
        )

    obs = np.concatenate(obs_all)
    pred = np.concatenate(pred_all)
    err = pred - obs
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1 - np.sum(err ** 2) / np.sum((obs - obs.mean()) ** 2)),
        "mean_fold_rmse": float(np.mean(fold_rmse)),
        "worst_fold_rmse": float(np.max(fold_rmse)),
        "n_test_obs": int(len(obs)),
    }


def normalize_params(raw, model_type):
    model_params = default_model_params(model_type)
    integer_params = {"band_width", "n_estimators", "min_samples_leaf",
                      "max_depth", "min_samples_split"}
    for name, value in raw.items():
        if name == "band_width":
            model_params[name] = int(round(value))
        elif name == "elevation_alpha":
            model_params[name] = float(value)
        else:
            model_params["model_hyperparameters"][name] = (
                int(round(value)) if name in integer_params else float(value)
            )
    return model_params


def config_key(model_type, model_params):
    return json.dumps(
        {"model_type": model_type, "model_params": model_params},
        sort_keys=True,
    )


def flat_result_row(model_type, model_params, metrics, settings_key):
    row = {
        "model_type": model_type,
        "band_width": model_params["band_width"],
        "elevation_alpha": model_params["elevation_alpha"],
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "bias": metrics["bias"],
        "r2": metrics["r2"],
        "mean_fold_rmse": metrics["mean_fold_rmse"],
        "worst_fold_rmse": metrics["worst_fold_rmse"],
        "n_test_obs": metrics["n_test_obs"],
        "config_key": config_key(model_type, model_params),
        "settings_key": settings_key,
    }
    row.update(model_params["model_hyperparameters"])
    return row


def optimizer_params_from_row(row, pbounds):
    return {
        name: (float(np.log10(row[name.removeprefix("log10_")]))
               if name.startswith("log10_") else float(row[name]))
        for name in pbounds
    }


def comparable_settings(settings_key):
    settings = json.loads(settings_key)
    defaults = settings["default_model"]
    for name in settings["pbounds"]:
        if name in ("band_width", "elevation_alpha"):
            defaults.pop(name, None)
        else:
            defaults["model_hyperparameters"].pop(name, None)
    return settings


def run_optimization(
    model_type="rf",
    folds=N_FOLDS,
    time_stride=TIME_STRIDE,
    init_points=INIT_POINTS,
    n_iter=N_ITER,
):
    if model_type not in ("rf", "xgb"):
        raise ValueError("model_type must be 'rf' or 'xgb'.")
    if folds < 1 or time_stride < 1 or init_points < 0 or n_iter < 0:
        raise ValueError(
            "folds and time_stride must be positive; iteration counts must be non-negative."
        )

    pbounds = dict(RF_PBOUNDS if model_type == "rf" else XGB_PBOUNDS)
    pbounds.update(ELEVATION_ALPHA_PBOUNDS)
    out_csv = os.path.join(
        GRF_RESULTS_DIR, f"grf_test/all_cc_{model_type}_tree.csv"
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    settings = {
        "folds": folds, "time_stride": time_stride, "seed": SEED,
        "model_type": model_type, "pbounds": pbounds,
        "default_model": default_model_params(model_type),
        "climatology_score_threshold": CLIMATOLOGY_SCORE_THRESHOLD,
        "lst_correlation_threshold": "-inf", "elevation_threshold": "inf",
    }
    df = get_climatologically_valid_data(
        climatology_score_threshold=CLIMATOLOGY_SCORE_THRESHOLD,
        lst_correlation_threshold=-np.inf,
        elevation_threshold=np.inf,
    )
    rfd = prepare_data(df, time_stride)
    in_ids, test_folds = split_in_basin(rfd, folds, SEED)
    settings["test_folds"] = [[str(sid) for sid in fold] for fold in test_folds]
    settings["station_ids"] = sorted(str(sid) for sid in rfd.index.get_level_values("station_id").unique())
    settings_key = json.dumps(settings, sort_keys=True)

    print(
        f"In-basin stations: {len(in_ids)}, folds: {len(test_folds)}, obs: {len(rfd):,}",
        flush=True,
    )

    results = pd.DataFrame()
    if os.path.exists(out_csv):
        results = pd.read_csv(out_csv)
    if len(results):
        if "settings_key" not in results:
            raise ValueError(f"Existing results in {out_csv} have no settings_key; cannot resume safely.")
        expected = comparable_settings(settings_key)
        for saved_key in results["settings_key"].unique():
            try:
                saved = comparable_settings(saved_key)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid settings_key in {out_csv}; cannot resume safely.") from exc
            if saved != expected:
                differing = sorted(k for k in saved.keys() | expected.keys() if saved.get(k) != expected.get(k))
                raise ValueError(
                    f"Existing results in {out_csv} use different settings "
                    f"({', '.join(differing)}); move them before starting a new search."
                )

    done = set(results["config_key"]) if len(results) else set()
    rmse_by_key = {row["config_key"]: float(row["rmse"]) for _, row in results.iterrows()} if len(results) else {}

    with Parallel(n_jobs=N_JOBS_MODELS, backend="threading") as parallel:

        eval_counter = len(done)
        total_eval_budget = init_points + n_iter

        def objective(**suggested):
            nonlocal results, eval_counter
            model_params = normalize_params(suggested, model_type)
            key = config_key(model_type, model_params)

            if key in done:
                print("Skipping already-computed config.", flush=True)
                return -rmse_by_key[key]

            eval_counter += 1
            eval_start = time.perf_counter()
            print(
                f"\n=== Evaluation {eval_counter} (budget {total_eval_budget}) ===",
                flush=True,
            )
            print(f"model_params={model_params}", flush=True)

            metrics = evaluate_metrics(
                rfd, test_folds, model_type, model_params, parallel,
            )
            row = flat_result_row(
                model_type, model_params, metrics, settings_key
            )
            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
            results.to_csv(out_csv, index=False)

            done.add(key)
            rmse_by_key[key] = metrics["rmse"]
            eval_secs = time.perf_counter() - eval_start
            print(
                "evaluation complete "
                f"rmse={metrics['rmse']:.4f} "
                f"mae={metrics['mae']:.4f} "
                f"bias={metrics['bias']:.4f} "
                f"r2={metrics['r2']:.4f} "
                f"mean_fold_rmse={metrics['mean_fold_rmse']:.4f} "
                f"worst_fold_rmse={metrics['worst_fold_rmse']:.4f} "
                f"n_test_obs={metrics['n_test_obs']} "
                f"time={eval_secs:.1f}s",
                flush=True,
            )
            return -metrics["rmse"]

        optimizer = BayesianOptimization(
            f=objective,
            pbounds=pbounds,
            random_state=SEED + len(results),
            verbose=0,
            allow_duplicate_points=True,
        )

        if len(results):
            for _, row in results.iterrows():
                optimizer.register(
                    params=optimizer_params_from_row(row, pbounds),
                    target=-float(row["rmse"]),
                )

        print(
            f"Loaded {len(done)} completed runs from CSV. "
            f"New evaluation budget: {total_eval_budget}",
            flush=True,
        )
        if not len(results) and total_eval_budget == 0:
            raise ValueError("at least one initial point or iteration is required for a new search.")
        optimizer.maximize(init_points=init_points, n_iter=n_iter)

    best = optimizer.max
    model_params = normalize_params(best["params"], model_type)
    print("\nBest parameters:")
    print(f"model_params={model_params}")
    print(f"Best RMSE: {-best['target']:.4f}")
    print(f"Results CSV: {out_csv}")


#%%


if __name__ == "__main__":
    run_optimization(model_type="xgb")


#%%


def load_results(model_type):
    out_csv = os.path.join(GRF_RESULTS_DIR, f"grf_test/lst_bisq_{model_type}_tree.csv")
    return pd.read_csv(out_csv)

PARAMS = {
    'rf': ['band_width', 'elevation_alpha', 'n_estimators', 'min_samples_leaf',
           'max_depth', 'max_features', 'min_samples_split'],
    'xgb': ['band_width', 'elevation_alpha', 'n_estimators', 'max_depth',
            'learning_rate', 'subsample', 'colsample_bytree'],
}


def comp_plot(metric, param, metrics, params):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(params[param], metrics[metric])
    ax.set_xlabel(param)
    ax.set_ylabel(metric)


def visualize_results(model_type="xgb"):
    df = load_results(model_type)
    model_params = PARAMS[model_type]
    metrics = df[['rmse', 'mae', 'bias', 'r2', 'mean_fold_rmse', 'worst_fold_rmse', 'n_test_obs']]
    params = df[model_params].copy()

    print(params.corrwith(metrics['rmse']).sort_values(ascending=False))
    comp_plot(metric='rmse', param='band_width', metrics=metrics, params=params)



def print_best_results(df):
    best_row = df.loc[df['rmse'].idxmin()]
    print("Best results:")
    print(f"Model type: {best_row['model_type']}")
    print(f"RMSE: {best_row['rmse']:.4f}")
    print(f"MAE: {best_row['mae']:.4f}")
    print(f"Bias: {best_row['bias']:.4f}")
    print(f"R2: {best_row['r2']:.4f}")
    print(f"Mean fold RMSE: {best_row['mean_fold_rmse']:.4f}")
    print(f"Worst fold RMSE: {best_row['worst_fold_rmse']:.4f}")
    print(f"Number of test observations: {int(best_row['n_test_obs'])}")

    # print the best hyperparameters
    model_params = {k: best_row[k] for k in PARAMS[best_row['model_type']]}
    # pretty print the model parameters
    for k, v in model_params.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    df = load_results('rf')
    print_best_results(df)

    print("\nTop 20 results:")
    top_20 = df.nsmallest(30, 'rmse')
    for i, row in top_20.iterrows():
        print(f"Rank {i+1}: RMSE={row['rmse']:.4f}, Model type={row['model_type']}, Params={ {k: row[k] for k in PARAMS[row['model_type']]} }")

# def binned_plot(df, metric, param, bins=10):
#     fig, ax = plt.subplots(figsize=(5, 5))
#     df['bin'] = pd.cut(df[param], bins=bins)
#     binned = df.groupby('bin')[metric].mean()
#     bin_std = df.groupby('bin')[metric].std()
#     binned.plot(ax=ax, yerr=bin_std, capsize=4,
#                 title=f'Binned {metric} vs {param} (bins={bins})')
#     binned.plot(ax=ax)
#     ax.set_xlabel(param)
#     ax.set_ylabel(metric)

# binned_plot(df, metric='rmse', param='elevation_alpha', bins=10)
