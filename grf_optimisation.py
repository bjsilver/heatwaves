"""Bayesian optimisation of the baseline and geographically weighted tree model.
The reported baseline_type, gam_params and model_params can be passed to
grf_fit.fit_evaluate_grf. GAM smoothing penalties are searched on a log10 scale.
Results for this pipeline are kept separate from the older tree-only searches.
Set ``tune`` to ``"gam"`` or ``"tree"`` to keep the other stage at its
fitting defaults. The linear baseline has no parameters to tune, so
``tune="both"`` tunes only the tree and ``tune="gam"`` is invalid.
Each fold holds out one in-basin station and trains on all other stations.
Defaults are 10 folds, 25 initial points and 100 optimisation iterations.
"""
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
    AMAZON_BASIN, az_crs, N_JOBS_MODELS, DEFAULT_GAM_PARAMS,
    add_aux_time_features, default_model_params, fit_gam_and_calculate_residuals,
    fit_baseline_and_calculate_residuals,
    fit_model, predict_tmax,
)
import matplotlib.pyplot as plt


# Minimal fixed settings
N_FOLDS = 10
TIME_STRIDE = 1
SEED = 0
INIT_POINTS = 25
N_ITER = 400
RF_PBOUNDS = {
    "band_width": (10, 80),
    "n_estimators": (20, 60),
    "min_samples_leaf": (2, 40),
    "max_depth": (5, 30),
    "max_features": (0.3, 1.0),
    "min_samples_split": (2, 40),
}

XGB_PBOUNDS = {
    "band_width": (10, 80),
    "n_estimators": (100, 600),
    "max_depth": (3, 12),
    "learning_rate": (0.01, 0.3),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
}

GAM_PBOUNDS = {
    "n_splines": (6, 24),
    "log10_seasonal_lam": (-5, 3),
    "log10_lapse_lam": (-2, 3),
    "log10_station_lam": (-2, 7),
}


def prepare_data(df, time_stride):
    rfd = df.copy()
    rfd = rfd.dropna(subset=["tmax", "LST", "elevation", "easting", "northing"])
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

    rng = np.random.default_rng(seed)
    n_folds = min(n_folds, len(in_ids))
    if n_folds < 1:
        raise ValueError("At least one in-basin station and one fold are required.")
    if rfd.index.get_level_values("station_id").nunique() < 2:
        raise ValueError("At least two stations are required for cross-validation.")
    test_ids = rng.choice(np.asarray(in_ids), size=n_folds, replace=False)
    return in_ids, test_ids


def evaluate_metrics(rfd, test_ids, model_type, gam_params, model_params, parallel,
                     baseline_type="gam"):
    station_level = rfd.index.get_level_values("station_id")

    obs_all, pred_all, fold_rmse = [], [], []
    n_folds = len(test_ids)
    for fold_i, sid in enumerate(test_ids, start=1):
        fold_start = time.perf_counter()
        print(f"  fold {fold_i}/{n_folds} station={sid} starting", flush=True)
        is_test = station_level == sid
        test = rfd[is_test]
        train = rfd[~is_test]

        if baseline_type == "gam":
            train, gam, ref_elev = fit_gam_and_calculate_residuals(train, gam_params)
        else:
            train, gam, ref_elev = fit_baseline_and_calculate_residuals(
                train, baseline_type=baseline_type, gam_params=gam_params
            )
        model = fit_model(train, model_type=model_type, parallel=parallel, **model_params)
        predictions = predict_tmax(test, model, gam, ref_elev, parallel=parallel)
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


def normalize_params(raw, model_type, baseline_type="gam"):
    model_params = default_model_params(model_type)
    if baseline_type not in ("gam", "linear"):
        raise ValueError(f"Unknown baseline_type: {baseline_type!r}")
    gam_params = DEFAULT_GAM_PARAMS.copy() if baseline_type == "gam" else None
    integer_params = {"band_width", "n_estimators", "min_samples_leaf",
                      "max_depth", "min_samples_split", "n_splines"}
    for name, value in raw.items():
        if name.startswith("log10_"):
            if gam_params is None:
                raise ValueError("GAM parameters cannot be used with the linear baseline.")
            gam_params[name.removeprefix("log10_")] = 10.0 ** float(value)
        elif name == "n_splines":
            if gam_params is None:
                raise ValueError("GAM parameters cannot be used with the linear baseline.")
            gam_params[name] = int(round(value))
        elif name == "band_width":
            model_params[name] = int(round(value))
        else:
            model_params["model_hyperparameters"][name] = (
                int(round(value)) if name in integer_params else float(value)
            )
    return gam_params, model_params


def config_key(model_type, gam_params, model_params, baseline_type="gam"):
    config = {"model_type": model_type, "gam_params": gam_params, "model_params": model_params}
    if baseline_type != "gam":
        config["baseline_type"] = baseline_type
    return json.dumps(config, sort_keys=True)


def flat_result_row(model_type, gam_params, model_params, metrics, settings_key,
                    baseline_type="gam"):
    row = {
        "model_type": model_type,
        "band_width": model_params["band_width"],
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "bias": metrics["bias"],
        "r2": metrics["r2"],
        "mean_fold_rmse": metrics["mean_fold_rmse"],
        "worst_fold_rmse": metrics["worst_fold_rmse"],
        "n_test_obs": metrics["n_test_obs"],
        "config_key": config_key(model_type, gam_params, model_params, baseline_type),
        "settings_key": settings_key,
    }
    row.update(model_params["model_hyperparameters"])
    if gam_params is not None:
        row.update(gam_params)
    if baseline_type != "gam":
        row["baseline_type"] = baseline_type
    return row


def optimizer_params_from_row(row, pbounds):
    return {
        name: (float(np.log10(row[name.removeprefix("log10_")]))
               if name.startswith("log10_") else float(row[name]))
        for name in pbounds
    }


def run_optimization(
    model_type="rf",
    tune="both",
    folds=N_FOLDS,
    time_stride=TIME_STRIDE,
    init_points=INIT_POINTS,
    n_iter=N_ITER,
    baseline_type="gam",
):
    if model_type not in ("rf", "xgb"):
        raise ValueError("model_type must be 'rf' or 'xgb'.")
    if tune not in ("both", "gam", "tree"):
        raise ValueError("tune must be 'both', 'gam', or 'tree'.")
    if baseline_type not in ("gam", "linear"):
        raise ValueError("baseline_type must be 'gam' or 'linear'.")
    if baseline_type == "linear" and tune == "gam":
        raise ValueError("The linear baseline has no GAM parameters to tune; use 'tree' or 'both'.")
    if folds < 1 or time_stride < 1 or init_points < 0 or n_iter < 0:
        raise ValueError(
            "folds and time_stride must be positive; iteration counts must be non-negative."
        )

    pbounds = {}
    if tune in ("both", "tree"):
        pbounds.update(RF_PBOUNDS if model_type == "rf" else XGB_PBOUNDS)
    if baseline_type == "gam" and tune in ("both", "gam"):
        pbounds.update(GAM_PBOUNDS)
    out_csv = os.path.join(
        GRF_RESULTS_DIR, f"grf_test/{baseline_type}_pipeline_{model_type}_{tune}.csv"
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    settings = {
        "folds": folds, "time_stride": time_stride, "seed": SEED,
        "model_type": model_type, "tune": tune, "pbounds": pbounds,
        "default_gam": DEFAULT_GAM_PARAMS if baseline_type == "gam" else None,
        "default_model": default_model_params(model_type),
        "climatology_score_threshold": CLIMATOLOGY_SCORE_THRESHOLD,
        "lst_correlation_threshold": "-inf", "elevation_threshold": "inf",
    }
    if baseline_type != "gam":
        settings["baseline_type"] = baseline_type

    df = get_climatologically_valid_data(
        climatology_score_threshold=CLIMATOLOGY_SCORE_THRESHOLD,
        lst_correlation_threshold=-np.inf,
        elevation_threshold=np.inf,
    )
    rfd = prepare_data(df, time_stride)
    in_ids, test_ids = split_in_basin(rfd, folds, SEED)
    settings["test_ids"] = [str(sid) for sid in test_ids]
    settings["station_ids"] = sorted(str(sid) for sid in rfd.index.get_level_values("station_id").unique())
    settings_key = json.dumps(settings, sort_keys=True)

    print(
        f"In-basin stations: {len(in_ids)}, held-out stations: {len(test_ids)}, obs: {len(rfd):,}",
        flush=True,
    )

    results = pd.DataFrame()
    if os.path.exists(out_csv):
        results = pd.read_csv(out_csv)
    if len(results) and ("settings_key" not in results or not (results["settings_key"] == settings_key).all()):
        raise ValueError(f"Existing results in {out_csv} use different settings; move them before starting a new search.")

    done = set(results["config_key"]) if len(results) else set()
    rmse_by_key = {row["config_key"]: float(row["rmse"]) for _, row in results.iterrows()} if len(results) else {}

    with Parallel(n_jobs=N_JOBS_MODELS, backend="threading") as parallel:

        eval_counter = len(done)
        total_eval_budget = init_points + n_iter

        def objective(**suggested):
            nonlocal results, eval_counter
            gam_params, model_params = normalize_params(suggested, model_type, baseline_type)
            key = config_key(model_type, gam_params, model_params, baseline_type)

            if key in done:
                print("Skipping already-computed config.", flush=True)
                return -rmse_by_key[key]

            eval_counter += 1
            eval_start = time.perf_counter()
            print(
                f"\n=== Evaluation {eval_counter} (budget {total_eval_budget}) ===",
                flush=True,
            )
            print(f"baseline_type={baseline_type} gam_params={gam_params} model_params={model_params}", flush=True)

            metrics = evaluate_metrics(
                rfd, test_ids, model_type, gam_params, model_params, parallel,
                baseline_type=baseline_type,
            )
            row = flat_result_row(
                model_type, gam_params, model_params, metrics, settings_key, baseline_type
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
    gam_params, model_params = normalize_params(best["params"], model_type, baseline_type)
    print("\nBest parameters:")
    print(f"baseline_type={baseline_type}")
    print(f"gam_params={gam_params}")
    print(f"model_params={model_params}")
    print(f"Best RMSE: {-best['target']:.4f}")
    print(f"Results CSV: {out_csv}")


    # run_optimization(model_type="xgb", baseline_type="linear")
#%%
if __name__ == "__main__":
    run_optimization(model_type="xgb", baseline_type="linear")

#%% visualise results
def load_results(model_type, tune, baseline_type="gam"):
    out_csv = os.path.join(GRF_RESULTS_DIR, f"grf_test/{baseline_type}_pipeline_{model_type}_{tune}.csv")
    return pd.read_csv(out_csv)

PARAMS = {'rf':{'params':['band_width', 'n_estimators', 'min_samples_leaf', 'max_depth', 'max_features', 'min_samples_split'], 
                'log_params':['log10_seasonal_lam', 'log10_lapse_lam', 'log10_station_lam']},
          'xgb':{'params':['band_width', 'n_estimators', 'max_depth', 'learning_rate', 'subsample', 'colsample_bytree'], 
                 'log_params':['log10_seasonal_lam', 'log10_lapse_lam', 'log10_station_lam']}}


def comp_plot(metric, param, metrics, params):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(params[param], metrics[metric])
    ax.set_xlabel(param)
    ax.set_ylabel(metric)


def visualize_results(model_type="xgb", tune="both", baseline_type="gam"):
    df = load_results(model_type, tune, baseline_type)
    model_params = PARAMS[model_type]['params']
    metrics = df[['rmse', 'mae', 'bias', 'r2', 'mean_fold_rmse', 'worst_fold_rmse', 'n_test_obs']]
    params = df[model_params].copy()
    if baseline_type == "gam":
        for log_param in PARAMS[model_type]['log_params']:
            params[log_param] = np.log10(df[log_param.replace('log10_', '')])

    print(params.corrwith(metrics['rmse']).sort_values(ascending=False))
    comp_plot(metric='rmse', param='band_width', metrics=metrics, params=params)

    print_best_results(df)

def print_best_results(df):
    best_row = df.loc[df['rmse'].idxmin()]
    print("Best results:")
    print(f"Model type: {best_row['model_type']}")
    print(f"Baseline type: {best_row.get('baseline_type', 'gam')}")
    print(f"RMSE: {best_row['rmse']:.4f}")
    print(f"MAE: {best_row['mae']:.4f}")
    print(f"Bias: {best_row['bias']:.4f}")
    print(f"R2: {best_row['r2']:.4f}")
    print(f"Mean fold RMSE: {best_row['mean_fold_rmse']:.4f}")
    print(f"Worst fold RMSE: {best_row['worst_fold_rmse']:.4f}")
    print(f"Number of test observations: {int(best_row['n_test_obs'])}")

    # print the best hyperparameters
    model_params = {k: best_row[k] for k in PARAMS[best_row['model_type']]['params']}
    if best_row.get('baseline_type', 'gam') == 'gam':
        gam_params = {k: best_row[k] for k in PARAMS[best_row['model_type']]['log_params']}
        print(f"GAM parameters: {gam_params}")
    # pretty print the model parameters
    for k, v in model_params.items():
        print(f"{k}: {v}")

df = load_results(model_type="xgb", tune="both", baseline_type="linear")
print_best_results(df)