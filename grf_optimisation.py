"""Bayesian optimisation of the GAM and/or geographically weighted tree model.

Examples:
    python grf_test.py rf --tune both
    python grf_test.py xgb --tune gam

The reported gam_params and model_params can be passed directly to
grf_fit.fit_evaluate_grf. GAM smoothing penalties are searched on a log10 scale.
Results for this pipeline are kept separate from the older tree-only searches.
Use --tune gam or --tune tree to keep the other stage at its fitting defaults.
Each fold holds out one in-basin station and trains on all other stations.
Defaults are 10 folds, 25 initial points and 100 optimisation iterations.
"""
import argparse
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
    fit_model, predict_tmax,
)

# Minimal fixed settings
N_FOLDS = 10
TIME_STRIDE = 1
SEED = 0
INIT_POINTS = 25
N_ITER = 100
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
    "log10_seasonal_lam": (-2, 3),
    "log10_lapse_lam": (-2, 3),
    "log10_station_lam": (-2, 3),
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


def evaluate_metrics(rfd, test_ids, model_type, gam_params, model_params, parallel):
    station_level = rfd.index.get_level_values("station_id")

    obs_all, pred_all, fold_rmse = [], [], []
    n_folds = len(test_ids)
    for fold_i, sid in enumerate(test_ids, start=1):
        fold_start = time.perf_counter()
        print(f"  fold {fold_i}/{n_folds} station={sid} starting", flush=True)
        is_test = station_level == sid
        test = rfd[is_test]
        train = rfd[~is_test]

        train, gam, ref_elev = fit_gam_and_calculate_residuals(train, gam_params)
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


def normalize_params(raw, model_type):
    model_params = default_model_params(model_type)
    gam_params = DEFAULT_GAM_PARAMS.copy()
    integer_params = {"band_width", "n_estimators", "min_samples_leaf",
                      "max_depth", "min_samples_split", "n_splines"}
    for name, value in raw.items():
        if name.startswith("log10_"):
            gam_params[name.removeprefix("log10_")] = 10.0 ** float(value)
        elif name == "n_splines":
            gam_params[name] = int(round(value))
        elif name == "band_width":
            model_params[name] = int(round(value))
        else:
            model_params["model_hyperparameters"][name] = (
                int(round(value)) if name in integer_params else float(value)
            )
    return gam_params, model_params


def config_key(model_type, gam_params, model_params):
    return json.dumps(
        {"model_type": model_type, "gam_params": gam_params, "model_params": model_params},
        sort_keys=True,
    )


def flat_result_row(model_type, gam_params, model_params, metrics, settings_key):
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
        "config_key": config_key(model_type, gam_params, model_params),
        "settings_key": settings_key,
    }
    row.update(model_params["model_hyperparameters"])
    row.update(gam_params)
    return row


def optimizer_params_from_row(row, pbounds):
    return {
        name: (float(np.log10(row[name.removeprefix("log10_")]))
               if name.startswith("log10_") else float(row[name]))
        for name in pbounds
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_type", choices=("rf", "xgb"), nargs="?", default="rf")
    parser.add_argument("--tune", choices=("both", "gam", "tree"), default="both")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--time-stride", type=int, default=TIME_STRIDE)
    parser.add_argument("--init-points", type=int, default=INIT_POINTS)
    parser.add_argument("--n-iter", type=int, default=N_ITER)
    args = parser.parse_args(argv)
    if args.folds < 1 or args.time_stride < 1 or args.init_points < 0 or args.n_iter < 0:
        parser.error("folds and time-stride must be positive; iteration counts must be non-negative")

    pbounds = {}
    if args.tune in ("both", "tree"):
        pbounds.update(RF_PBOUNDS if args.model_type == "rf" else XGB_PBOUNDS)
    if args.tune in ("both", "gam"):
        pbounds.update(GAM_PBOUNDS)
    out_csv = os.path.join(GRF_RESULTS_DIR, f"grf_test/gam_pipeline_{args.model_type}_{args.tune}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    settings = {
        "folds": args.folds, "time_stride": args.time_stride, "seed": SEED,
        "model_type": args.model_type, "tune": args.tune, "pbounds": pbounds,
        "default_gam": DEFAULT_GAM_PARAMS,
        "default_model": default_model_params(args.model_type),
        "climatology_score_threshold": CLIMATOLOGY_SCORE_THRESHOLD,
        "lst_correlation_threshold": "-inf", "elevation_threshold": "inf",
    }

    df = get_climatologically_valid_data(
        climatology_score_threshold=CLIMATOLOGY_SCORE_THRESHOLD,
        lst_correlation_threshold=-np.inf,
        elevation_threshold=np.inf,
    )
    rfd = prepare_data(df, args.time_stride)
    in_ids, test_ids = split_in_basin(rfd, args.folds, SEED)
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
        total_eval_budget = args.init_points + args.n_iter

        def objective(**suggested):
            nonlocal results, eval_counter
            gam_params, model_params = normalize_params(suggested, args.model_type)
            key = config_key(args.model_type, gam_params, model_params)

            if key in done:
                print("Skipping already-computed config.", flush=True)
                return -rmse_by_key[key]

            eval_counter += 1
            eval_start = time.perf_counter()
            print(
                f"\n=== Evaluation {eval_counter} (budget {total_eval_budget}) ===",
                flush=True,
            )
            print(f"gam_params={gam_params} model_params={model_params}", flush=True)

            metrics = evaluate_metrics(rfd, test_ids, args.model_type, gam_params, model_params, parallel)
            row = flat_result_row(args.model_type, gam_params, model_params, metrics, settings_key)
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
            parser.error("at least one initial point or iteration is required for a new search")
        optimizer.maximize(init_points=args.init_points, n_iter=args.n_iter)

    best = optimizer.max
    gam_params, model_params = normalize_params(best["params"], args.model_type)
    print("\nBest parameters:")
    print(f"gam_params={gam_params}")
    print(f"model_params={model_params}")
    print(f"Best RMSE: {-best['target']:.4f}")
    print(f"Results CSV: {out_csv}")

#%%
if __name__ == "__main__":
    main()