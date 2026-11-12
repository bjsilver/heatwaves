import geopandas as gpd
import numpy as np
import pandas as pd
import pickle
import pytest
from shapely.geometry import box
from sklearn.utils.parallel import Parallel

import grf_fit
import grf_optimisation
from pygrf_modified import PyGRFBuilder


@pytest.fixture
def station_data():
    rows = []
    dates = pd.date_range("2020-01-01", periods=24, freq="15D")
    for station in range(4):
        for date in dates:
            doy = date.dayofyear
            elevation = 100 + station * 75
            lst = 25 + np.sin(2 * np.pi * doy / 365) * 5 + station
            rows.append({
                "datetime": date, "station_id": f"s{station}", "doy": doy,
                "tmax": lst - elevation / 1000 + station * 0.2,
                "LST": lst, "elevation": elevation,
                "easting": station * 1000, "northing": station * 500,
            })
    return pd.DataFrame(rows).set_index("datetime")


@pytest.mark.parametrize("model_type", ["rf", "xgb"])
def test_real_pipeline_uses_training_stations_and_linear_baseline(monkeypatch, station_data, model_type):
    rfd = grf_optimisation.prepare_data(station_data, 1)
    model_params = {
        "band_width": 3,
        "elevation_alpha": 0.5,
        "model_hyperparameters": {"n_estimators": 3, "max_depth": 2},
    }
    if model_type == "xgb":
        model_params["model_hyperparameters"]["tree_method"] = "hist"
    monkeypatch.setattr(grf_fit, "N_JOBS_MODELS", 1)
    original_baseline_fit = grf_optimisation.fit_baseline_and_calculate_residuals
    original_model_fit = grf_optimisation.fit_model
    original_predict = grf_optimisation.predict_tmax
    seen = []

    def checked_baseline_fit(train):
        seen.append(set(train.index.get_level_values("station_id")))
        residuals, baseline, ref_elev = original_baseline_fit(train)
        expected = train["tmax"].to_numpy() - grf_fit.predict_baseline(
            baseline, train["elevation"], ref_elev
        )
        np.testing.assert_allclose(residuals["tmax_resid"], expected)
        return residuals, baseline, ref_elev

    def checked_model_fit(train, **kwargs):
        assert kwargs["model_type"] == model_type
        assert kwargs["band_width"] == model_params["band_width"]
        assert kwargs["elevation_alpha"] == model_params["elevation_alpha"]
        assert kwargs["model_hyperparameters"] == model_params["model_hyperparameters"]
        model = original_model_fit(train, **kwargs)
        assert model.elevation_alpha == model_params["elevation_alpha"]
        return model

    def checked_predict(test, model, baseline, ref_elev, parallel):
        predictions = original_predict(test, model, baseline, ref_elev, parallel)
        residual = model.predict(
            test[grf_fit.RF_FEATURES].values, test[["easting", "northing"]].values,
            elevations=test["elevation"].values,
            parallel=parallel,
        )
        baseline_pred = grf_fit.predict_baseline(baseline, test["elevation"], ref_elev)
        np.testing.assert_allclose(predictions["pred"], baseline_pred + np.asarray(residual).reshape(-1))
        return predictions

    monkeypatch.setattr(grf_optimisation, "fit_baseline_and_calculate_residuals", checked_baseline_fit)
    monkeypatch.setattr(grf_optimisation, "fit_model", checked_model_fit)
    monkeypatch.setattr(grf_optimisation, "predict_tmax", checked_predict)
    with Parallel(n_jobs=1, backend="threading") as parallel:
        metrics = grf_optimisation.evaluate_metrics(rfd, ["s0"], model_type, model_params, parallel)

    assert seen == [{"s1", "s2", "s3"}]
    assert metrics["n_test_obs"] == 24
    assert np.isfinite(metrics["rmse"])


@pytest.mark.parametrize("model_type", ["rf", "xgb"])
def test_normalized_params_and_csv_round_trip(model_type):
    bounds = dict(grf_optimisation.RF_PBOUNDS if model_type == "rf" else grf_optimisation.XGB_PBOUNDS)
    bounds.update(grf_optimisation.ELEVATION_ALPHA_PBOUNDS)
    raw = {name: (low + high) / 2 for name, (low, high) in bounds.items()}
    model_params = grf_optimisation.normalize_params(raw, model_type)
    if model_type == "rf":
        assert model_params["model_hyperparameters"]["min_samples_split"] == 21
    assert model_params["elevation_alpha"] == pytest.approx(1.0)
    metrics = dict.fromkeys(
        ["rmse", "mae", "bias", "r2", "mean_fold_rmse", "worst_fold_rmse", "n_test_obs"], 1
    )
    row = grf_optimisation.flat_result_row(model_type, model_params, metrics, "settings")
    restored = grf_optimisation.optimizer_params_from_row(row, bounds)
    assert grf_optimisation.normalize_params(restored, model_type) == model_params


def test_search_resume_and_matching_fold_split(monkeypatch, station_data, tmp_path):
    monkeypatch.setattr(grf_optimisation, "GRF_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(grf_optimisation, "N_JOBS_MODELS", 1)
    monkeypatch.setattr(grf_fit, "N_JOBS_MODELS", 1)
    monkeypatch.setattr(grf_optimisation, "get_climatologically_valid_data", lambda **kwargs: station_data)
    basin = gpd.GeoDataFrame(geometry=[box(-1, -1, 1500, 1000)], crs=grf_optimisation.az_crs)
    monkeypatch.setattr(grf_optimisation, "AMAZON_BASIN", basin)
    monkeypatch.setattr(grf_optimisation, "RF_PBOUNDS", {
        "band_width": (3, 4), "n_estimators": (2, 3), "max_depth": (2, 3),
    })

    rfd = grf_optimisation.prepare_data(station_data, 1)
    in_ids, test_ids = grf_optimisation.split_in_basin(rfd, 1, grf_optimisation.SEED)
    assert set(in_ids) == {"s0", "s1"}
    assert set(test_ids) <= set(in_ids)

    grf_optimisation.run_optimization(
        model_type="rf", folds=1, init_points=1, n_iter=1
    )
    path = tmp_path / "grf_test" / "linear_pipeline_rf_tree.csv"
    results = pd.read_csv(path)
    expected_count = 2
    assert len(results) == expected_count
    assert results.loc[0, "n_test_obs"] == 24
    assert 0 <= results.loc[0, "elevation_alpha"] <= 2

    grf_optimisation.run_optimization(model_type="rf", folds=1, init_points=0, n_iter=0)
    assert len(pd.read_csv(path)) == expected_count
    grf_optimisation.run_optimization(model_type="rf", folds=1, init_points=1, n_iter=0)
    assert len(pd.read_csv(path)) == expected_count + 1
    with pytest.raises(ValueError, match="different settings"):
        grf_optimisation.run_optimization(model_type="rf", folds=2, init_points=0, n_iter=0)


def test_linear_lapse_robust_station_weighting_and_prediction():
    rows = []
    for station in range(7):
        elevation = station * 500
        tmax = 30 - 6 * elevation / 1000 + (100 if station == 6 else 0)
        for day in range(50 if station == 6 else 1):
            rows.append((f"s{station}", pd.Timestamp("2020-01-01") + pd.Timedelta(days=day),
                         tmax, elevation, day + 1))
    df = pd.DataFrame(rows, columns=["station_id", "datetime", "tmax", "elevation", "doy"])
    df = df.set_index(["station_id", "datetime"])
    residuals, baseline, ref_elev = grf_fit.fit_baseline_and_calculate_residuals(
        df
    )
    assert baseline["slope_per_km"] == pytest.approx(-6)
    restored = pickle.loads(pickle.dumps(baseline))
    prediction = grf_fit.predict_baseline(restored, [1000, 1000], ref_elev)
    np.testing.assert_allclose(prediction, [24, 24])
    expected = grf_fit.predict_baseline(baseline, df["elevation"], ref_elev)
    np.testing.assert_allclose(residuals["tmax_resid"], df["tmax"] - expected)


def test_linear_lapse_requires_distinct_elevations(station_data):
    rfd = grf_optimisation.prepare_data(station_data, 1)
    rfd["elevation"] = 100
    with pytest.raises(ValueError, match="distinct elevations"):
        grf_fit.fit_baseline_and_calculate_residuals(rfd)


@pytest.mark.parametrize("model_type", ["rf", "xgb"])
def test_linear_pipeline_fits_baseline_on_training_stations(monkeypatch, station_data, model_type):
    rfd = grf_optimisation.prepare_data(station_data, 1)
    original_fit = grf_optimisation.fit_baseline_and_calculate_residuals
    seen = []

    def checked_fit(train, **kwargs):
        seen.append(set(train.index.get_level_values("station_id")))
        return original_fit(train, **kwargs)

    monkeypatch.setattr(grf_optimisation, "fit_baseline_and_calculate_residuals", checked_fit)
    monkeypatch.setattr(grf_fit, "N_JOBS_MODELS", 1)
    model_params = {
        "band_width": 3,
        "model_hyperparameters": {"n_estimators": 3, "max_depth": 2},
    }
    if model_type == "xgb":
        model_params["model_hyperparameters"]["tree_method"] = "hist"
    with Parallel(n_jobs=1, backend="threading") as parallel:
        metrics = grf_optimisation.evaluate_metrics(
            rfd, ["s0"], model_type, model_params, parallel
        )
    assert seen == [{"s1", "s2", "s3"}]
    assert metrics["n_test_obs"] == 24
    assert np.isfinite(metrics["rmse"])


def test_linear_optimization_resume(monkeypatch, station_data, tmp_path):
    monkeypatch.setattr(grf_optimisation, "GRF_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(grf_optimisation, "N_JOBS_MODELS", 1)
    monkeypatch.setattr(grf_fit, "N_JOBS_MODELS", 1)
    monkeypatch.setattr(grf_optimisation, "get_climatologically_valid_data", lambda **kwargs: station_data)
    basin = gpd.GeoDataFrame(geometry=[box(-1, -1, 1500, 1000)], crs=grf_optimisation.az_crs)
    monkeypatch.setattr(grf_optimisation, "AMAZON_BASIN", basin)
    monkeypatch.setattr(grf_optimisation, "RF_PBOUNDS", {
        "band_width": (3, 4), "n_estimators": (2, 3), "max_depth": (2, 3),
    })
    grf_optimisation.run_optimization(
        model_type="rf", folds=1, init_points=1, n_iter=0
    )
    path = tmp_path / "grf_test" / "linear_pipeline_rf_tree.csv"
    results = pd.read_csv(path)
    assert len(results) == 1
    grf_optimisation.run_optimization(
        model_type="rf", folds=1, init_points=0, n_iter=0
    )
    assert len(pd.read_csv(path)) == 1


def test_elevation_distance_changes_neighbourhood_without_location_ids():
    model = PyGRFBuilder(
        band_width=2,
        elevation_alpha=1,
        model_hyperparameters={"n_estimators": 1, "max_depth": 1},
        n_jobs=1,
    )
    model.fit(
        X=np.array([[0.0], [1.0], [2.0]]),
        y=np.array([0.0, 1.0, 2.0]),
        coords=np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        elevations=np.array([0.0, 1000.0, 0.0]),
    )

    neighbours, _ = model._get_station_neighbourhood(0)

    assert set(neighbours) == {0, 2}
    np.testing.assert_array_equal(model.station_elevations, [0.0, 1000.0, 0.0])
