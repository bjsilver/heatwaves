#%%
import os
import threading
import warnings
from constants import  GRF_RESULTS_DIR, CLIMATOLOGY_SCORE_THRESHOLD, LST_CORRELATION_THRESHOLD, ELEVATION_THRESHOLD
from pygrf_modified import PyGRFBuilder
import pandas as pd
import pickle as pkl
from sklearn.utils.parallel import Parallel, delayed
from joblib import effective_n_jobs
from grf_data import get_climatologically_valid_data
from sklearn.model_selection import LeaveOneOut
from obs_data import define_local_azimuthal_projection
from ufuncs import get_amazon_basin_mask
import geopandas as gpd
import numpy as np
from scipy.stats import theilslopes
from tqdm.auto import tqdm


az_crs = define_local_azimuthal_projection(recalculate=False)
AMAZON_BASIN = get_amazon_basin_mask(buffer_km=0)['vector'].to_crs(az_crs)
N_JOBS_MODELS = 70
ALE_SAMPLE_SIZE = 1000
RF_FEATURES = ['LST_day', 'LST_day_bisq', 'doy_sin', 'doy_cos', 'day']
LAG_FEATURES = None


def default_model_params(model_type):
    if model_type == "rf":
        model_hyperparameters = {
            "n_estimators": 40,
            "min_samples_leaf": 2,
            "max_depth": 40,
            "max_features": 0.1,
            "bootstrap": True,
            "min_samples_split": 2,
        }
        band_width =34
        elevation_alpha = 935
    elif model_type == "xgb":
        model_hyperparameters = {
            "n_estimators": 199,
            "max_depth": 9,
            "learning_rate": 0.5,
            "subsample": 1,
            "colsample_bytree": 1,
            "tree_method": "hist",
        }
        band_width = 24
        elevation_alpha = 968
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return {"band_width": band_width, 
            "elevation_alpha": elevation_alpha,
            "model_hyperparameters": model_hyperparameters}


def fit_model(train_stations, features, model_type="rf", parallel=None,
              band_width=None, model_hyperparameters=None, elevation_alpha=None):
    y_train = train_stations['tmax_resid'].astype(float).values.reshape(-1, 1)
    X_train = train_stations[features].values
    coords_train = train_stations[['easting', 'northing']].values
    elevs_train = train_stations['elevation'].values.reshape(-1, 1)

    defaults = default_model_params(model_type)
    if band_width is None:
        band_width = defaults["band_width"]
    if elevation_alpha is None:
        elevation_alpha = defaults["elevation_alpha"]
    if model_hyperparameters is None:
        model_hyperparameters = defaults["model_hyperparameters"]

    model = PyGRFBuilder(
            kernel="adaptive",
            band_width=band_width,
            base_model=model_type,
            elevation_alpha=elevation_alpha,
            model_hyperparameters=model_hyperparameters,
            train_weighted=True,
            predict_weighted=True,
            random_state=42,
            n_jobs=4,
            n_jobs_models=N_JOBS_MODELS,
        )

    station_ids = train_stations.index.get_level_values('station_id').values

    model.fit(X_train, y_train, coords_train, elevations=elevs_train, 
              location_ids=station_ids, parallel=parallel)
    
    return model

def pickle_fold_results(fold, predictions, model, model_type, sdir, features):
    spath = os.path.join(GRF_RESULTS_DIR, f'{model_type}/{sdir}/fold_{fold}_results.pkl')
    # ensure path exists
    os.makedirs(os.path.dirname(spath), exist_ok=True)

    results = {}
    results['predictions'] = predictions
    feature_importances = {}
    # local_models[i] is the model centred on model.station_ids[i]
    for station_id, local_model in zip(model.station_ids, model.local_models):
        feature_importances[station_id] = local_model.feature_importances_
    results['feature_importances'] = feature_importances
    results['features'] = features
    with open(spath, 'wb') as f:
        pkl.dump(results, f)

def _ale_bins(x, grid_size):
    """Quantile bin edges (inverse empirical CDF, as PyALE) and each value's bin index."""
    edges = np.quantile(x, np.linspace(0, 1, grid_size + 1), method='inverted_cdf')
    bins = np.unique(np.concatenate([[x.min()], edges]))
    codes = np.clip(np.searchsorted(bins, x, side='left') - 1, 0, len(bins) - 2)
    return bins, codes


def _ale_effect(bins, codes, delta, feature):
    """Centered 1D ALE per bin edge from prediction differences across each bin."""
    size = np.bincount(codes, minlength=len(bins) - 1).astype(float)
    mean_delta = np.bincount(codes, weights=delta, minlength=len(bins) - 1) / np.maximum(size, 1)
    eff = np.concatenate([[0.0], np.cumsum(mean_delta)])
    size = np.concatenate([[0.0], size])
    moving_average = (eff + np.concatenate([[0.0], eff[:-1]])) / 2
    eff = eff - (moving_average * size).sum() / size.sum()
    # ALE bins are quantile-based, so counts are near-uniform; density
    # (share of observations per unit of the feature) shows the real distribution.
    freq = size / size.sum()
    width = np.concatenate([[np.nan], np.diff(bins)])
    return pd.DataFrame({'eff': eff, 'size': size, 'freq': freq, 'density': freq / width},
                        index=pd.Index(bins, name=feature))


def test_feature_partial_dependencies(train_stations, model, features, parallel=None,
                                      sample_size=ALE_SAMPLE_SIZE):
    """Calculate centered 1D ALE effects (PyALE-equivalent, vectorised) using each focal station's local training data.

    Sample at most ``sample_size`` local observations without replacement per station.
    The joint day-of-year effect varies both cyclic model inputs together. Station
    tasks share a thread pool and are limited by the local models' thread count.
    """
    if not isinstance(sample_size, (int, np.integer)) or isinstance(sample_size, bool) or sample_size < 1:
        raise ValueError('ALE sample size must be a positive integer.')
    features = list(features)
    joint_doy = 'doy_sin' in features and 'doy_cos' in features
    response_features = [f for f in features if not (joint_doy and f in ('doy_sin', 'doy_cos'))]
    if joint_doy:
        response_features.append('doy')

    class StationPredictor:
        def __init__(self, station_index, prediction_pool):
            self.station_index = station_index
            self.prediction_pool = prediction_pool

        def predict(self, X):
            X = X.copy()
            if joint_doy:
                angle = 2 * np.pi * X.pop('doy').to_numpy() / 365
                X['doy_sin'] = np.sin(angle)
                X['doy_cos'] = np.cos(angle)
            predictions = []
            for start in range(0, len(X), 10000):
                batch = X.iloc[start:start + 10000]
                coords = np.repeat(model.station_coords[self.station_index][None, :],
                                   len(batch), axis=0)
                elevations = np.full(len(batch), model.station_elevations[self.station_index])
                predictions.append(np.asarray(
                    model.predict(batch[features], coords, elevations, parallel=self.prediction_pool)
                ).reshape(-1))
            predictions = np.concatenate(predictions)
            if not np.isfinite(predictions).all():
                raise ValueError(f'Non-finite predictions for station {model.station_ids[self.station_index]}.')
            return predictions

    parallel_runner = parallel or Parallel(n_jobs=model.n_jobs_models, backend='threading')
    workers = effective_n_jobs(parallel_runner.n_jobs)
    if workers > 1 and not getattr(parallel_runner._backend, 'supports_sharedmem', False):
        raise ValueError('ALE calculation requires a shared-memory threading pool.')
    model_threads = effective_n_jobs(model.n_jobs)
    station_slots = threading.BoundedSemaphore(max(1, workers // model_threads))

    with tqdm(total=len(model.station_ids) * len(response_features),
              desc='Calculating ALE', unit='feature') as progress:
        def calculate_station(i):
            with station_slots, Parallel(n_jobs=1, backend='threading') as prediction_pool:
                station_id = model.station_ids[i]
                local_indices = model.local_observation_indices[i]
                if len(local_indices) > sample_size:
                    rng = np.random.default_rng(np.random.SeedSequence([123, i]))
                    positions = np.sort(rng.choice(len(local_indices), size=sample_size,
                                                   replace=False))
                    local_indices = np.asarray(local_indices)[positions]
                local_data = train_stations.iloc[local_indices]
                X = local_data[features].copy()
                if joint_doy:
                    X['doy'] = local_data.index.get_level_values('datetime').dayofyear
                    X = X.drop(columns=['doy_sin', 'doy_cos'])
                X = X.reset_index(drop=True)
                predictor = StationPredictor(i, prediction_pool)
                station_responses = {}
                batches, specs = [], []
                for feature in response_features:
                    if X[feature].nunique() < 2:
                        warnings.warn(f'{station_id} {feature}: ALE is undefined for a constant feature.',
                                      stacklevel=2)
                        progress.update(1)
                        continue
                    bins, codes = _ale_bins(X[feature].to_numpy(), grid_size=50)
                    lower, upper = X.copy(), X.copy()
                    lower[feature] = bins[codes]
                    upper[feature] = bins[codes + 1]
                    batches += [lower, upper]
                    specs.append((feature, bins, codes))
                if batches:
                    # one prediction call per station covers every feature's lower/upper edges
                    predictions = predictor.predict(pd.concat(batches, ignore_index=True))
                    n = len(X)
                    for k, (feature, bins, codes) in enumerate(specs):
                        delta = predictions[(2 * k + 1) * n:(2 * k + 2) * n] - predictions[2 * k * n:(2 * k + 1) * n]
                        effect = _ale_effect(bins, codes, delta, feature)
                        effect['station_id'] = station_id
                        station_responses[feature] = effect
                        progress.update(1)
                return station_responses

        station_results = parallel_runner(
            delayed(calculate_station)(i) for i in range(len(model.station_ids))
        )

    responses = {feature: [] for feature in response_features}
    for station_result in station_results:
        for feature, effect in station_result.items():
            responses[feature].append(effect)
    for feature, station_responses in responses.items():
        if not station_responses:
            raise ValueError(f'No valid station ALE responses for {feature}.')
        responses[feature] = pd.concat(station_responses)
    return responses


def fit_linear_lapse(df):
    """Fit a robust global Tmax/elevation line to equally weighted station means.

    Theil-Sen estimates the median pairwise slope; elevation is in metres and
    the fitted coefficient is in temperature units per kilometre.
    """
    station_means = df.groupby(level='station_id')[['tmax', 'elevation']].mean().dropna()
    station_means = station_means[np.isfinite(station_means).all(axis=1)]
    if len(station_means) < 2 or station_means['elevation'].nunique() < 2:
        raise ValueError("A linear lapse rate requires at least two stations with distinct elevations.")
    ref_elev = float(station_means['elevation'].median())
    elevation_km = (station_means['elevation'].to_numpy() - ref_elev) / 1000.0
    result = theilslopes(station_means['tmax'].to_numpy(), elevation_km, method='joint')
    return {
        'type': 'linear',
        'intercept': float(result.intercept),
        'slope_per_km': float(result.slope),
        'station_means': station_means
    }, ref_elev


def predict_baseline(baseline, elevation, ref_elev):
    """Predict a constant global linear lapse-rate baseline."""
    if baseline.get('type') != 'linear':
        raise ValueError(f"Unknown baseline type: {baseline.get('type')!r}")
    return (
        baseline['intercept']
        + baseline['slope_per_km'] * (np.asarray(elevation) - ref_elev) / 1000.0
    ).reshape(-1)



def predict_tmax(df, model, baseline, ref_elev, features, parallel=None):
    pdf = pd.DataFrame(index=df.index, columns=['obs', 'pred'])

    # Predict the GRF residual
    X_test = df[features].values
    coords_test = df[['easting', 'northing']].values
    elevs_test = df['elevation'].values.reshape(-1, 1)
    
    resid_pred = np.asarray(
        model.predict(X_test, coords_test, elevations=elevs_test, parallel=parallel)
    ).reshape(-1)

    # Predict the baseline without station-specific effects.
    baseline_pred = predict_baseline(baseline, df['elevation'], ref_elev)

    # Reconstruct Tmax
    pdf['obs'] = df['tmax'].to_numpy()
    pdf['pred'] = baseline_pred + resid_pred

    return pdf
    
def fit_baseline_and_calculate_residuals(train_stations):
    """Fit a robust linear lapse-rate baseline and calculate residuals."""
    baseline, ref_elev = fit_linear_lapse(train_stations)
    fitted = predict_baseline(baseline, train_stations['elevation'], ref_elev)
    train_stations = train_stations.copy()
    train_stations['tmax_resid'] = train_stations['tmax'].to_numpy() - fitted
    return train_stations, baseline, ref_elev


def kfold_cross_validation(rfd, sdir, features, model_type="rf", parallel=None,
                           model_params=None, evaluate_in_basin_only=False):
    coord_df = rfd.groupby('station_id')['geometry'].first()
    in_basin = coord_df.geometry.within(AMAZON_BASIN.geometry.iloc[0])
    kf = LeaveOneOut()
    station_ids = rfd.index.get_level_values('station_id')
    unique_station_ids = station_ids.unique()
    evaluation_station_ids = (
        unique_station_ids[in_basin.loc[unique_station_ids].to_numpy()]
        if evaluate_in_basin_only else unique_station_ids
    )
    n_splits = len(evaluation_station_ids)
    scope = "in-basin stations only" if evaluate_in_basin_only else "stations"
    print(f"Leave-one-out over {n_splits} {scope} ({in_basin.sum()} in basin).", flush=True)
    for fold, (_, test_idx) in enumerate(kf.split(evaluation_station_ids)):
        test_station_id = evaluation_station_ids[test_idx[0]]
        is_test = station_ids == test_station_id
        test_stations = rfd[is_test]
        train_stations = rfd[~is_test]
        print(f"Fold {fold + 1}/{n_splits}: test station {test_station_id} ({len(test_stations):,} obs), {len(train_stations):,} training obs...", flush=True)
        
        train_stations, baseline, ref_elev = fit_baseline_and_calculate_residuals(
            train_stations
        )

        model = fit_model(
            train_stations,
            features=features,
            model_type=model_type,
            parallel=parallel,
            **(model_params or {}),
        )

        predictions = predict_tmax(
            test_stations, model, baseline, ref_elev, features, parallel=parallel
        )
        predictions['in_basin'] = bool(in_basin.loc[test_station_id])
        
        rmse = np.sqrt(np.mean((predictions['obs'] - predictions['pred']) ** 2))
        ss_res = np.sum((predictions['obs'] - predictions['pred']) ** 2)
        ss_tot = np.sum((predictions['obs'] - np.mean(predictions['obs'])) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        print(f"Fold {fold + 1}/{n_splits}: RMSE = {rmse:.4f}, R2 = {r2:.4f}", flush=True)

        pickle_fold_results(fold, predictions, model, model_type, sdir, features)

def add_aux_time_features(rfd):
    datetimes = rfd.index.get_level_values('datetime')
    rfd['doy_sin'] = np.sin(2 * np.pi * datetimes.dayofyear / 365)
    rfd['doy_cos'] = np.cos(2 * np.pi * datetimes.dayofyear / 365)
    rfd['day'] = (datetimes - datetimes.min()).days
    return rfd

def add_lag_features(rfd, features,lag_features=LAG_FEATURES):
    rfd = rfd.copy()
    for feature, lag in lag_features.items():
        rfd[f'{feature}_lag{lag}'] = rfd.groupby(level='station_id')[feature].shift(lag)
        # fill missing values with the first available value for each station
        lag_filled = rfd.groupby(level='station_id')[f'{feature}_lag{lag}'].transform('first')
        rfd[f'{feature}_lag{lag}'] = rfd[f'{feature}_lag{lag}'].fillna(lag_filled)
        features.append(f'{feature}_lag{lag}')

    return rfd, features

def fit_evaluate_grf(df, sdir, model_type="rf", model_params=None,
                     evaluate_in_basin_only=False):

    rfd = df.copy()
    
    rfd = rfd.dropna()
    
    rfd = gpd.GeoDataFrame(rfd, 
                          geometry=gpd.points_from_xy(rfd['easting'], 
                                                      rfd['northing']), 
                                                      crs=az_crs)
    rfd = rfd.reset_index().set_index(['station_id', 'datetime'])
    rfd = add_aux_time_features(rfd)

    features = RF_FEATURES.copy()

    if LAG_FEATURES:
        rfd, features = add_lag_features(rfd, features, lag_features=LAG_FEATURES)

    # One persistent thread pool is reused for every fold and the final fit.
    with Parallel(n_jobs=N_JOBS_MODELS, backend="threading") as parallel:
        # kfold_cross_validation(rfd, sdir, features=features, model_type=model_type, parallel=parallel,
        #                        model_params=model_params,
        #                        evaluate_in_basin_only=evaluate_in_basin_only)
        print("Cross-validation complete; fitting final model on all stations...")

        # train final model on all data
        rfd, baseline, ref_elev = fit_baseline_and_calculate_residuals(rfd)
        final_model = fit_model(rfd, features=features, model_type=model_type, parallel=parallel,
                                **(model_params or {}))
        feature_responses = test_feature_partial_dependencies(rfd, final_model, features, parallel)

    station_baselines = dict(zip(
        final_model.station_ids,
        predict_baseline(baseline, final_model.station_elevations, ref_elev),
    ))
    final_model_results = {'model': final_model, 'feature_responses': feature_responses,
                           'feature_response_type': 'ale',
                           'feature_response_sample_size': ALE_SAMPLE_SIZE,
                           'baseline': baseline,
                           'ref_elev': ref_elev, 'features': features,
                           'station_baselines': station_baselines}
    spath = os.path.join(GRF_RESULTS_DIR, f'{model_type}/{sdir}/grf_final_model.pkl')
    # ensure path exists
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    with open(spath, 'wb') as f:
        pkl.dump(final_model_results, f)

    
#%%
if __name__ == '__main__':

    df = get_climatologically_valid_data(
        climatology_score_threshold=CLIMATOLOGY_SCORE_THRESHOLD,
        lst_correlation_threshold=-np.inf,
        elevation_threshold=np.inf
    )
    fit_evaluate_grf(df, sdir='lst_bisq', model_type="rf",
                     evaluate_in_basin_only=True)

