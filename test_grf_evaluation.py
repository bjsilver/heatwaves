import pickle
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import grf_evaluation
import grf_fit


@pytest.mark.parametrize("model_type", ["rf", "xgb"])
@pytest.mark.parametrize("baseline_type", ["linear", "gam"])
def test_evaluate_saved_baselines(monkeypatch, tmp_path, model_type, baseline_type):
    monkeypatch.setattr(grf_fit, "GRF_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(grf_evaluation, "GRF_RESULTS_DIR", str(tmp_path) + "/")
    monkeypatch.setattr(grf_evaluation, "FIGDIR", str(tmp_path))
    sdir = baseline_type + "_test"
    dates = pd.date_range("2020-01-01", periods=5)
    index = pd.MultiIndex.from_product([["s1"], dates], names=["station_id", "datetime"])
    predictions = pd.DataFrame({"obs": [20, 21, 22, 23, 24],
                                "pred": [21, 22, 23, 24, 25]}, index=index)
    model = SimpleNamespace(station_ids=["s1"], local_models=[
        SimpleNamespace(feature_importances_=np.array([0.3, 0.2, 0.2, 0.3]))
    ])
    grf_fit.pickle_fold_results(0, predictions, model, model_type, sdir)
    result_dir = tmp_path / model_type / sdir
    final = {"model": model, "features": list(grf_fit.RF_FEATURES),
             "feature_responses": {}, "ref_elev": 100}
    if baseline_type == "linear":
        final.update(baseline_type="linear", baseline={
            "type": "linear", "intercept": 25, "slope_per_km": -6,
        })
    else:
        final["gam"] = "legacy GAM"
    with (result_dir / "grf_final_model.pkl").open("wb") as file:
        pickle.dump(final, file)

    pd.testing.assert_frame_equal(
        grf_evaluation.retrieve_pickled_results(sdir, model_type), predictions
    )
    if model_type == "rf":
        pd.testing.assert_frame_equal(
            grf_evaluation.retrieve_pickled_results(sdir), predictions
        )
    loaded = grf_evaluation.retrieve_final_model_results(sdir, model_type)
    assert loaded["features"] == grf_fit.RF_FEATURES
    if baseline_type == "linear":
        assert loaded["baseline"]["type"] == "linear"
    else:
        assert loaded["gam"] == "legacy GAM"

    comparison = predictions.rename(columns={"pred": model_type})
    comparison["era"] = comparison["obs"] + 0.5
    comparison["zz"] = comparison["obs"] - 0.5
    monkeypatch.setattr(grf_evaluation, "figpath", str(tmp_path) + "/")
    kwargs = {} if model_type == "rf" else {"model_type": model_type}
    grf_evaluation.evaluation_plot_with_others(
        comparison, "Daily evaluation", "test_plot", alpha=0.1, **kwargs
    )
    assert (tmp_path / "test_plot.png").is_file()
    plt.close("all")


def test_feature_response_keeps_model_features_and_labels_residuals(monkeypatch, tmp_path):
    monkeypatch.setattr(grf_evaluation, "FIGDIR", str(tmp_path))
    features = list(grf_fit.RF_FEATURES)
    response = pd.DataFrame({"station_id": ["s1", "s1"], "prediction": [1.0, 2.0]},
                            index=[1, 2])
    results = {"features": features, "feature_responses": {
        "LST": response, "doy": response, "day": response,
    }}
    grf_evaluation.plot_feature_response("linear", results, model_type="rf")
    assert features == grf_fit.RF_FEATURES
    assert all(ax.get_ylabel() == "Predicted Tmax residual (°C)" for ax in plt.gcf().axes)
    plt.close("all")
