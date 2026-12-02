"""Model pipeline test that needs no CSV files."""

import numpy as np
import pandas as pd

from src.mp181.config import load_params
from src.mp181.preprocessing import make_model_pipeline


def test_model_pipeline_fits_and_predicts_on_small_data():
    X = pd.DataFrame({
        "loom_age_yr": [2, 4, 6, 8, 10, 12],
        "thread_count": [20, 30, 40, 50, 60, 70],
        "power_cuts_min": [2, 3, 4, 5, 6, 7],
        "weaver_exp_yr": [1, 2, 3, 4, 5, 6],
        "humidity_pct": [40, 45, 50, 55, 60, 65],
        "shift_hours": [6, 7, 8, 6, 7, 8],
        "fabric": ["cotton", "silk", "cotton", "silk", "cotton", "silk"],
        "shed": ["Shed 1", "Shed 2", "Shed 1", "Shed 2", "Shed 1", "Shed 2"],
    })
    y = np.array([50, 60, 70, 80, 90, 100])

    model = make_model_pipeline(load_params())
    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert np.isfinite(predictions).all()
