"""MLflow pyfunc wrapper used for every candidate (seasonal naive, ridge, lightgbm)."""
from __future__ import annotations

import mlflow.pyfunc
import numpy as np
import pandas as pd


class ForecastModel(mlflow.pyfunc.PythonModel):
    """Predict demand (units) for each input row = (series, origin, horizon) frame from build_model_frame()."""

    def __init__(self, kind: str, feature_cols: list[str]):
        self.kind = kind
        self.feature_cols = list(feature_cols)
        self.model = None

    def load_context(self, context):
        if self.kind != "snaive":
            import joblib

            self.model = joblib.load(context.artifacts["model"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        X = model_input
        if self.kind == "snaive":
            p = X["snaive"].fillna(0.0).to_numpy(dtype=float)
        else:
            p = np.asarray(self.model.predict(X[self.feature_cols]), dtype=float)
        return np.clip(p, 0.0, None)
