import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "inlet_turbidity", "differential_pressure", "flow_rate",
    "hours_since_backwash", "filter_media_age", "water_temperature",
    "chemical_dose_efficiency", "heavy_rain_alert"
]
DERIVED_FEATURES = ["solids_load_index", "pressure_flow_ratio", "filter_usage_index"]

class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Same deterministic feature transformation is used in training and inference."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["solids_load_index"] = X["inlet_turbidity"] * X["flow_rate"]
        X["pressure_flow_ratio"] = X["differential_pressure"] / X["flow_rate"].clip(lower=0.001)
        X["filter_usage_index"] = X["hours_since_backwash"] * X["filter_media_age"]
        return X
