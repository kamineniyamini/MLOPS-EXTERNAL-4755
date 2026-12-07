import pandas as pd
from src.generate_data import make_dataset

def test_v1_dataset_valid():
    df = make_dataset(800, 42, False, "V1_")
    assert len(df) == 800
    assert df["inlet_turbidity"].between(1, 100).all()
    assert set(df["early_backwash_required"].unique()).issubset({0, 1})

def test_invalid_values_rejected_by_api_schema():
    from api.main import InputData
    import pytest
    values = dict(inlet_turbidity=50, differential_pressure=1, flow_rate=80,
                  hours_since_backwash=20, filter_media_age=10, water_temperature=25,
                  chemical_dose_efficiency=80, heavy_rain_alert=0)
    with pytest.raises(Exception):
        InputData(**{**values, "inlet_turbidity": -10})
    with pytest.raises(Exception):
        InputData(**{**values, "chemical_dose_efficiency": 101})
