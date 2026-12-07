from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_invalid_prediction_rejected():
    payload = dict(inlet_turbidity=-10, differential_pressure=1, flow_rate=80,
                   hours_since_backwash=20, filter_media_age=10, water_temperature=25,
                   chemical_dose_efficiency=80, heavy_rain_alert=0)
    assert client.post("/predict", json=payload).status_code == 422
