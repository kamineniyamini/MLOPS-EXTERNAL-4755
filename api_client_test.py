import requests

URL = "http://127.0.0.1:8000"

valid_1 = {
    "inlet_turbidity": 50, "differential_pressure": 1.0, "flow_rate": 80,
    "hours_since_backwash": 20, "filter_media_age": 10, "water_temperature": 25,
    "chemical_dose_efficiency": 80, "heavy_rain_alert": 0
}
valid_2 = {
    "inlet_turbidity": 85, "differential_pressure": 1.7, "flow_rate": 135,
    "hours_since_backwash": 60, "filter_media_age": 30, "water_temperature": 32,
    "chemical_dose_efficiency": 55, "heavy_rain_alert": 1
}
invalid = {**valid_1, "inlet_turbidity": -10}

print("HEALTH:", requests.get(URL + "/health").status_code,
      requests.get(URL + "/health").json())
for number, payload in [(1, valid_1), (2, valid_2), (3, invalid)]:
    response = requests.post(URL + "/predict", json=payload)
    print(f"REQUEST {number}: HTTP {response.status_code}")
    print(response.text)
