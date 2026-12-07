import os
import numpy as np
import pandas as pd

RANGES = {
    "inlet_turbidity": (1, 100),
    "differential_pressure": (0.1, 2.0),
    "flow_rate": (20, 150),
    "hours_since_backwash": (1, 72),
    "filter_media_age": (1, 36),
    "water_temperature": (15, 38),
    "chemical_dose_efficiency": (40, 100),
}

def make_dataset(n, seed, changed=False, prefix="V"):
    rng = np.random.default_rng(seed)
    # Independent normalized draws. V2 changes only a, b, c and g distributions.
    a = rng.uniform(0.25, 1.0, n) if changed else rng.uniform(0, 1, n)
    b = rng.uniform(0.25, 1.0, n) if changed else rng.uniform(0, 1, n)
    c = rng.uniform(0.25, 1.0, n) if changed else rng.uniform(0, 1, n)
    d = rng.uniform(0, 1, n)
    e = rng.uniform(0, 1, n)
    f = rng.uniform(0, 1, n)
    g = rng.uniform(0, 0.75, n) if changed else rng.uniform(0, 1, n)
    h = rng.binomial(1, 0.5, n)

    normalized = [a, b, c, d, e, f, g]
    columns = list(RANGES.keys())
    physical = {}
    recomputed = {}
    for name, z in zip(columns, normalized):
        low, high = RANGES[name]
        values = low + z * (high - low)
        if name in ["inlet_turbidity", "flow_rate", "hours_since_backwash",
                    "filter_media_age", "water_temperature"]:
            values = np.rint(values).astype(int)
        physical[name] = values
        recomputed[name] = (values - low) / (high - low)

    # Use the recomputed normalized values after integer rounding.
    a2, b2, c2, d2, e2, f2, g2 = [recomputed[k] for k in columns]
    risk = (0.17*a2 + 0.17*b2 + 0.10*c2 + 0.15*d2 + 0.09*e2
            + 0.05*f2 + 0.10*(1-g2) + 0.06*h + 0.16*a2*c2)
    noise = rng.normal(0, 0.09, n)
    y = ((risk + noise) >= 0.54).astype(int)

    df = pd.DataFrame(physical)
    df["heavy_rain_alert"] = h.astype(int)
    df.insert(0, "record_id", [f"{prefix}{i+1:04d}" for i in range(n)])
    df["early_backwash_required"] = y
    return df

def main():
    os.makedirs("data/raw", exist_ok=True)
    v1 = make_dataset(800, 42, False, "V1_")
    v2 = make_dataset(400, 43, True, "V2_")
    v1.to_csv("data/raw/v1.csv", index=False)
    v2.to_csv("data/raw/v2.csv", index=False)
    print("Created data/raw/v1.csv (800 rows) and data/raw/v2.csv (400 rows)")
    print("V1 target counts:", v1.early_backwash_required.value_counts().to_dict())
    print("V2 target counts:", v2.early_backwash_required.value_counts().to_dict())

if __name__ == "__main__":
    main()
