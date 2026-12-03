"""
generate_data.py
Synthetic, ANONYMOUS farmer + assistance dataset (300 farmers) for the Bunawan capstone system.

!! Values are SIMULATED (not real MAO records). No names or personal identifiers are generated;
   farmer_id is an anonymous code (SYN-0001 ...). Replace with real data via the CSV import page.

Run:  python generate_data.py   ->  creates bunawan_farmers.csv
"""
import numpy as np
import pandas as pd

import config as C

# ASSUMED access to assistance per barangay (0-1). Not a measured fact about the real barangays.
ACCESS = {"Alegria": 0.55, "Bunawan Brook": 0.75, "Consuelo": 0.50, "Imelda": 0.65, "Libertad": 0.45,
          "Mambalili": 0.35, "Nueva Era": 0.70, "Poblacion": 0.80, "San Marcos": 0.55, "San Teodoro": 0.40}
AGE_MID = {"18-29": 24, "30-39": 35, "40-49": 45, "50-59": 55, "60+": 66}


def generate_synthetic_data(n: int = 300, seed: int = 7, missing_rate: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    barangay = rng.choice(C.BARANGAYS, size=n)
    age = rng.choice(C.AGE_ORDER, size=n, p=[0.10, 0.20, 0.27, 0.25, 0.18])
    sex = rng.choice(C.SEXES, size=n, p=[0.68, 0.32])
    crop = rng.choice(C.CROPS, size=n, p=[0.45, 0.20, 0.15, 0.10, 0.10])
    tenure = rng.choice(C.TENURES, size=n, p=[0.55, 0.27, 0.18])

    # Farm size (ha): tenants / lessees farm smaller plots
    size = rng.lognormal(0.45, 0.65, n) * np.select([tenure == "Tenant", tenure == "Lessee"], [0.65, 0.85], 1.0)
    size = size.clip(0.25, 10).round(2)
    years = np.array([max(1, AGE_MID[a] - 16 - rng.integers(0, 12)) for a in age]).clip(1, 50)

    # Chance of receiving assistance depends on barangay access, tenure and farm size
    p = np.array([ACCESS[b] for b in barangay])
    p = p * np.select([tenure == "Tenant", tenure == "Lessee"], [0.65, 0.85], 1.0) * np.where(size < 1.0, 0.75, 1.0)
    assisted = rng.random(n) < p.clip(0.05, 0.95)
    a_type = np.where(assisted, rng.choice(["Seeds", "Fertilizer", "Equipment", "Training"], size=n,
                                           p=[0.30, 0.30, 0.15, 0.25]), "None")
    a_count = np.where(assisted, np.minimum(rng.poisson(1.0, n) + 1, 5), 0)
    a_year = np.where(assisted, rng.integers(2020, 2026, size=n), np.nan)

    df = pd.DataFrame({"farmer_id": [f"SYN-{i:04d}" for i in range(1, n + 1)], "barangay": barangay,
                       "age_group": age, "sex": sex, "farm_size_ha": size, "crop_type": crop, "land_tenure": tenure,
                       "years_farming": years, "assistance_type": a_type, "assistance_year": a_year,
                       "assistance_count": a_count})
    # A few random missing values (assistance_year is blank by design when there is no assistance)
    for col in ["age_group", "sex", "farm_size_ha", "crop_type", "land_tenure", "years_farming"]:
        df.loc[rng.choice(n, size=max(1, int(n * missing_rate)), replace=False), col] = np.nan
    got = np.where(assisted)[0]
    df.loc[rng.choice(got, size=4, replace=False), "assistance_count"] = np.nan
    df.loc[rng.choice(got, size=3, replace=False), "assistance_year"] = np.nan
    return df[C.COLUMNS]


if __name__ == "__main__":
    data = generate_synthetic_data()
    data.to_csv("bunawan_farmers.csv", index=False)
    print(f"Saved bunawan_farmers.csv  shape={data.shape}")
