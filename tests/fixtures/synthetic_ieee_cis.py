"""Synthetic IEEE-CIS-shaped dataset generator for testing (zero real Kaggle rows)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_ieee_cis(
    n_rows: int = 2_000,
    identity_rate: float = 0.25,
    fraud_rate: float = 0.04,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic transaction and identity tables matching IEEE-CIS columns.

    Includes tied TransactionDT timestamps near split boundaries to exercise
    chronological tie-breaking.
    """
    rng = np.random.default_rng(seed)

    tx_ids = np.arange(3_000_000, 3_000_000 + n_rows, dtype=np.int64)
    # Deliberately create repeated timestamps every few rows to mimic real-world ties.
    base_times = np.sort(rng.integers(86_400, 86_400 * 120, size=n_rows // 2, dtype=np.int64))
    tx_dt = np.repeat(base_times, 2)
    if len(tx_dt) < n_rows:
        tx_dt = np.concatenate([tx_dt, np.array([tx_dt[-1] + 60], dtype=np.int64)])
    tx_dt = tx_dt[:n_rows]

    # Shuffle row order before returning so ingest must sort chronologically.
    perm = rng.permutation(n_rows)
    tx_ids = tx_ids[perm]
    tx_dt = tx_dt[perm]

    is_fraud = (rng.random(n_rows) < fraud_rate).astype(np.int64)
    tx_amt = np.round(rng.lognormal(mean=4.0, sigma=0.9, size=n_rows), 2)

    tx_data: dict[str, object] = {
        "TransactionID": tx_ids,
        "isFraud": is_fraud,
        "TransactionDT": tx_dt,
        "TransactionAmt": tx_amt,
        "ProductCD": rng.choice(["W", "H", "C", "S", "R"], size=n_rows),
        "card1": rng.integers(1_000, 18_000, size=n_rows, dtype=np.int64),
        "card2": rng.choice([100.0, 200.0, 300.0, np.nan], size=n_rows),
        "card3": rng.choice([150.0, 185.0, np.nan], size=n_rows),
        "card4": rng.choice(["visa", "mastercard", "discover", None], size=n_rows),
        "card5": rng.choice([226.0, 224.0, 166.0, np.nan], size=n_rows),
        "card6": rng.choice(["debit", "credit", None], size=n_rows),
        "addr1": rng.choice([123.0, 204.0, 325.0, np.nan], size=n_rows),
        "addr2": rng.choice([87.0, 60.0, np.nan], size=n_rows),
        "dist1": rng.choice([5.0, 15.0, 50.0, np.nan], size=n_rows),
        "dist2": rng.choice([10.0, np.nan, np.nan], size=n_rows),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "outlook.com", None], size=n_rows),
        "R_emaildomain": rng.choice(["gmail.com", "icloud.com", None, None], size=n_rows),
    }

    for idx in range(1, 15):
        tx_data[f"C{idx}"] = rng.integers(0, 10, size=n_rows).astype(np.float64)
    for idx in range(1, 16):
        tx_data[f"D{idx}"] = rng.choice([0.0, 1.0, 12.0, np.nan], size=n_rows)
    for idx in range(1, 10):
        tx_data[f"M{idx}"] = rng.choice(["T", "F", None], size=n_rows)
    for idx in range(1, 340):
        tx_data[f"V{idx}"] = rng.choice([0.0, 1.0, np.nan], size=n_rows)

    tx_df = pd.DataFrame(tx_data)

    n_id = max(1, int(n_rows * identity_rate))
    selected_ids = rng.choice(tx_ids, size=n_id, replace=False)
    id_data: dict[str, object] = {"TransactionID": selected_ids}
    for idx in range(1, 39):
        col = f"id_{idx:02d}"
        if idx in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38):
            id_data[col] = rng.choice(["Found", "NotFound", "New", None], size=n_id)
        else:
            id_data[col] = rng.normal(loc=0.0, scale=5.0, size=n_id)
    id_data["DeviceType"] = rng.choice(["desktop", "mobile", None], size=n_id)
    id_data["DeviceInfo"] = rng.choice(["Windows", "iOS Device", "SM-G950F", None], size=n_id)

    id_df = pd.DataFrame(id_data)
    return tx_df, id_df
