"""Transparent hand-written rule baseline for Tier 1 ablation comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RuleSpec:
    """Metadata and weight for a single heuristic fraud rule."""

    name: str
    weight: float
    description: str


RULE_SPECS: tuple[RuleSpec, ...] = (
    RuleSpec(
        name="high_amt_low_history",
        weight=2.0,
        description="TransactionAmt >= 500 on a card with <= 1 transaction in the past 7d.",
    ),
    RuleSpec(
        name="email_domain_mismatch",
        weight=1.0,
        description="Both P_emaildomain and R_emaildomain exist and do not match.",
    ),
    RuleSpec(
        name="device_fanout_24h",
        weight=2.5,
        description="Device used by >= 3 distinct cards in the past 24h.",
    ),
    RuleSpec(
        name="card_device_hopping_24h",
        weight=1.5,
        description="Card used on >= 2 distinct devices in the past 24h.",
    ),
    RuleSpec(
        name="rapid_repeat_high_amt",
        weight=2.0,
        description="Gap since card's previous tx is <= 300s and TransactionAmt >= 200.",
    ),
    RuleSpec(
        name="card_amt_zscore_spike",
        weight=1.5,
        description="Transaction amount z-score >= 3.0 above the card's own past mean.",
    ),
    RuleSpec(
        name="burst_card_1h",
        weight=1.5,
        description=">= 5 prior transactions on the same card in the past 1h.",
    ),
    RuleSpec(
        name="fractional_amt_no_identity",
        weight=1.0,
        description="Fractional cents amount >= 250 with no identity row.",
    ),
)


def _num_col(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    """Extract a numeric column as float64 ndarray, filling missing values with default."""
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    return np.asarray(
        pd.to_numeric(df[col], errors="coerce").fillna(default),
        dtype=np.float64,
    )


class RuleBaseline:
    """Weighted sum of transparent hand-written rules scored in [0, 1]."""

    def __init__(self, rules: tuple[RuleSpec, ...] = RULE_SPECS) -> None:
        self.rules = rules
        self.total_weight = float(sum(r.weight for r in rules))

    def _compute_hits(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Evaluate binary hit masks for each heuristic rule."""
        amt = _num_col(df, "TransactionAmt", 0.0)
        card_7d = _num_col(df, "card_tx_count_7d", 0.0)
        card_1h = _num_col(df, "card_tx_count_1h", 0.0)
        dev_cards_24h = _num_col(df, "device_distinct_cards_24h", 0.0)
        card_devs_24h = _num_col(df, "card_distinct_devices_24h", 0.0)
        secs_prev = _num_col(df, "card_secs_since_prev_tx", -1.0)
        zscore = _num_col(df, "card_amt_zscore", 0.0)
        amt_cents = _num_col(df, "amount_cents", 0.0)
        has_id = _num_col(df, "has_identity", 0.0)
        email_match = _num_col(df, "email_match", 0.0)

        if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
            both_emails = (
                df["P_emaildomain"].notna() & df["R_emaildomain"].notna()
            ).to_numpy(dtype=bool)
        else:
            both_emails = np.zeros(len(df), dtype=bool)

        return {
            "high_amt_low_history": (amt >= 500.0) & (card_7d <= 1.0),
            "email_domain_mismatch": both_emails & (email_match == 0.0),
            "device_fanout_24h": dev_cards_24h >= 3.0,
            "card_device_hopping_24h": card_devs_24h >= 2.0,
            "rapid_repeat_high_amt": (secs_prev >= 0.0) & (secs_prev <= 300.0) & (amt >= 200.0),
            "card_amt_zscore_spike": zscore >= 3.0,
            "burst_card_1h": card_1h >= 5.0,
            "fractional_amt_no_identity": (amt_cents == 1.0) & (has_id == 0.0) & (amt >= 250.0),
        }

    def score_with_hits(self, df: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
        """Score every row in [0, 1] and return per-rule total hit counts."""
        hits_map = self._compute_hits(df)
        weighted_sum = np.zeros(len(df), dtype=np.float64)
        hit_counts: dict[str, int] = {}

        for rule in self.rules:
            mask = hits_map[rule.name]
            weighted_sum += rule.weight * mask.astype(np.float64)
            hit_counts[rule.name] = int(mask.sum())

        scores = (weighted_sum / self.total_weight) if self.total_weight > 0 else weighted_sum
        return scores.astype(np.float64), hit_counts

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Return normalized rule scores in [0, 1]."""
        scores, _ = self.score_with_hits(df)
        return scores
