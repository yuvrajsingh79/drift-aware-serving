"""Synthetic credit-risk data generator with controllable covariate shift.

A deliberate choice: instead of a canned dataset, this module defines an
explicit generative process. That makes drift *injectable* — you can dial a
macro-stress scenario up or down and verify the monitor reacts, which is the
whole point of this repo. Swap in your own model + reference stats for real
workloads; nothing downstream depends on this generator.
"""

from __future__ import annotations

import numpy as np

FEATURES = [
    "income",
    "debt_to_income",
    "utilization",
    "age",
    "tenure_months",
    "num_delinquencies",
    "credit_lines",
    "recent_inquiries",
]


def make_credit_data(
    n: int,
    stress: float = 0.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (X, y) for a loan-default-style binary task.

    Parameters
    ----------
    n : number of rows
    stress : 0.0 = training-time distribution. Positive values simulate a
        macro downturn: incomes contract, utilization and delinquencies rise,
        credit shopping (inquiries) increases. ``stress=1.0`` is a severe
        shift that should push several features past PSI 0.25.
    seed : RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    s = float(stress)

    age = np.clip(rng.normal(38, 12, n), 21, 75)
    # Income is log-normal; stress shifts the location down ~36% at s=1.
    income = rng.lognormal(mean=10.8 - 0.45 * s, sigma=0.5, size=n)
    tenure_months = np.clip(rng.exponential(48, n), 1, 360)
    # Revolving utilization in [0, 1]; stress skews it right.
    utilization = np.clip(rng.beta(2 + s, 5 - 2.5 * s, n), 0, 1)
    debt_to_income = np.clip(rng.beta(2, 6 - 2 * s, n) * 0.9, 0, 0.9)
    num_delinquencies = rng.poisson(0.3 + 0.9 * s, n).astype(float)
    credit_lines = np.clip(rng.poisson(6, n), 0, 40).astype(float)
    recent_inquiries = rng.poisson(1.0 + 1.5 * s, n).astype(float)

    X = np.column_stack(
        [
            income,
            debt_to_income,
            utilization,
            age,
            tenure_months,
            num_delinquencies,
            credit_lines,
            recent_inquiries,
        ]
    )

    # Ground-truth risk: interpretable linear terms + one interaction.
    z = (
        -3.9
        - 2.4 * (np.log(income) - 10.8)
        + 5.2 * utilization
        + 4.6 * debt_to_income
        + 1.1 * num_delinquencies
        + 0.7 * recent_inquiries
        - 0.02 * (age - 38)
        - 0.007 * tenure_months
        + 2.2 * utilization * debt_to_income
    )
    p = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, p)
    return X, y
