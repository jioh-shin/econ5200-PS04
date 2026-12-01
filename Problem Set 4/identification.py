"""Three identification strategies behind one interface (ECON 5200 PS4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust

# your estimator for selection on observables
def adjust_effect(df: pd.DataFrame, outcome: str,
                  treatment: str, covariates: list[str]) -> dict:
    """Estimate the treatment effect using covariate adjustment."""
    fit = smf.ols(f"{outcome} ~ " + " + ".join([treatment] + list(covariates)), data=df).fit()

    return {"estimate": float(fit.params[treatment]), "se": float(fit.bse[treatment]), "n": int(fit.nobs)}

# your IV estimator (distance as the instrument)
def iv_effect(df: pd.DataFrame, outcome: str,
              treatment: str, instrument: str,
              covariates: list[str]) -> dict:
    """Estimate the complier effect using 2SLS."""
    formula = f"{outcome} ~ 1"

    if covariates:
        formula += " + " + " + ".join(covariates)
    formula += f" + [{treatment} ~ {instrument}]"
    fit = IV2SLS.from_formula(formula, data=df).fit()
    return {"estimate": float(fit.params[treatment]), "se": float(fit.std_errors[treatment]), "n": int(fit.nobs)}

# your fuzzy RD estimator (the eligibility cutoff)
def rd_effect(df: pd.DataFrame, outcome: str,
              treatment: str, running: str,
              cutoff: float = 0,
              bandwidth: float | None = None) -> dict:
    """Estimate the local complier effect at the cutoff."""
    fit = rdrobust(y=df[outcome], x=df[running],c=cutoff, fuzzy=df[treatment], h=bandwidth)

    return {"estimate": float(fit.coef.loc["Bias-Corrected", "Coeff"]), "se": float(fit.se.loc["Robust", "Std. Err."]), "n": int(sum(fit.N_h))}

def recovers(result: dict, truth: float, k: float = 4) -> bool:
    """Check whether the estimate is within k SEs of the truth."""
    return abs(result["estimate"] - truth) <= k * result["se"]

def world_observed(seed: int, n: int = 5000,
                   effect: float = 1.2) -> pd.DataFrame:
    """Simulate a world where selection on observables holds."""
    r = np.random.default_rng(seed)
    age = r.normal(50, 15, n)
    rating = r.uniform(0, 100, n)
    took = (0.03 * (age - 50) - 0.02 * (rating - 50)
            + r.normal(0, 1, n) > 0).astype(int)
    temp = (15 + 0.1 * rating - 0.01 * age
            + effect * took + r.normal(0, 1, n))
    return pd.DataFrame({"age": age, "rating": rating, "took": took, "temp": temp})

def world_iv(seed: int, n: int = 5000,
             effect: float = 0.7) -> pd.DataFrame:
    """Simulate a world with a valid instrument."""
    r = np.random.default_rng(seed)
    skill = r.normal(0, 1, n)
    demo = r.binomial(1, 0.5, n)
    drip = (-0.2 + 0.9 * skill + 1.0 * demo
            + r.normal(0, 1, n) > 0).astype(int)
    tonnes = (3 + 0.5 * skill + effect * drip
              + r.normal(0, 0.5, n))
    return pd.DataFrame({"skill": skill, "demo": demo, "drip": drip, "tonnes": tonnes})

def world_rd(seed: int, n: int = 5000,
             effect: float = 2.0) -> pd.DataFrame:
    """Simulate a world where fuzzy RD assumptions hold."""
    r = np.random.default_rng(seed)

    dist = r.uniform(-5, 5, n)
    eligible = (dist >= 0).astype(int)
    motivation = r.normal(0, 1, n)

    enrolled = (-0.2 + 0.8 * motivation + 1.5 * eligible
                + r.normal(0, 1, n) > 0).astype(int)

    earnings = (15 + 0.5 * dist + motivation
                + effect * enrolled + r.normal(0, 1, n))

    return pd.DataFrame({"dist": dist, "enrolled": enrolled, "earnings": earnings})

if __name__ == "__main__":

    adj_hits = [recovers(adjust_effect(world_observed(s), "temp", "took", ["age", "rating"]), 1.2) for s in range(20)]
    iv_hits = [recovers(iv_effect(world_iv(s), "tonnes", "drip", "demo", []), 0.7) for s in range(20)]
    rd_hits = [recovers(rd_effect(world_rd(s), "earnings", "enrolled", "dist"), 2.0) for s in range(20)]

    assert all(adj_hits)
    assert all(iv_hits)
    assert all(rd_hits)

    ols_there = recovers(adjust_effect(world_iv(0), "tonnes", "drip", []), 0.7)

    assert not ols_there

    print(f"Adjustment: {sum(adj_hits)} of 20 seeds")
    print(f"IV: {sum(iv_hits)} of 20 seeds")
    print(f"RD: {sum(rd_hits)} of 20 seeds")
    print(f"OLS on the IV world recovers truth: {ols_there}")
