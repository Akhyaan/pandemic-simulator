"""
engine/math_utils.py — Epidemiological Mathematics (v4 — correct calibration)

Beta calibration (final correct approach):
  R0 is defined as secondary infections per case in a FULLY SUSCEPTIBLE population.
  On any network with a dose-response transmission model:

      R0 = P_per_contact(beta) * k_mean * D
      P_per_contact = 1 - exp(-beta * mean_w * mean_vl / dose)

  Inverting: beta = -ln(1 - R0/(k_mean*D)) * dose / (mean_w * mean_vl)

  Immunity dampening (Reff = R0 * (1 - prior_immunity)) is structural:
  immune agents are blocked by is_susceptible during transmission.
  We calibrate to R0, not Reff.
"""

import math
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist


# ------------------------------------------------------------------ #
#  Infection Probability                                               #
# ------------------------------------------------------------------ #

def infection_probability(
    beta: float, edge_weight: float, viral_load: float,
    target_immunity: float, infectious_dose: float,
) -> float:
    """Exponential dose-response: P = (1-immunity) * (1 - exp(-beta*w*vl/dose))"""
    if target_immunity >= 0.99:
        return 0.0
    dose = beta * edge_weight * viral_load
    raw = 1.0 - math.exp(-dose / max(infectious_dose, 0.01))
    return float(np.clip(raw * (1.0 - target_immunity), 0.0, 1.0))


def calibrate_beta(
    r0: float,
    infectious_period: float,
    infectious_dose: float,
    mean_edge_weight: float,
    mean_viral_load: float,
    k_mean: float,
) -> float:
    """
    Analytically correct beta for any network + dose-response model.

    Derivation:
        R0 = P_eff * k_mean * D
        P_eff = 1 - exp(-beta * mean_w * mean_vl / dose)
        => beta = -ln(1 - R0/(k_mean*D)) * dose / (mean_w * mean_vl)

    Accounts for:
      - Graph mean degree (k_mean)
      - Dose-response nonlinearity
      - Average edge weight
      - Average viral load over infectious period
    """
    if k_mean <= 0 or mean_edge_weight <= 0 or mean_viral_load <= 0:
        return r0 / (8.0 * infectious_period)

    p_needed = float(np.clip(r0 / (k_mean * infectious_period), 1e-6, 0.999))
    beta = -math.log(1.0 - p_needed) * infectious_dose / (mean_edge_weight * mean_viral_load)
    return float(np.clip(beta, 0.0001, 1.0))


def beta_from_r0(r0, infectious_period, contact_rate, degree_sequence=None):
    """Fallback simple formula (used only if calibrate_beta() cannot run)."""
    k = float(np.mean(degree_sequence)) if degree_sequence else contact_rate
    return r0 / (k * infectious_period)


# ------------------------------------------------------------------ #
#  Viral Load Curve                                                    #
# ------------------------------------------------------------------ #

def compute_viral_load_curve(infectious_period: int) -> np.ndarray:
    """
    Right-skewed gamma shedding curve. Peak at day ~2-3, slow decline.
    Source: He et al. Nature Medicine 2020. Normalized to max=1.0.
    """
    if infectious_period <= 1:
        return np.array([1.0])
    shape, scale = 2.5, infectious_period / (2.5 * 2.5)
    days = np.arange(1, infectious_period + 1, dtype=float)
    raw = gamma_dist.pdf(days, a=shape, scale=scale)
    return raw / raw.max() if raw.max() > 0 else np.ones(infectious_period)


# ------------------------------------------------------------------ #
#  Parameter Distributions                                             #
# ------------------------------------------------------------------ #

def sample_incubation_period(mean: float, std: float, rng: np.random.Generator) -> int:
    mu = math.log(mean ** 2 / math.sqrt(std ** 2 + mean ** 2))
    sigma = math.sqrt(math.log(1 + (std / mean) ** 2))
    return max(1, int(round(rng.lognormal(mean=mu, sigma=sigma))))


def sample_infectious_period(mean: float, std: float, rng: np.random.Generator) -> int:
    shape = (mean / std) ** 2
    scale = (std ** 2) / mean
    return max(1, int(round(rng.gamma(shape=shape, scale=scale))))


def sample_comorbidity(rng: np.random.Generator) -> float:
    return float(rng.beta(1, 5))


# ------------------------------------------------------------------ #
#  Effective Reproduction Number                                        #
# ------------------------------------------------------------------ #

def calculate_rt(
    transmission_events: pd.DataFrame, window: int = 7, min_cases: int = 10,
) -> pd.DataFrame:
    if transmission_events.empty:
        return pd.DataFrame(columns=["step", "rt", "rt_lower", "rt_upper"])

    secondary_counts = (
        transmission_events.groupby("infector_id")["infectee_id"]
        .count().reset_index()
        .rename(columns={"infectee_id": "secondary_count"})
    )
    infector_times = (
        transmission_events.groupby("infector_id")["step"]
        .min().reset_index().rename(columns={"step": "infection_day"})
    )
    secondary_counts = secondary_counts.merge(infector_times, on="infector_id")

    results = []
    max_step = int(transmission_events["step"].max())
    for t in range(window, max_step + 1):
        wd = secondary_counts[
            secondary_counts["infection_day"].between(t - window, t)
        ]["secondary_count"]
        if len(wd) < min_cases:
            continue
        boot = np.array([wd.sample(len(wd), replace=True).mean() for _ in range(500)])
        results.append({
            "step": t, "rt": round(float(wd.mean()), 3),
            "rt_lower": round(float(np.percentile(boot, 2.5)), 3),
            "rt_upper": round(float(np.percentile(boot, 97.5)), 3),
        })
    return pd.DataFrame(results)


# ------------------------------------------------------------------ #
#  Summary Metrics                                                     #
# ------------------------------------------------------------------ #

def calculate_yll(dead_agents_ages: List[int], life_expectancy: int = 75) -> float:
    return float(sum(max(0, life_expectancy - age) for age in dead_agents_ages))

def calculate_cfr(total_deaths: int, total_confirmed_cases: int) -> float:
    return 0.0 if total_confirmed_cases == 0 else total_deaths / total_confirmed_cases

def calculate_ifr(total_deaths: int, total_infected: int) -> float:
    return 0.0 if total_infected == 0 else total_deaths / total_infected

def calculate_hospital_demand(active_cases: int, hospitalization_rate: float = 0.05) -> int:
    return int(active_cases * hospitalization_rate)

def compute_intervention_impact(baseline: pd.DataFrame, intervention: pd.DataFrame) -> Dict:
    bp = int(baseline.loc[baseline["active_cases"].idxmax(), "step"])
    ip = int(intervention.loc[intervention["active_cases"].idxmax(), "step"])
    return {
        "cases_averted": int(baseline["cumulative_infections"].iloc[-1] - intervention["cumulative_infections"].iloc[-1]),
        "deaths_averted": int(baseline["cumulative_deaths"].iloc[-1] - intervention["cumulative_deaths"].iloc[-1]),
        "peak_delay_days": ip - bp,
        "peak_hospital_reduction": float(
            (baseline["active_cases"].max() - intervention["active_cases"].max())
            / max(1, baseline["active_cases"].max())
        ),
    }

def mutation_drift(beta, mutation_rate, mutation_severity, rng):
    if rng.random() < mutation_rate:
        direction = 1 if rng.random() < 0.6 else -1
        delta = beta * mutation_severity * rng.random()
        beta = float(np.clip(beta + direction * delta, 0.0001, 0.5))
    return beta