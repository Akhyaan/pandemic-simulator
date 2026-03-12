"""
config.py — Simulation Configuration
All user inputs are validated and stored here as a single immutable dataclass.
This acts as the single source of truth for every module.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class TransmissionMode(str, Enum):
    AIRBORNE = "airborne"
    DROPLET = "droplet"
    CONTACT = "contact"
    FECAL_ORAL = "fecal_oral"


class PolicyType(str, Enum):
    NONE = "none"
    MASK_MANDATE = "mask_mandate"
    SCHOOL_CLOSURE = "school_closure"
    LOCKDOWN = "lockdown"
    TRAVEL_BAN = "travel_ban"
    SOCIAL_DISTANCING = "social_distancing"


@dataclass
class SimulationConfig:
    # --- Core Epidemiological Parameters ---
    r0: float = 2.5                        # Basic Reproduction Number
    infectious_dose: float = 0.3           # Dose-response threshold (0-1 scale)
    initial_infected: int = 5              # Seed infections at t=0
    population_size: int = 1000            # Total agents (nodes)

    # --- Transmission ---
    transmission_modes: List[TransmissionMode] = field(
        default_factory=lambda: [TransmissionMode.AIRBORNE]
    )
    contact_rate: float = 8.0              # Avg contacts per agent per day

    # --- Disease Timeline ---
    incubation_period_mean: float = 5.1    # Days (log-normal)
    incubation_period_std: float = 1.5
    infectious_period_mean: float = 6.0    # Days (gamma)
    infectious_period_std: float = 2.0

    # --- Mutation & Viral Dynamics ---
    mutation_rate: float = 0.001           # Probability per step of parameter drift
    mutation_severity: float = 0.05        # Max % change per mutation event

    # --- Behavioral Parameters ---
    compliance: float = 0.7               # 0 = no compliance, 1 = full compliance
    mobility_enabled: bool = True          # If False, travel edges are pruned

    # --- Population Structure ---
    population_density: float = 500.0     # People per km² (affects contact rate)
    superspreader_fraction: float = 0.05  # % of nodes that are high-degree hubs

    # --- Immunity ---
    prior_immunity: float = 0.0           # Fraction immune at t=0 (vaccination/natural)
    immunity_duration: int = 180          # Days before immunity wanes

    # --- Hospital System ---
    hospital_capacity: float = 0.02       # Fraction of pop that can be hospitalized
    base_cfr: float = 0.01               # Case Fatality Rate (baseline)

    # --- Simulation Control ---
    simulation_steps: int = 200           # Total timesteps (days)
    random_seed: int = 42

    # --- Interventions (applied mid-simulation) ---
    active_policies: List[PolicyType] = field(default_factory=list)
    policy_start_day: int = 30            # Day interventions kick in

    def __post_init__(self):
        """Validate all parameters on instantiation."""
        assert 0.0 < self.r0 <= 20.0, "R0 must be between 0 and 20"
        assert 0.0 <= self.infectious_dose <= 1.0, "Infectious dose must be [0,1]"
        assert self.initial_infected > 0, "Need at least 1 infected node"
        assert self.population_size >= 100, "Population too small for meaningful simulation"
        assert 0.0 <= self.compliance <= 1.0, "Compliance must be [0,1]"
        assert 0.0 <= self.prior_immunity <= 1.0, "Prior immunity must be [0,1]"
        assert 0.0 <= self.superspreader_fraction <= 0.5, "Superspreader fraction must be [0,0.5]"
        assert 0.0 < self.base_cfr < 1.0, "CFR must be between 0 and 1"
        assert self.hospital_capacity > 0, "Hospital capacity must be positive"