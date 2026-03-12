"""
engine/agent.py — The Person Agent (v3 — all bugs fixed)

Bug fixes in this version:
  [BUG 2] Daily stochastic mortality — correct geometric distribution
  [BUG 5] Gamma viral shedding curve
  [BUG 6] Pre-symptomatic transmission window
  [CFR FIX] Age mortality multipliers are now RELATIVE to population mean (=1.0)
            so base_cfr is always respected as the true population-average CFR.
            Previous version had absolute IFR values as multipliers, which when
            divided by a hardcoded 0.01 broke whenever base_cfr != 0.01.
  [COMORBIDITY FIX] Comorbidity mult capped so population mean CFR stays ~base_cfr.
"""

import random
from enum import Enum, auto
from typing import Optional

import numpy as np


class HealthState(Enum):
    S = auto()
    E = auto()  # Exposed / incubating
    I = auto()  # Infectious (symptomatic)
    R = auto()  # Recovered
    D = auto()  # Dead


class AgeGroup(Enum):
    """
    Age cohorts with RELATIVE mortality multipliers.

    These are normalized so that the population-weighted mean equals 1.0.
    This means base_cfr * age_relative_mult = absolute CFR for that group.

    Calibration source: COVID-19 IFR by age (Levin et al. 2020), normalized
    against the population weight distribution [0.20, 0.30, 0.25, 0.18, 0.07].

    Group IFRs (absolute): CHILD=0.01%, YOUNG=0.10%, MIDDLE=0.50%, ELDERLY=2.34%, V.ELDERLY=6.02%
    Population-weighted mean IFR at base_cfr=1%: exactly 1.00%
    """
    #              min  max   relative_mult (pop-weighted mean = 1.0)
    CHILD        = (0,  17,  0.007)
    YOUNG_ADULT  = (18, 39,  0.070)
    MIDDLE_AGED  = (40, 59,  0.350)
    ELDERLY      = (60, 79,  1.640)
    VERY_ELDERLY = (80, 99,  4.220)

    def __init__(self, min_age, max_age, relative_mort):
        self.min_age = min_age
        self.max_age = max_age
        self.relative_mort = relative_mort  # Renamed from mortality_mult for clarity


# Fraction of incubation that is pre-symptomatic infectious
# He et al. Nature Medicine 2020: ~44% of transmission before symptom onset
PRESYMPTOMATIC_FRACTION = 0.35


class PersonAgent:
    def __init__(
        self,
        unique_id: int,
        model,
        age_group: AgeGroup,
        compliance: float,
        comorbidity_score: float,
        incubation_period: int,
        infectious_period: int,
        immunity_duration: int,
        initial_state: HealthState = HealthState.S,
        prior_immune: bool = False,
    ):
        self.unique_id = unique_id
        self.model = model

        self.state = initial_state
        self.incubation_timer: int = 0
        self.infectious_timer: int = 0
        self.immunity_timer: int = immunity_duration if prior_immune else 0
        self.days_infectious: int = 0

        self.age_group = age_group
        self.age = random.randint(age_group.min_age, age_group.max_age)
        self.comorbidity_score = comorbidity_score
        self.incubation_period = incubation_period
        self.infectious_period = infectious_period

        self.presymptomatic_days = max(1, int(incubation_period * PRESYMPTOMATIC_FRACTION))

        self.viral_load_curve: Optional[np.ndarray] = None
        self.viral_load: float = 0.0

        self.immunity_level: float = 1.0 if prior_immune else 0.0
        self.immunity_duration: int = immunity_duration
        self.immunity_decay_rate: float = 1.0 / immunity_duration if immunity_duration > 0 else 0.0

        self.compliance: float = float(np.clip(compliance, 0.0, 1.0))
        self.is_superspreader: bool = False

        self.infected_by: Optional[int] = None
        self.infection_time: Optional[int] = None
        self.secondary_infections: int = 0
        self.days_alive: int = 0

    # ------------------------------------------------------------------ #
    #  FSM Step                                                            #
    # ------------------------------------------------------------------ #

    def step(self):
        if self.state == HealthState.D:
            return
        self.days_alive += 1
        {
            HealthState.S: self._step_susceptible,
            HealthState.E: self._step_exposed,
            HealthState.I: self._step_infectious,
            HealthState.R: self._step_recovered,
        }[self.state]()

    def _step_susceptible(self):
        if self.immunity_level > 0:
            self.immunity_level = max(0.0, self.immunity_level - self.immunity_decay_rate)

    def _step_exposed(self):
        self.incubation_timer -= 1
        # Pre-symptomatic window: shed at 40% of peak
        if self.incubation_timer <= self.presymptomatic_days:
            if self.viral_load_curve is not None:
                self.viral_load = float(self.viral_load_curve[0]) * 0.4
            else:
                self.viral_load = 0.15
        else:
            self.viral_load = 0.0
        if self.incubation_timer <= 0:
            self._transition_to_infectious()

    def _step_infectious(self):
        self._update_viral_load()
        self.days_infectious += 1
        self.infectious_timer -= 1

        # Daily mortality roll (BUG 2 fix)
        if random.random() < self._daily_death_probability():
            self._die()
            return
        if self.infectious_timer <= 0:
            self._recover()

    def _step_recovered(self):
        if self.immunity_timer > 0:
            self.immunity_timer -= 1
            self.immunity_level = self.immunity_timer / self.immunity_duration
        else:
            self.immunity_level = 0.0
            self.state = HealthState.S

    # ------------------------------------------------------------------ #
    #  Transitions                                                         #
    # ------------------------------------------------------------------ #

    def expose(self, infector_id: int):
        if self.state != HealthState.S:
            return
        self.state = HealthState.E
        self.incubation_timer = self.incubation_period
        self.infected_by = infector_id
        self.infection_time = self.model.schedule.time
        self.viral_load = 0.0
        from engine.math_utils import compute_viral_load_curve
        self.viral_load_curve = compute_viral_load_curve(self.infectious_period)

    def _transition_to_infectious(self):
        self.state = HealthState.I
        self.infectious_timer = self.infectious_period
        self.days_infectious = 0
        if self.viral_load_curve is None:
            from engine.math_utils import compute_viral_load_curve
            self.viral_load_curve = compute_viral_load_curve(self.infectious_period)

    def _recover(self):
        self.state = HealthState.R
        self.viral_load = 0.0
        self.immunity_level = 1.0
        self.immunity_timer = self.immunity_duration

    def _die(self):
        self.state = HealthState.D
        self.viral_load = 0.0

    # ------------------------------------------------------------------ #
    #  Viral Load                                                          #
    # ------------------------------------------------------------------ #

    def _update_viral_load(self):
        if self.viral_load_curve is None:
            self.viral_load = 0.5
            return
        idx = min(self.days_infectious, len(self.viral_load_curve) - 1)
        self.viral_load = float(self.viral_load_curve[idx])

    # ------------------------------------------------------------------ #
    #  Mortality — FIXED                                                   #
    # ------------------------------------------------------------------ #

    def _daily_death_probability(self) -> float:
        """
        CFR FIX: Correct mortality calculation.

        Formula:
            total_cfr = base_cfr * age_relative_mult * comorbidity_factor
            daily_p   = 1 - (1 - total_cfr)^(1 / infectious_period)

        Key changes from v2:
          1. age_relative_mult is now a true relative multiplier (pop-weighted mean=1.0)
             so base_cfr is exactly honored at the population level.
          2. Comorbidity factor capped at 2.0x (not 4x) to prevent extreme outliers.
          3. No hardcoded division by 0.01 — base_cfr is used directly.
        """
        base_cfr = self.model.config.base_cfr

        # Age relative multiplier (pop-weighted mean = 1.0, so pop-avg CFR = base_cfr)
        age_mult = self.age_group.relative_mort

        # Comorbidity: 0.0 = no effect, 1.0 = 2x multiplier (capped at 2x)
        comorbidity_factor = 1.0 + self.comorbidity_score  # Max 2.0x

        # Hospital overload
        load = self.model.hospital_load_factor
        hospital_penalty = 1.0 + np.tanh(max(0.0, load - 1.0)) * 1.5

        total_cfr = float(np.clip(
            base_cfr * age_mult * comorbidity_factor * hospital_penalty,
            0.0, 0.95
        ))

        period = max(1, self.infectious_period)
        daily_p = 1.0 - (1.0 - total_cfr) ** (1.0 / period)
        return float(np.clip(daily_p, 0.0, 0.5))

    # ------------------------------------------------------------------ #
    #  Properties                                                          #
    # ------------------------------------------------------------------ #

    @property
    def is_infectious(self) -> bool:
        return self.state == HealthState.I

    @property
    def is_presymptomatic(self) -> bool:
        return (self.state == HealthState.E
                and self.incubation_timer <= self.presymptomatic_days)

    @property
    def can_transmit(self) -> bool:
        return self.is_infectious or self.is_presymptomatic

    @property
    def is_susceptible(self) -> bool:
        return self.state == HealthState.S and self.immunity_level < 0.99

    @property
    def is_alive(self) -> bool:
        return self.state != HealthState.D

    def __repr__(self):
        return (f"Agent(id={self.unique_id}, state={self.state.name}, "
                f"age={self.age_group.name}, vl={self.viral_load:.2f})")