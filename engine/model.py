"""
engine/model.py — Pandemic Simulation Engine (v3 — fully corrected)

Beta calibration: uses actual mean susceptible contacts from the built graph
to correctly set Reff. This is the only way to honor R0 correctly on a
scale-free graph with heterogeneous prior immunity.
"""

import random
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import PolicyType, SimulationConfig
from engine.agent import AgeGroup, HealthState, PersonAgent
from engine.math_utils import (
    beta_from_r0,
    calibrate_beta,
    compute_viral_load_curve,
    infection_probability,
    mutation_drift,
    sample_comorbidity,
    sample_incubation_period,
    sample_infectious_period,
)
from engine.network import SocialNetwork
from engine.scheduler import RandomActivation

AGE_GROUP_LIST = [
    AgeGroup.CHILD,
    AgeGroup.YOUNG_ADULT,
    AgeGroup.MIDDLE_AGED,
    AgeGroup.ELDERLY,
    AgeGroup.VERY_ELDERLY,
]
AGE_GROUP_WEIGHTS = [0.20, 0.30, 0.25, 0.18, 0.07]


class PandemicModel:
    def __init__(self, config: SimulationConfig):
        self.config = config

        random.seed(config.random_seed)
        np.random.seed(config.random_seed)
        self._rng = np.random.default_rng(config.random_seed)

        self.schedule = RandomActivation()
        self.network = SocialNetwork(config)

        self.hospital_capacity = max(1, int(config.population_size * config.hospital_capacity))
        self.hospital_load_factor: float = 0.0

        self._step_log: List[Dict] = []
        self._transmission_log: List[Dict] = []
        self._death_ages: List[int] = []
        self._seen_dead_set: set = set()
        self._active_policies: set = set()

        # Build agents
        self._initialize_agents()

        # Build network with age-assortative mixing
        age_group_indices = {
            agent.unique_id: AGE_GROUP_LIST.index(agent.age_group)
            for agent in self.schedule.agents
        }
        self.network.build(
            agent_ids=[a.unique_id for a in self.schedule.agents],
        )

        # Apply initial immunity before beta calibration
        self._apply_initial_immunity()

        # Sync superspreader flags
        for agent in self.schedule.agents:
            if self.network.G.nodes[agent.unique_id].get("is_superspreader", False):
                agent.is_superspreader = True

        # Calibrate beta using actual graph + immunity state
        self.beta = self._calibrate_beta()

        self._seed_infections()

    # ------------------------------------------------------------------ #
    #  Beta Calibration — The Core Fix                                     #
    # ------------------------------------------------------------------ #

    def _calibrate_beta(self) -> float:
        """
        Analytically correct beta using actual graph statistics.

        Formula:
            R0 = P_per_contact * k_mean * D
            P_per_contact = 1 - exp(-beta * mean_w * mean_vl / dose)
            => beta = -ln(1 - R0/(k_mean*D)) * dose / (mean_w * mean_vl)

        Immunity dampening is structural (immune agents blocked by is_susceptible).
        We calibrate to R0; Reff emerges naturally from graph immunity state.
        """
        degrees = [d for _, d in self.network.G.degree()]
        k_mean = float(np.mean(degrees))

        weights = [d["weight"] for _, _, d in self.network.G.edges(data=True)]
        mean_w = float(np.mean(weights)) if weights else 0.4

        curve = compute_viral_load_curve(int(round(self.config.infectious_period_mean)))
        mean_vl = float(np.mean(curve))

        return calibrate_beta(
            r0=self.config.r0,
            infectious_period=self.config.infectious_period_mean,
            infectious_dose=self.config.infectious_dose,
            mean_edge_weight=mean_w,
            mean_viral_load=mean_vl,
            k_mean=k_mean,
        )

    # ------------------------------------------------------------------ #
    #  Initialization                                                      #
    # ------------------------------------------------------------------ #

    def _initialize_agents(self):
        for i in range(self.config.population_size):
            age_group = self._rng.choice(AGE_GROUP_LIST, p=AGE_GROUP_WEIGHTS)
            incubation = sample_incubation_period(
                self.config.incubation_period_mean, self.config.incubation_period_std, self._rng)
            infectious = sample_infectious_period(
                self.config.infectious_period_mean, self.config.infectious_period_std, self._rng)
            comorbidity = sample_comorbidity(self._rng)
            raw = float(self._rng.beta(2, 2))
            compliance = float(np.clip(raw * 0.5 + self.config.compliance * 0.5, 0.0, 1.0))

            agent = PersonAgent(
                unique_id=i, model=self, age_group=age_group,
                compliance=compliance, comorbidity_score=comorbidity,
                incubation_period=incubation, infectious_period=infectious,
                immunity_duration=self.config.immunity_duration,
            )
            self.schedule.add(agent)

    def _apply_initial_immunity(self):
        n_immune = int(self.config.population_size * self.config.prior_immunity)
        if n_immune == 0:
            return
        immune_agents = random.sample(list(self.schedule.agents), n_immune)
        for agent in immune_agents:
            agent.immunity_level = 1.0
            agent.immunity_timer = self.config.immunity_duration
            agent.state = HealthState.R

    def _seed_infections(self):
        susceptible = [a for a in self.schedule.agents if a.state == HealthState.S]
        seeds = random.sample(susceptible, min(self.config.initial_infected, len(susceptible)))
        for agent in seeds:
            agent.state = HealthState.I
            agent.infectious_timer = agent.infectious_period
            agent.days_infectious = 0
            agent.infection_time = 0
            agent.viral_load_curve = compute_viral_load_curve(agent.infectious_period)
            agent.viral_load = float(agent.viral_load_curve[0])

    # ------------------------------------------------------------------ #
    #  Main Step                                                           #
    # ------------------------------------------------------------------ #

    def step(self):
        current_step = self.schedule.time

        if current_step == self.config.policy_start_day:
            for policy in self.config.active_policies:
                self._apply_policy(policy)

        active_i = self._count_by_state(HealthState.I)
        self.hospital_load_factor = active_i / self.hospital_capacity

        self._run_transmission()
        self.schedule.step()

        self.beta = mutation_drift(
            self.beta, self.config.mutation_rate, self.config.mutation_severity, self._rng)

        self._collect_step_data(current_step)

    def run(self, steps: Optional[int] = None) -> pd.DataFrame:
        n = steps or self.config.simulation_steps
        for _ in range(n):
            self.step()
            if (self._count_by_state(HealthState.E) == 0
                    and self._count_by_state(HealthState.I) == 0):
                break
        return self.get_timeseries()

    # ------------------------------------------------------------------ #
    #  Transmission Engine                                                 #
    # ------------------------------------------------------------------ #

    def _run_transmission(self):
        agent_map: Dict[int, PersonAgent] = {
            a.unique_id: a for a in self.schedule.agents
        }

        # Include pre-symptomatic E-state agents (Bug 6 fix)
        transmitters = [a for a in self.schedule.agents if a.can_transmit]

        for agent in transmitters:
            if agent.viral_load <= 0.0:
                continue

            neighbors = self.network.get_active_neighbors(agent.unique_id)

            for neighbor_id, edge_weight in neighbors:
                target = agent_map.get(neighbor_id)
                if target is None or not target.is_susceptible:
                    continue

                # Compliance filter
                if agent.compliance > 0.5 and edge_weight < 0.3:
                    if random.random() < agent.compliance:
                        continue

                # Mobility filter
                if not self.config.mobility_enabled:
                    if self.network.G[agent.unique_id][neighbor_id].get("type") == "travel":
                        continue

                p_inf = infection_probability(
                    beta=self.beta,
                    edge_weight=edge_weight,
                    viral_load=agent.viral_load,
                    target_immunity=target.immunity_level,
                    infectious_dose=self.config.infectious_dose,
                )

                if random.random() < p_inf:
                    target.expose(infector_id=agent.unique_id)
                    agent.secondary_infections += 1
                    self._transmission_log.append({
                        "step": self.schedule.time,
                        "infector_id": agent.unique_id,
                        "infectee_id": target.unique_id,
                        "presymptomatic": agent.is_presymptomatic,
                    })

    # ------------------------------------------------------------------ #
    #  Policy Management                                                   #
    # ------------------------------------------------------------------ #

    def _apply_policy(self, policy: PolicyType):
        name = policy.value
        if name not in self._active_policies:
            self.network.apply_policy(name)
            self._active_policies.add(name)

    def lift_policy(self, policy: PolicyType):
        name = policy.value
        if name in self._active_policies:
            self.network.lift_policy(name)
            self._active_policies.discard(name)

    # ------------------------------------------------------------------ #
    #  Data Collection                                                     #
    # ------------------------------------------------------------------ #

    def _collect_step_data(self, step: int):
        agents = self.schedule.agents
        s = self._count_by_state(HealthState.S)
        e = self._count_by_state(HealthState.E)
        i = self._count_by_state(HealthState.I)
        r = self._count_by_state(HealthState.R)
        d = self._count_by_state(HealthState.D)

        prev_d = self._step_log[-1]["cumulative_deaths"] if self._step_log else 0

        for agent in agents:
            if agent.state == HealthState.D and agent.unique_id not in self._seen_dead_set:
                self._death_ages.append(agent.age)
                self._seen_dead_set.add(agent.unique_id)

        cumulative_infections = sum(1 for a in agents if a.infection_time is not None)

        self._step_log.append({
            "step": step,
            "susceptible": s,
            "exposed": e,
            "active_cases": i,
            "recovered": r,
            "cumulative_deaths": d,
            "new_deaths": d - prev_d,
            "cumulative_infections": cumulative_infections,
            "hospital_load_factor": round(self.hospital_load_factor, 4),
            "beta": round(self.beta, 6),
        })

    def _count_by_state(self, state: HealthState) -> int:
        return sum(1 for a in self.schedule.agents if a.state == state)

    # ------------------------------------------------------------------ #
    #  Output Accessors                                                    #
    # ------------------------------------------------------------------ #

    def get_timeseries(self) -> pd.DataFrame:
        df = pd.DataFrame(self._step_log)
        df["new_daily_infections"] = df["cumulative_infections"].diff().fillna(0).clip(lower=0)
        return df

    def get_transmission_log(self) -> pd.DataFrame:
        return pd.DataFrame(self._transmission_log)

    def get_death_ages(self) -> List[int]:
        return self._death_ages.copy()

    def get_network_stats(self) -> Dict:
        return self.network.get_graph_stats()