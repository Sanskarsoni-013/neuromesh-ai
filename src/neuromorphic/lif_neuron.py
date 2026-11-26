"""
Leaky Integrate-and-Fire (LIF) & Adaptive Neuromorphic Neuron Population.
Implements continuous biophysical membrane potential dynamics, refractory states,
threshold adaptation, and event-driven discrete spike generation.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class NeuronParameters:
    v_rest: float = -65.0      # Resting membrane potential (mV)
    v_reset: float = -70.0     # Reset potential after action potential (mV)
    v_threshold: float = -50.0 # Spike initiation threshold (mV)
    tau_m: float = 20.0        # Membrane time constant (ms)
    r_m: float = 10.0          # Membrane resistance (MOhm)
    c_m: float = 2.0           # Membrane capacitance (nF)
    tau_ref: float = 2.0       # Absolute refractory period (ms)
    tau_adaptation: float = 100.0 # Adaptation time constant (ms)
    adaptive_increment: float = 2.0 # Threshold adaptation jump (mV)


class LIFNeuronPopulation:
    """
    Vectorized Population of Leaky Integrate-and-Fire Neurons.
    Governed by:
        tau_m * dV/dt = -(V - V_rest) + R_m * I_syn(t)
    When V >= V_th:
        Emit spike s_i = 1, V = V_reset, lock in refractory period tau_ref.
    """

    def __init__(self, size: int, params: Optional[NeuronParameters] = None, seed: Optional[int] = 42):
        self.size = size
        self.p = params if params is not None else NeuronParameters()
        self.rng = np.random.RandomState(seed)

        # Dynamic state arrays
        self.v = np.full(size, self.p.v_rest, dtype=np.float64)
        self.refractory_timer = np.zeros(size, dtype=np.float64)
        self.adaptive_threshold = np.full(size, self.p.v_threshold, dtype=np.float64)

        # Statistics & telemetry
        self.spike_counts = np.zeros(size, dtype=np.int64)
        self.cum_energy_pj = 0.0  # Cumulative energy in picojoules (~1pJ per biological spike)
        self.history_v: List[np.ndarray] = []
        self.history_spikes: List[np.ndarray] = []

    def reset(self):
        """Resets all membrane potentials and timers to ground state."""
        self.v.fill(self.p.v_rest)
        self.refractory_timer.fill(0.0)
        self.adaptive_threshold.fill(self.p.v_threshold)
        self.spike_counts.fill(0)
        self.cum_energy_pj = 0.0
        self.history_v.clear()
        self.history_spikes.clear()

    def step(self, i_syn_na: np.ndarray, dt_ms: float = 1.0) -> np.ndarray:
        """
        Advances the neuron population by dt_ms milliseconds.
        i_syn_na: Input synaptic current per neuron in nanoamperes (nA).
        Returns: Boolean binary spike vector (True where action potential triggered).
        """
        # 1. Update refractory timers
        is_refractory = self.refractory_timer > 0.0
        self.refractory_timer = np.maximum(0.0, self.refractory_timer - dt_ms)

        # 2. Integrate subthreshold membrane potential for non-refractory neurons:
        # dv/dt = (-(v - v_rest) + r_m * i_syn) / tau_m
        active_mask = ~is_refractory
        leak = -(self.v[active_mask] - self.p.v_rest)
        input_drive = self.p.r_m * i_syn_na[active_mask]
        dv = (leak + input_drive) * (dt_ms / self.p.tau_m)
        self.v[active_mask] += dv

        # 3. Decay adaptive threshold back to baseline
        d_th = -(self.adaptive_threshold - self.p.v_threshold) * (dt_ms / self.p.tau_adaptation)
        self.adaptive_threshold += d_th

        # 4. Spike evaluation
        spikes = self.v >= self.adaptive_threshold

        # Reset spiking neurons and apply refractory locks
        if np.any(spikes):
            self.v[spikes] = self.p.v_reset
            self.refractory_timer[spikes] = self.p.tau_ref
            self.adaptive_threshold[spikes] += self.p.adaptive_increment
            self.spike_counts[spikes] += 1
            # Neuromorphic hardware consumes ~0.9 pJ per spike event
            self.cum_energy_pj += float(np.sum(spikes)) * 0.9

        return spikes

    @property
    def mean_firing_rate_hz(self) -> float:
        """Calculates instantaneous firing rate across population."""
        total_spikes = int(np.sum(self.spike_counts))
        return (total_spikes / max(1, self.size))

    def inject_noise_current(self, std_na: float = 0.5) -> np.ndarray:
        """Generates stochastic background synaptic noise (Brownian fluctuations)."""
        return self.rng.normal(0.0, std_na, size=self.size)
