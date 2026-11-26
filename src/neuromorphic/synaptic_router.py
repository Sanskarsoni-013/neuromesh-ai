"""
Neuromorphic Synaptic Crossbar & Event-Driven Spike Router.
Connects multi-layer spiking populations with axonal propagation delays,
sparse excitatory/inhibitory conductance, and event queues.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np
from .lif_neuron import LIFNeuronPopulation
from .stdp_plasticity import STDPPlasticityEngine


@dataclass
class SpikePacket:
    source_layer: str
    target_layer: str
    timestamp_ms: float
    spike_indices: np.ndarray  # Indices of firing neurons


class SynapticCrossbarRouter:
    """
    Event-driven routing mesh connecting multiple neuron populations.
    Handles:
    - Axonal delays via temporal ring queues
    - Dynamic STDP weight adaptation
    - Excitatory (AMPA) vs Inhibitory (GABA) current synthesis
    """

    def __init__(
        self,
        name: str,
        pre_pop: LIFNeuronPopulation,
        post_pop: LIFNeuronPopulation,
        axonal_delay_steps: int = 2,
        inhibitory_ratio: float = 0.20,
        enable_plasticity: bool = True,
        seed: Optional[int] = 42
    ):
        self.name = name
        self.pre_pop = pre_pop
        self.post_pop = post_pop
        self.delay_steps = max(1, axonal_delay_steps)
        self.enable_plasticity = enable_plasticity

        # Initialize STDP plasticity engine
        self.plasticity = STDPPlasticityEngine(
            num_pre=pre_pop.size,
            num_post=post_pop.size,
            seed=seed
        )

        # Designate excitatory vs inhibitory pre-synaptic neurons (Dale's Principle: 80% E, 20% I)
        rng = np.random.RandomState(seed)
        num_inhibitory = int(round(pre_pop.size * inhibitory_ratio))
        self.neuron_signs = np.ones(pre_pop.size, dtype=np.float64)
        if num_inhibitory > 0:
            inhibitory_idx = rng.choice(pre_pop.size, size=num_inhibitory, replace=False)
            self.neuron_signs[inhibitory_idx] = -1.0

        # Delay queue for axonal transmission
        self.delay_buffer: Deque[np.ndarray] = deque(
            [np.zeros(pre_pop.size, dtype=bool) for _ in range(self.delay_steps)],
            maxlen=self.delay_steps
        )

        self.transmitted_spikes = 0

    def forward(self, pre_spikes: np.ndarray, post_spikes: Optional[np.ndarray] = None, dt_ms: float = 1.0) -> np.ndarray:
        """
        Routes pre-synaptic spikes through axonal delay and synaptic crossbar.
        Returns: Input current i_syn in nanoamperes (nA) injected into post_pop.
        """
        # 1. Enqueue current pre-synaptic spikes
        self.delay_buffer.append(pre_spikes.copy())
        # 2. Dequeue delayed spikes arriving at post-synaptic dendritic tree
        delayed_spikes = self.delay_buffer.popleft()
        self.transmitted_spikes += int(np.sum(delayed_spikes))

        # 3. Compute synaptic current: I = sum_i (sign_i * W_ij * s_i) * scale
        # Effective signed spike activations
        signed_activations = delayed_spikes.astype(np.float64) * self.neuron_signs
        # Synaptic current calculation: (1 x num_pre) @ (num_pre x num_post) = (num_post)
        i_syn_na = signed_activations @ self.plasticity.weights

        # 4. Update STDP learning rule if enabled and post_spikes available
        if self.enable_plasticity and post_spikes is not None:
            self.plasticity.update(delayed_spikes, post_spikes, dt_ms=dt_ms)

        return i_syn_na
