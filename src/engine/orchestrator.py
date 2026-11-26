"""
Unified NeuroMesh Orchestrator Engine.
Integrates Multi-Layer Neuromorphic LIF Populations, Event-Driven Crossbar Routers,
Continuous STDP Learning, Quantum Transverse-Field Annealing, and Swarm Consensus.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..neuromorphic.lif_neuron import LIFNeuronPopulation, NeuronParameters
from ..neuromorphic.synaptic_router import SynapticCrossbarRouter
from ..neuromorphic.stdp_plasticity import STDPParameters
from ..quantum.ising_annealer import QuantumIsingAnnealer, AnnealingSchedule
from ..swarm.cognitive_agent import CognitiveAgent, AgentRole
from ..swarm.consensus_protocol import ProofOfSpikeConsensus, ConsensusState


@dataclass
class MeshTelemetrySnapshot:
    step: int
    sim_time_ms: float
    total_spikes: int
    mean_firing_rate_hz: float
    energy_consumed_pj: float
    synaptic_ops_count: int
    quantum_energy: float
    swarm_coherence_r: float
    is_swarm_consensus: bool
    weights_mean: float
    active_neurons_ratio: float


class NeuroMeshEngine:
    """
    World-Scale Neuromorphic Spiking Intelligence & Quantum-Swarm Engine.
    Coordinates:
    - 3-Layer Spiking Architecture: Sensory (Layer 1) -> Association (Layer 2) -> Motor (Layer 3)
    - Synaptic Plasticity Crossbar with STDP
    - Quantum Transverse-Field Annealer for graph partitioning & task allocation
    - 5-Agent Cognitive Swarm with Kuramoto phase consensus
    """

    def __init__(
        self,
        sensory_size: int = 64,
        association_size: int = 128,
        motor_size: int = 32,
        seed: Optional[int] = 42
    ):
        self.step_idx = 0
        self.sim_time_ms = 0.0

        # 1. Neuromorphic Spiking Populations
        self.l1_sensory = LIFNeuronPopulation(sensory_size, NeuronParameters(), seed=seed)
        self.l2_association = LIFNeuronPopulation(association_size, NeuronParameters(), seed=seed + 1 if seed else None)
        self.l3_motor = LIFNeuronPopulation(motor_size, NeuronParameters(), seed=seed + 2 if seed else None)

        # 2. Synaptic Crossbar Routers with STDP Plasticity
        self.synapse_1_to_2 = SynapticCrossbarRouter(
            "Synapse_L1_L2", self.l1_sensory, self.l2_association, axonal_delay_steps=1, seed=seed
        )
        self.synapse_2_to_3 = SynapticCrossbarRouter(
            "Synapse_L2_L3", self.l2_association, self.l3_motor, axonal_delay_steps=2, seed=seed + 3 if seed else None
        )

        # 3. Quantum-Inspired Ising Annealer
        self.annealer = QuantumIsingAnnealer(num_spins=16, schedule=AnnealingSchedule(num_steps=30), seed=seed)
        # Default optimization coupling (Max-Cut / task allocation graph)
        rng = np.random.RandomState(seed)
        random_j = rng.uniform(-1.0, 1.0, size=(16, 16))
        self.annealer.set_problem(random_j)

        # 4. Multi-Agent Cognitive Swarm
        self.agents = [
            CognitiveAgent("Agent-Perception", AgentRole.PERCEPTION, seed=seed),
            CognitiveAgent("Agent-Reasoning", AgentRole.REASONING, seed=seed + 1 if seed else None),
            CognitiveAgent("Agent-Memory", AgentRole.MEMORY_SYNTHESIS, seed=seed + 2 if seed else None),
            CognitiveAgent("Agent-Executive", AgentRole.EXECUTIVE_PLANNING, seed=seed + 3 if seed else None),
            CognitiveAgent("Agent-Safety", AgentRole.SAFETY_VERIFICATION, seed=seed + 4 if seed else None),
        ]
        self.swarm_consensus = ProofOfSpikeConsensus(self.agents, coupling_strength_k=3.0)

        # Telemetry metrics
        self.total_synaptic_ops = 0
        self.latest_quantum_energy = 0.0
        self.latest_consensus = ConsensusState(0.0, 0.0, False, 5, 0)

    def step(self, input_current_na: Optional[np.ndarray] = None, dt_ms: float = 1.0) -> MeshTelemetrySnapshot:
        """
        Executes one full iteration of the neuromorphic quantum swarm.
        """
        self.step_idx += 1
        self.sim_time_ms += dt_ms

        # 1. Drive Sensory Layer (L1)
        if input_current_na is None:
            # Stimulate with natural Poisson sensory noise + signal burst
            input_current_na = self.l1_sensory.inject_noise_current(std_na=0.8) + 2.5
        spikes_l1 = self.l1_sensory.step(input_current_na, dt_ms=dt_ms)

        # 2. Feedforward through Crossbar 1 -> 2
        # Previous L2 spikes for STDP feedback
        prev_spikes_l2 = self.l2_association.v >= self.l2_association.p.v_threshold
        i_syn_l2 = self.synapse_1_to_2.forward(spikes_l1, prev_spikes_l2, dt_ms=dt_ms)
        spikes_l2 = self.l2_association.step(i_syn_l2, dt_ms=dt_ms)

        # 3. Feedforward through Crossbar 2 -> 3
        prev_spikes_l3 = self.l3_motor.v >= self.l3_motor.p.v_threshold
        i_syn_l3 = self.synapse_2_to_3.forward(spikes_l2, prev_spikes_l3, dt_ms=dt_ms)
        spikes_l3 = self.l3_motor.step(i_syn_l3, dt_ms=dt_ms)

        # Compute synaptic operations count: active_pre * num_post
        sops = (int(np.sum(spikes_l1)) * self.l2_association.size +
                int(np.sum(spikes_l2)) * self.l3_motor.size)
        self.total_synaptic_ops += sops

        # 4. Quantum Annealing (Optimizes graph connectivity every 10 steps)
        if self.step_idx % 10 == 0:
            _, min_e = self.annealer.anneal()
            self.latest_quantum_energy = min_e

        # 5. Multi-Agent Swarm Kuramoto Synchronization Step
        self.latest_consensus = self.swarm_consensus.step(dt=0.05)

        # Aggregate metrics
        total_spikes = int(np.sum(self.l1_sensory.spike_counts) +
                           np.sum(self.l2_association.spike_counts) +
                           np.sum(self.l3_motor.spike_counts))

        total_neurons = self.l1_sensory.size + self.l2_association.size + self.l3_motor.size
        active_ratio = float(np.sum(spikes_l1) + np.sum(spikes_l2) + np.sum(spikes_l3)) / total_neurons

        total_energy_pj = (self.l1_sensory.cum_energy_pj +
                           self.l2_association.cum_energy_pj +
                           self.l3_motor.cum_energy_pj)

        avg_weight = float(np.mean(self.synapse_1_to_2.plasticity.weights))

        return MeshTelemetrySnapshot(
            step=self.step_idx,
            sim_time_ms=self.sim_time_ms,
            total_spikes=total_spikes,
            mean_firing_rate_hz=self.l2_association.mean_firing_rate_hz,
            energy_consumed_pj=total_energy_pj,
            synaptic_ops_count=self.total_synaptic_ops,
            quantum_energy=self.latest_quantum_energy,
            swarm_coherence_r=self.latest_consensus.order_parameter_r,
            is_swarm_consensus=self.latest_consensus.is_consensus_reached,
            weights_mean=avg_weight,
            active_neurons_ratio=active_ratio
        )
