"""
Kuramoto Phase-Synchronization & Proof-of-Spike Consensus Protocol.
Synchronizes distributed multi-agent swarm decisions using non-linear
coupled biological phase oscillators.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from .cognitive_agent import CognitiveAgent


@dataclass
class ConsensusState:
    order_parameter_r: float    # Phase coherence: 0.0 = total chaos, 1.0 = perfect consensus
    mean_phase_rad: float       # Collective synchronized phase angle
    is_consensus_reached: bool  # True if r >= threshold
    active_agent_count: int
    iterations_elapsed: int


class ProofOfSpikeConsensus:
    """
    Kuramoto Coupled Non-Linear Oscillator Swarm Consensus:
        d(theta_i)/dt = omega_i + (K / N) * sum_j sin(theta_j - theta_i)
    When order parameter R = |(1/N) * sum_j exp(i * theta_j)| >= 0.92,
    the multi-agent swarm locks into unanimous phase lock.
    """

    def __init__(
        self,
        agents: List[CognitiveAgent],
        coupling_strength_k: float = 2.5,
        consensus_threshold: float = 0.90
    ):
        self.agents = agents
        self.K = coupling_strength_k
        self.threshold = consensus_threshold
        self.num_agents = len(agents)

        # Intrinsic frequencies and initial phases
        self.phases = np.array([a.phase for a in agents], dtype=np.float64)
        self.omegas = np.array([a.omega for a in agents], dtype=np.float64)

        self.step_count = 0
        self.history_r: List[float] = []

    def compute_order_parameter(self) -> Tuple[float, float]:
        """
        Calculates complex Kuramoto order parameter:
        r * exp(i * psi) = (1/N) * sum_j exp(i * theta_j)
        Returns: (r, psi) where r is coherence [0, 1] and psi is mean angle.
        """
        complex_sum = np.sum(np.exp(1j * self.phases)) / self.num_agents
        r = float(np.abs(complex_sum))
        psi = float(np.angle(complex_sum))
        return r, psi

    def step(self, dt: float = 0.05) -> ConsensusState:
        """
        Advances the Kuramoto swarm dynamic oscillator step.
        """
        self.step_count += 1
        N = self.num_agents

        # Compute phase differences: sin(theta_j - theta_i)
        # Phase matrix: phase_diff[i, j] = theta_j - theta_i
        phase_diff = self.phases[np.newaxis, :] - self.phases[:, np.newaxis]
        interaction = np.sum(np.sin(phase_diff), axis=1)

        # dtheta_i/dt = omega_i + (K / N) * sum_j sin(theta_j - theta_i)
        d_theta = (self.omegas + (self.K / N) * interaction) * dt
        self.phases = (self.phases + d_theta + math.pi) % (2.0 * math.pi) - math.pi

        # Update agents' internal phases
        for idx, agent in enumerate(self.agents):
            agent.phase = self.phases[idx]

        r, mean_phase = self.compute_order_parameter()
        self.history_r.append(r)
        is_consensus = bool(r >= self.threshold)

        return ConsensusState(
            order_parameter_r=r,
            mean_phase_rad=mean_phase,
            is_consensus_reached=is_consensus,
            active_agent_count=N,
            iterations_elapsed=self.step_count
        )
