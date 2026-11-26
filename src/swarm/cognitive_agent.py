"""
Autonomous Cognitive Agent for Distributed Neuromorphic Swarms.
Encodes semantic vectors into temporal spike trains, maintains an episodic memory graph,
and participates in collective neural consensus.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple
import numpy as np


class AgentRole(Enum):
    PERCEPTION = "perception"
    REASONING = "reasoning"
    MEMORY_SYNTHESIS = "memory_synthesis"
    EXECUTIVE_PLANNING = "executive_planning"
    SAFETY_VERIFICATION = "safety_verification"


@dataclass
class CognitiveMessage:
    sender_id: str
    target_id: str
    role: AgentRole
    spike_train: np.ndarray       # Encoded sparse binary spike vector
    semantic_content: str
    phase_rad: float
    confidence: float = 0.95


class CognitiveAgent:
    """
    Autonomous Neuromorphic Cognitive Agent.
    Operates using rate and phase spike coding to exchange compressed symbolic thoughts.
    """

    def __init__(
        self,
        agent_id: str,
        role: AgentRole,
        vector_dim: int = 32,
        intrinsic_frequency_hz: float = 10.0,
        seed: Optional[int] = 42
    ):
        self.agent_id = agent_id
        self.role = role
        self.dim = vector_dim
        self.omega = intrinsic_frequency_hz
        self.phase = (agent_id.__hash__() % 360) * (math.pi / 180.0)
        self.rng = np.random.RandomState(seed if seed is not None else 100)

        # Internal state memory vector
        self.state_vector = self.rng.normal(0.0, 1.0, size=vector_dim)
        self.state_vector /= max(1e-4, np.linalg.norm(self.state_vector))

        # Episodic memory buffer (past experiences and agreed decisions)
        self.memory_buffer: List[Dict[str, float]] = []

    def encode_to_spikes(self, feature_vector: np.ndarray, dt_ms: float = 1.0) -> np.ndarray:
        """
        Poisson Rate Coding: Converts continuous semantic values into stochastic spikes.
        Probability of firing p_i = relu(v_i) * dt / 1000.
        """
        rates = np.maximum(0.0, feature_vector[:self.dim])
        p_spike = np.clip(rates * (dt_ms / 10.0), 0.0, 0.9)
        spikes = self.rng.rand(len(p_spike)) < p_spike
        return spikes

    def decode_from_spikes(self, spike_history: List[np.ndarray]) -> np.ndarray:
        """
        Integrates spike trains across temporal window into continuous vector.
        """
        if not spike_history:
            return np.zeros(self.dim)
        stacked = np.array(spike_history)
        return np.mean(stacked, axis=0)

    def formulate_thought(self, environmental_cue: np.ndarray) -> CognitiveMessage:
        """
        Synthesizes internal cognition and produces an outbound spiking packet.
        """
        # Blend internal state with cue: s' = alpha * s + (1 - alpha) * cue
        alpha = 0.7
        cue_padded = np.zeros(self.dim)
        copy_len = min(self.dim, len(environmental_cue))
        cue_padded[:copy_len] = environmental_cue[:copy_len]

        self.state_vector = alpha * self.state_vector + (1.0 - alpha) * cue_padded
        norm = np.linalg.norm(self.state_vector)
        if norm > 1e-4:
            self.state_vector /= norm

        spikes = self.encode_to_spikes(self.state_vector)

        return CognitiveMessage(
            sender_id=self.agent_id,
            target_id="broadcast",
            role=self.role,
            spike_train=spikes,
            semantic_content=f"{self.role.value}_consensus_vector",
            phase_rad=self.phase,
            confidence=float(np.mean(spikes)) * 2.0
        )
