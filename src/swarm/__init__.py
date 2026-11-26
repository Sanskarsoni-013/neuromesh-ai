"""
Multi-Agent Cognitive Swarm package.
"""

from .cognitive_agent import (
    AgentRole,
    CognitiveMessage,
    CognitiveAgent,
)
from .consensus_protocol import (
    ConsensusState,
    ProofOfSpikeConsensus,
)

__all__ = [
    "AgentRole",
    "CognitiveMessage",
    "CognitiveAgent",
    "ConsensusState",
    "ProofOfSpikeConsensus",
]
