"""
Quantum Energy Landscape & Tunneling Probability Analyzer.
Constructs state space representations, barrier penetration profiles,
and ground-state verification metrics.
"""

from dataclasses import dataclass
import math
from typing import List, Tuple
import numpy as np
from .ising_annealer import QuantumIsingAnnealer


@dataclass
class LandscapeAnalysis:
    ground_state_energy: float
    excited_state_energy: float
    tunneling_barrier_depth: float
    optimal_configuration: np.ndarray
    convergence_speed_steps: int


class EnergyLandscapeAnalyzer:
    """
    Evaluates multi-dimensional combinatorial optimization energy landscapes.
    """

    @staticmethod
    def evaluate(annealer: QuantumIsingAnnealer) -> LandscapeAnalysis:
        best_state, min_energy = annealer.anneal()

        # Probe neighborhood states by single spin flips
        n = annealer.num_spins
        neighbor_energies = []
        for i in range(n):
            flipped = best_state.copy()
            flipped[i] *= -1.0
            e = annealer.calculate_classical_energy(flipped)
            neighbor_energies.append(e)

        excited_e = float(np.min(neighbor_energies)) if neighbor_energies else min_energy
        barrier = max(0.0, excited_e - min_energy)

        # Find step where energy reached within 1% of ground state
        convergence_step = len(annealer.energy_history)
        threshold = min_energy + 0.01 * abs(min_energy)
        for idx, e in enumerate(annealer.energy_history):
            if e <= threshold:
                convergence_step = idx
                break

        return LandscapeAnalysis(
            ground_state_energy=min_energy,
            excited_state_energy=excited_e,
            tunneling_barrier_depth=barrier,
            optimal_configuration=best_state,
            convergence_speed_steps=convergence_step
        )
