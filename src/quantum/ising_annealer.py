"""
Quantum-Inspired Transverse-Field Ising Annealer.
Solves NP-hard combinatorial optimization, swarm consensus graph partitioning,
and neural weight discretization using simulated quantum annealing (SQA).
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class AnnealingSchedule:
    initial_temperature: float = 5.0
    final_temperature: float = 0.01
    initial_transverse_field: float = 3.5  # Gamma(0): Quantum tunneling strength
    final_transverse_field: float = 0.001  # Gamma(T_final): Driver turned off
    num_steps: int = 100
    trotter_slices: int = 8                # Path-Integral Suzuki-Trotter replicas


class QuantumIsingAnnealer:
    """
    Simulated Quantum Annealer (SQA) based on Transverse-Field Ising Hamiltonian:
        H = - sum_{i < j} J_{ij} * s_i * s_j - sum_i h_i * s_i - Gamma(t) * sum_i sigma_i^x
    Uses Path-Integral Monte Carlo (PIMC) over Suzuki-Trotter replicas to model
    quantum tunneling through steep, narrow energy barriers.
    """

    def __init__(self, num_spins: int, schedule: Optional[AnnealingSchedule] = None, seed: Optional[int] = 42):
        self.num_spins = num_spins
        self.sched = schedule if schedule is not None else AnnealingSchedule()
        self.rng = np.random.RandomState(seed)

        # Problem coefficients:
        # J_ij: Coupling matrix (num_spins x num_spins)
        # h_i: External bias vector (num_spins)
        self.J = np.zeros((num_spins, num_spins), dtype=np.float64)
        self.h = np.zeros(num_spins, dtype=np.float64)

        # Trotter replicas: spins[trotter_idx, spin_idx] in {-1, +1}
        P = self.sched.trotter_slices
        self.spins = self.rng.choice([-1.0, 1.0], size=(P, num_spins))

        # Telemetry
        self.energy_history: List[float] = []
        self.tunneling_probabilities: List[float] = []

    def set_problem(self, coupling_matrix: np.ndarray, local_fields: Optional[np.ndarray] = None):
        """Sets target problem Hamiltonian: J_ij and h_i."""
        self.J = (coupling_matrix + coupling_matrix.T) / 2.0  # Symmetrize
        np.fill_diagonal(self.J, 0.0)
        if local_fields is not None:
            self.h = local_fields.copy()
        else:
            self.h = np.zeros(self.num_spins, dtype=np.float64)

    def calculate_classical_energy(self, state: np.ndarray) -> float:
        """
        Calculates problem Hamiltonian energy:
        E = -0.5 * s^T * J * s - h^T * s
        """
        return float(-0.5 * state @ self.J @ state - np.dot(self.h, state))

    def anneal(self) -> Tuple[np.ndarray, float]:
        """
        Executes Quantum Annealing protocol across schedule.
        Returns: (optimal_spin_configuration, minimum_energy)
        """
        P = self.sched.trotter_slices
        N = self.num_spins

        best_state = self.spins[0].copy()
        min_energy = self.calculate_classical_energy(best_state)

        for step in range(self.sched.num_steps):
            fraction = step / max(1, self.sched.num_steps - 1)

            # Annealing schedule interpolation
            temp = self.sched.initial_temperature * (1.0 - fraction) + self.sched.final_temperature * fraction
            beta = 1.0 / max(1e-4, temp)
            gamma = self.sched.initial_transverse_field * (1.0 - fraction) + self.sched.final_transverse_field * fraction

            # Inter-trotter coupling J_perp: J_perp = -1/(2*beta) * ln(tanh(beta * Gamma / P))
            arg = max(1e-6, min(0.99999, math.tanh(beta * gamma / P)))
            J_perp = -0.5 * (1.0 / beta) * math.log(arg)

            # Sweep through all Trotter slices and spins
            for p in range(P):
                p_prev = (p - 1) % P
                p_next = (p + 1) % P

                for i in range(N):
                    # Classical interaction within slice p
                    h_eff = np.dot(self.J[i, :], self.spins[p, :]) + self.h[i]
                    dE_classical = 2.0 * self.spins[p, i] * (h_eff / P)

                    # Quantum coupling with adjacent Trotter slices
                    dE_quantum = 2.0 * J_perp * self.spins[p, i] * (self.spins[p_prev, i] + self.spins[p_next, i])

                    dE_total = dE_classical + dE_quantum

                    # Metropolis-Hastings acceptance condition
                    if dE_total <= 0.0 or self.rng.rand() < math.exp(-beta * dE_total):
                        self.spins[p, i] *= -1.0

            # Record telemetry from lowest energy slice
            slice_energies = [self.calculate_classical_energy(self.spins[p]) for p in range(P)]
            step_best_idx = int(np.argmin(slice_energies))
            step_min_energy = slice_energies[step_best_idx]

            if step_min_energy < min_energy:
                min_energy = step_min_energy
                best_state = self.spins[step_best_idx].copy()

            self.energy_history.append(float(np.mean(slice_energies)))
            # Tunneling factor ~ gamma / (gamma + temp)
            self.tunneling_probabilities.append(float(gamma / (gamma + temp + 1e-4)))

        return best_state, min_energy
