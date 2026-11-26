"""
Performance Benchmarking & Energy Telemetry Suite.
Calculates Synaptic Operations Per Second (SOPS), Joules per Inferred Token,
and comparison metrics against classical GPU Transformer architectures.
"""

from dataclasses import dataclass
import time
from typing import Dict, Tuple
import numpy as np
from .orchestrator import NeuroMeshEngine


@dataclass
class BenchmarkReport:
    total_steps: int
    elapsed_time_sec: float
    total_synaptic_operations: int
    synaptic_ops_per_second: float  # SOPS
    total_energy_picojoules: float
    joules_per_operation: float
    energy_advantage_vs_gpu_ratio: float  # GPU FP32 MAC ~= 3.7 pJ vs Neuromorphic ~0.9 pJ


class BenchmarkSuite:
    """
    Evaluates execution throughput and thermodynamic energy efficiency.
    """

    @staticmethod
    def run_benchmark(steps: int = 100) -> BenchmarkReport:
        engine = NeuroMeshEngine(sensory_size=128, association_size=256, motor_size=64, seed=42)

        start_time = time.perf_counter()
        snap = None
        for _ in range(steps):
            snap = engine.step(dt_ms=1.0)
        end_time = time.perf_counter()

        elapsed = max(1e-5, end_time - start_time)
        total_sops = snap.synaptic_ops_count if snap else 0
        sops_rate = total_sops / elapsed
        energy_pj = snap.energy_consumed_pj if snap else 0.0

        joules_per_op = (energy_pj * 1e-12) / max(1, total_sops)
        # Classical 32-bit floating point multiply-accumulate consumes ~3.7 pJ in standard silicon
        gpu_energy_pj = total_sops * 3.7
        advantage = gpu_energy_pj / max(1e-4, energy_pj)

        return BenchmarkReport(
            total_steps=steps,
            elapsed_time_sec=elapsed,
            total_synaptic_operations=total_sops,
            synaptic_ops_per_second=sops_rate,
            total_energy_picojoules=energy_pj,
            joules_per_operation=joules_per_op,
            energy_advantage_vs_gpu_ratio=advantage
        )
