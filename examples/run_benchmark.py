#!/usr/bin/env python3
"""
NeuroMesh-AI Benchmark Runner: Measures Synaptic Operations Per Second (SOPS)
and energy efficiency compared to classical GPU architectures.
"""

import sys
from pathlib import Path

# Add project root to path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.engine.telemetry import BenchmarkSuite


def main():
    print("=" * 80)
    print("  NEUROMESH-AI: NEUROMORPHIC THROUGHPUT & THERMODYNAMIC BENCHMARK  ")
    print("=" * 80)

    print("\n[+] Initializing neuromorphic spiking network (128 -> 256 -> 64 neurons)...")
    print("[+] Executing 200 simulation steps with active STDP & Quantum Annealing...")

    report = BenchmarkSuite.run_benchmark(steps=200)

    print("\n" + "=" * 80)
    print("  BENCHMARK RESULTS & ENERGY METRICS")
    print("=" * 80)
    print(f" Elapsed Wall Time:             {report.elapsed_time_sec * 1000.0:8.2f} ms")
    print(f" Total Synaptic Operations:     {report.total_synaptic_operations:8d}")
    print(f" Throughput (SOPS):             {report.synaptic_ops_per_second:12.1f} Synaptic Ops / sec")
    print(f" Total Energy Consumed:         {report.total_energy_picojoules:8.2f} pJ")
    print(f" Energy per Operation:          {report.joules_per_operation * 1e12:8.4f} pJ / op")
    print(f" Energy Advantage vs GPU FP32:  {report.energy_advantage_vs_gpu_ratio:8.1f}x More Energy Efficient")
    print("=" * 80)
    print("\n[✔] Benchmark completed successfully.")


if __name__ == "__main__":
    main()
