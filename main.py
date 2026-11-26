"""
NeuroMesh-AI: Top-level CLI Entry Point.
"""

import argparse
import sys
import time

from src.engine.orchestrator import NeuroMeshEngine
from src.engine.dashboard import TerminalDashboard


def main():
    parser = argparse.ArgumentParser(
        description="NeuroMesh-AI: Neuromorphic Spiking Intelligence & Quantum-Swarm Engine"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of simulation steps to run"
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=0.03,
        help="Playback delay per step in seconds (0 for full speed)"
    )
    parser.add_argument(
        "--sensory-size",
        type=int,
        default=64,
        help="Number of neurons in sensory input layer"
    )
    parser.add_argument(
        "--association-size",
        type=int,
        default=128,
        help="Number of neurons in association layer"
    )

    args = parser.parse_args()

    print("\n[+] Initializing NeuroMesh Spiking Quantum Swarm Engine...")
    engine = NeuroMeshEngine(
        sensory_size=args.sensory_size,
        association_size=args.association_size,
        motor_size=32,
        seed=42
    )

    for _ in range(args.steps):
        snap = engine.step(dt_ms=1.0)
        hud = TerminalDashboard.render(snap)
        print("\033[H\033[J" if sys.stdout.isatty() else "", end="")
        print(hud)

        if args.rate > 0:
            time.sleep(args.rate)

    print("\n[✔] Simulation completed successfully.")


if __name__ == "__main__":
    main()
