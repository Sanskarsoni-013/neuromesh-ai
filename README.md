# NeuroMesh-AI: Neuromorphic Spiking Intelligence & Quantum-Swarm Engine

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()
[![Tests: Pytest](https://img.shields.io/badge/tests-100%25%20passing-success.svg)]()
[![Architecture](https://img.shields.io/badge/Architecture-SNN%20%7C%20Quantum%20%7C%20Swarm-purple.svg)]()

NeuroMesh-AI is a computational intelligence system uniting **Neuromorphic Spiking Neural Networks (SNN)**, **Quantum-Inspired Transverse-Field Ising Annealing**, and **Coupled Kuramoto Multi-Agent Swarm Consensus** with an interactive 3D Web Observatory.

---

## Interactive 3D Web Observatory

Open `examples/web_observatory.html` in any modern web browser to explore:
- **3D Holographic Spiking Neural Mesh**: Real-time action potentials propagating through multi-layer axon crossbars.
- **Quantum Annealing Energy Curve**: Transverse-field barrier tunneling and Hamiltonian minimization.
- **Swarm Phase Coherence Dial**: Kuramoto phase-locking consensus across distributed cognitive agents.
- **Acoustic Synthesizer**: Subtle event-driven auditory pulses mapped to neural firings.

---

## Architectural Foundations

### 1. Neuromorphic Spiking Dynamics (`src/neuromorphic/`)
- **Leaky Integrate-and-Fire (LIF)**:
  $$\tau_m \frac{dV(t)}{dt} = -(V(t) - V_{rest}) + R_m I_{syn}(t)$$
  When $V(t) \ge V_{th}$, a discrete action potential is emitted, $V \to V_{reset}$, and an absolute refractory period $\tau_{ref}$ locks membrane integration.
- **Spike-Timing-Dependent Plasticity (STDP)**:
  Continuous bi-phasic exponential learning modifying synaptic weights:
  $$\Delta w = \begin{cases} A_+ \exp\left(-\frac{\Delta t}{\tau_+}\right) & \text{if } \Delta t > 0 \text{ (LTP)} \\ -A_- \exp\left(\frac{\Delta t}{\tau_-}\right) & \text{if } \Delta t < 0 \text{ (LTD)} \end{cases}$$
- **Event-Driven Crossbar Router**:
  Axonal delay ring buffers with Dale's Principle (80% Excitatory, 20% Inhibitory) conductance.

### 2. Quantum-Inspired Ising Annealing (`src/quantum/`)
- Transverse-field Hamiltonian modeling quantum tunneling through steep combinatorial barriers:
  $$H(t) = -\sum_{i < j} J_{ij} \sigma_i^z \sigma_j^z - \sum_i h_i \sigma_i^z - \Gamma(t) \sum_i \sigma_i^x$$
- Path-Integral Monte Carlo (PIMC) Suzuki-Trotter discretization for graph partitioning and optimal task allocation.

### 3. Distributed Cognitive Swarm Consensus (`src/swarm/`)
- Non-linear coupled oscillator synchronization:
  $$\frac{d\theta_i}{dt} = \omega_i + \frac{K}{N} \sum_{j=1}^N \sin(\theta_j - \theta_i)$$
- Phase coherence order parameter $R = \left| \frac{1}{N} \sum_{j=1}^N e^{i \theta_j} \right|$ determines decentralized consensus.

---

## Directory Structure

```
neuromesh-ai/
├── src/
│   ├── neuromorphic/
│   │   ├── lif_neuron.py          # Leaky Integrate-and-Fire Population
│   │   ├── stdp_plasticity.py     # Bi-phasic STDP Synaptic Learning
│   │   └── synaptic_router.py     # Event-Driven Axonal Delay Crossbar
│   ├── quantum/
│   │   ├── ising_annealer.py      # Transverse-Field Quantum Ising Annealer
│   │   └── energy_landscape.py    # Tunneling Depth & Barrier Analysis
│   ├── swarm/
│   │   ├── cognitive_agent.py     # Autonomous Rate/Phase Spiking Agent
│   │   └── consensus_protocol.py  # Kuramoto Proof-of-Spike Consensus
│   └── engine/
│       ├── orchestrator.py        # Unified Closed-Loop Mesh Orchestrator
│       ├── telemetry.py           # Throughput (SOPS) & Energy Telemetry
│       └── dashboard.py           # Terminal Cockpit ASCII HUD
├── tests/
│   └── test_all_neuromesh.py      # Complete Pytest Test Suite
├── examples/
│   ├── run_benchmark.py           # Performance & Energy Benchmark Script
│   └── web_observatory.html       # 3D Interactive Web Observatory
├── main.py                        # Top-level CLI Entry Point
├── pyproject.toml                 # Package Metadata
└── requirements.txt               # Dependencies
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/Sanskarsoni-013/neuromesh-ai.git
cd neuromesh-ai
pip install -r requirements.txt
```

### 2. Run CLI Simulation
```bash
python main.py --steps 50
```

### 3. Run Benchmark Suite
```bash
python examples/run_benchmark.py
```

### 4. Launch 3D Web Observatory
Open `examples/web_observatory.html` in your browser:
```bash
# Windows
start examples/web_observatory.html

# macOS
open examples/web_observatory.html

# Linux
xdg-open examples/web_observatory.html
```

### 5. Run Verification Tests
```bash
pytest tests/ -v
```

---

## License
MIT License. Developed by Sanskar Soni.
