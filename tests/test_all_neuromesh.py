"""
Comprehensive Unit & Integration Test Suite for NeuroMesh-AI.
Tests LIF Neurons, STDP Plasticity, Synaptic Crossbar, Quantum Ising Annealer,
Energy Landscape, Cognitive Agents, Proof-of-Spike Consensus, Orchestrator, and Telemetry.
"""

import math
import numpy as np
import pytest

from src.neuromorphic.lif_neuron import LIFNeuronPopulation, NeuronParameters
from src.neuromorphic.stdp_plasticity import STDPPlasticityEngine, STDPParameters
from src.neuromorphic.synaptic_router import SynapticCrossbarRouter, SpikePacket
from src.quantum.ising_annealer import QuantumIsingAnnealer, AnnealingSchedule
from src.quantum.energy_landscape import EnergyLandscapeAnalyzer, LandscapeAnalysis
from src.swarm.cognitive_agent import CognitiveAgent, AgentRole, CognitiveMessage
from src.swarm.consensus_protocol import ProofOfSpikeConsensus, ConsensusState
from src.engine.orchestrator import NeuroMeshEngine, MeshTelemetrySnapshot
from src.engine.telemetry import BenchmarkSuite, BenchmarkReport
from src.engine.dashboard import TerminalDashboard


class TestNeuromorphicCore:
    def test_lif_neuron_subthreshold_and_spike(self):
        pop = LIFNeuronPopulation(size=10, seed=42)
        assert len(pop.v) == 10
        assert np.all(pop.v == -65.0)

        # Subthreshold input current (no spike)
        spikes_sub = pop.step(np.full(10, 0.5), dt_ms=1.0)
        assert np.sum(spikes_sub) == 0
        assert np.all(pop.v > -65.0)

        # Suprathreshold input current (triggers spikes)
        spikes_sup = pop.step(np.full(10, 50.0), dt_ms=5.0)
        assert np.sum(spikes_sup) > 0
        # Spiked neurons should be reset to v_reset and in refractory period
        spiked_indices = np.where(spikes_sup)[0]
        assert np.all(pop.v[spiked_indices] == pop.p.v_reset)
        assert np.all(pop.refractory_timer[spiked_indices] > 0.0)

    def test_lif_neuron_energy_consumption(self):
        pop = LIFNeuronPopulation(size=5, seed=42)
        pop.step(np.full(5, 100.0), dt_ms=5.0)
        assert pop.cum_energy_pj > 0.0

    def test_stdp_potentiation_and_depression(self):
        engine = STDPPlasticityEngine(num_pre=2, num_post=2, seed=42)
        initial_w = engine.weights.copy()

        # Pre fires at t=1, post fires at t=2 -> LTP
        engine.update(pre_spikes=np.array([True, False]), post_spikes=np.array([False, False]), dt_ms=1.0)
        engine.update(pre_spikes=np.array([False, False]), post_spikes=np.array([True, False]), dt_ms=1.0)
        assert engine.weights[0, 0] >= initial_w[0, 0]

        # Post fires at t=1, pre fires at t=2 -> LTD
        w_before_ltd = engine.weights.copy()
        engine.update(pre_spikes=np.array([False, False]), post_spikes=np.array([False, True]), dt_ms=1.0)
        engine.update(pre_spikes=np.array([False, True]), post_spikes=np.array([False, False]), dt_ms=1.0)
        assert engine.weights[1, 1] <= w_before_ltd[1, 1]

    def test_synaptic_crossbar_router(self):
        pop_pre = LIFNeuronPopulation(size=4, seed=42)
        pop_post = LIFNeuronPopulation(size=8, seed=43)
        router = SynapticCrossbarRouter("test_router", pop_pre, pop_post, axonal_delay_steps=1, seed=42)

        # Inject spike from pre
        spikes = np.array([True, False, True, False])
        i_syn = router.forward(spikes, dt_ms=1.0)
        assert len(i_syn) == 8
        assert router.transmitted_spikes >= 0


class TestQuantumComputing:
    def test_ising_annealer_minimization(self):
        annealer = QuantumIsingAnnealer(num_spins=6, schedule=AnnealingSchedule(num_steps=20), seed=42)
        # Ferromagnetic coupling: J_ij = 1.0 (favors all spins aligned)
        J = np.ones((6, 6)) - np.eye(6)
        annealer.set_problem(J)

        best_state, min_energy = annealer.anneal()
        assert len(best_state) == 6
        assert np.all(np.isin(best_state, [-1.0, 1.0]))
        # State should be mostly aligned
        assert abs(np.sum(best_state)) >= 4.0
        assert len(annealer.energy_history) == 20

    def test_energy_landscape_analysis(self):
        annealer = QuantumIsingAnnealer(num_spins=4, schedule=AnnealingSchedule(num_steps=15), seed=42)
        J = np.array([
            [0, 1, -1, 0],
            [1, 0, 1, -1],
            [-1, 1, 0, 1],
            [0, -1, 1, 0]
        ], dtype=float)
        annealer.set_problem(J)

        analysis = EnergyLandscapeAnalyzer.evaluate(annealer)
        assert isinstance(analysis, LandscapeAnalysis)
        assert analysis.ground_state_energy <= analysis.excited_state_energy + 1e-4
        assert analysis.convergence_speed_steps <= 15


class TestCognitiveSwarm:
    def test_cognitive_agent_encoding_and_thought(self):
        agent = CognitiveAgent("TestAgent", AgentRole.PERCEPTION, vector_dim=16, seed=42)
        cue = np.ones(16) * 5.0
        msg = agent.formulate_thought(cue)

        assert isinstance(msg, CognitiveMessage)
        assert msg.sender_id == "TestAgent"
        assert msg.role == AgentRole.PERCEPTION
        assert len(msg.spike_train) == 16
        assert msg.confidence >= 0.0

    def test_proof_of_spike_consensus_phase_locking(self):
        agents = [
            CognitiveAgent(f"Agent-{i}", AgentRole.PERCEPTION, intrinsic_frequency_hz=10.0, seed=i)
            for i in range(5)
        ]
        consensus = ProofOfSpikeConsensus(agents, coupling_strength_k=8.0, consensus_threshold=0.85)

        # Run Kuramoto synchronization steps
        final_state = None
        for _ in range(35):
            final_state = consensus.step(dt=0.05)

        assert final_state is not None
        # Under strong coupling, coherence r should increase towards 1.0
        assert final_state.order_parameter_r > 0.70
        assert len(consensus.history_r) == 35


class TestEngineAndIntegration:
    def test_neuromesh_orchestrator_closed_loop(self):
        engine = NeuroMeshEngine(sensory_size=16, association_size=32, motor_size=8, seed=42)
        snap = engine.step(dt_ms=1.0)

        assert isinstance(snap, MeshTelemetrySnapshot)
        assert snap.step == 1
        assert snap.sim_time_ms == 1.0
        assert snap.total_spikes >= 0
        assert snap.energy_consumed_pj >= 0.0

        # Step multiple iterations
        for _ in range(12):
            snap = engine.step(dt_ms=1.0)

        assert snap.step == 13
        assert snap.quantum_energy != 0.0

    def test_benchmark_suite(self):
        report = BenchmarkSuite.run_benchmark(steps=20)
        assert isinstance(report, BenchmarkReport)
        assert report.total_steps == 20
        assert report.elapsed_time_sec > 0.0
        assert report.synaptic_ops_per_second > 0.0
        assert report.energy_advantage_vs_gpu_ratio > 0.0

    def test_terminal_dashboard_rendering(self):
        engine = NeuroMeshEngine(sensory_size=8, association_size=16, motor_size=4, seed=42)
        snap = engine.step(dt_ms=1.0)
        hud = TerminalDashboard.render(snap)
        assert "NEUROMESH-AI" in hud
        assert "SIM TIME:" in hud
        assert "SWARM COHERENCE R" in hud
