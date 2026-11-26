"""
Terminal Telemetry HUD & ASCII Neural Observatory Dashboard.
Renders real-time neuromorphic activity, quantum spin lattice, and swarm coherence.
"""

from .orchestrator import MeshTelemetrySnapshot


class TerminalDashboard:
    """
    Renders high-frequency ASCII cockpit of the neuromorphic quantum mesh.
    """

    @staticmethod
    def render(snap: MeshTelemetrySnapshot) -> str:
        coherence_bar_len = int(snap.swarm_coherence_r * 30)
        coherence_bar = "[" + "#" * coherence_bar_len + " " * (30 - coherence_bar_len) + "]"

        consensus_tag = "[ CONSENSUS LOCKED ]" if snap.is_swarm_consensus else "[ SYNCHRONIZING... ]"

        lines = [
            "=" * 78,
            f"  NEUROMESH-AI: HOLOGRAPHIC NEUROMORPHIC & QUANTUM SWARM OBSERVATORY  ",
            "=" * 78,
            f" SIM TIME: {snap.sim_time_ms:7.1f} ms | STEP: {snap.step:5d} | STATUS: {consensus_tag}",
            "-" * 78,
            f" [NEUROMORPHIC SPIKES] Total Spikes: {snap.total_spikes:8d} | Active Ratio: {snap.active_neurons_ratio*100:5.1f}%",
            f" [SYNAPTIC PLASTICITY] Weight Mean:  {snap.weights_mean:8.4f} | Synaptic Ops: {snap.synaptic_ops_count:8d}",
            f" [ENERGY DISSIPATION]  Consumption:  {snap.energy_consumed_pj:8.2f} pJ | Ultra-low Energy Subthreshold",
            "-" * 78,
            f" [QUANTUM ANNEALER]    Ground Energy: {snap.quantum_energy:+8.3f} | Transverse Field Tunneling Active",
            f" [SWARM COHERENCE R]   R = {snap.swarm_coherence_r:5.3f} {coherence_bar}",
            "=" * 78
        ]

        return "\n".join(lines)
