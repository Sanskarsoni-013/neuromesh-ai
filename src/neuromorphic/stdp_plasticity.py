"""
Spike-Timing-Dependent Plasticity (STDP) Learning Engine.
Implements bi-phasic exponential Hebbian synaptic adaptation,
Long-Term Potentiation (LTP), Long-Term Depression (LTD), and Homeostatic Scaling.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np


@dataclass
class STDPParameters:
    a_plus: float = 0.015     # Potentiation magnitude (LTP amplitude)
    a_minus: float = 0.012    # Depression magnitude (LTD amplitude)
    tau_plus: float = 20.0    # Potentiation time window (ms)
    tau_minus: float = 20.0   # Depression time window (ms)
    w_min: float = 0.0        # Minimum synaptic weight bound
    w_max: float = 1.0        # Maximum synaptic weight bound
    homeostatic_rate: float = 0.001 # Synaptic scaling normalization rate
    target_activity: float = 0.10   # Desired average post-synaptic firing probability


class STDPPlasticityEngine:
    """
    Event-driven Spike-Timing-Dependent Plasticity (STDP) Matrix Updater.
    Evaluates:
        Delta w_ij = A_+ * exp(-Delta t / tau_+)  for Delta t = t_post - t_pre > 0 (LTP)
        Delta w_ij = -A_- * exp(Delta t / tau_-)   for Delta t = t_post - t_pre < 0 (LTD)
    """

    def __init__(
        self,
        num_pre: int,
        num_post: int,
        params: Optional[STDPParameters] = None,
        initial_weights: Optional[np.ndarray] = None,
        seed: Optional[int] = 42
    ):
        self.num_pre = num_pre
        self.num_post = num_post
        self.p = params if params is not None else STDPParameters()
        self.rng = np.random.RandomState(seed)

        # Synaptic weight matrix: W[pre, post]
        if initial_weights is not None:
            self.weights = np.clip(initial_weights.copy(), self.p.w_min, self.p.w_max)
        else:
            self.weights = self.rng.uniform(0.1, 0.4, size=(num_pre, num_post))

        # Trace vectors for continuous event-based STDP
        # x_pre: pre-synaptic eligibility trace
        # y_post: post-synaptic eligibility trace
        self.trace_pre = np.zeros(num_pre, dtype=np.float64)
        self.trace_post = np.zeros(num_post, dtype=np.float64)

        # Telemetry
        self.cum_potentiation = 0.0
        self.cum_depression = 0.0

    def update(
        self,
        pre_spikes: np.ndarray,
        post_spikes: np.ndarray,
        dt_ms: float = 1.0
    ) -> np.ndarray:
        """
        Advances synaptic plasticity step given simultaneous pre and post spikes.
        Returns: The modified weight matrix W[pre, post].
        """
        # 1. Decay exponential eligibility traces
        self.trace_pre *= math.exp(-dt_ms / self.p.tau_plus)
        self.trace_post *= math.exp(-dt_ms / self.p.tau_minus)

        # 2. Check LTP: post-synaptic spike arrives -> strengthen synapse proportional to pre trace
        # Delta w_ij = A_+ * trace_pre_i
        has_post = np.where(post_spikes)[0]
        if len(has_post) > 0:
            # Outer product of pre_trace and post_spikes
            ltp_matrix = np.outer(self.trace_pre, post_spikes.astype(np.float64)) * self.p.a_plus
            self.weights += ltp_matrix
            self.cum_potentiation += float(np.sum(ltp_matrix))

        # 3. Check LTD: pre-synaptic spike arrives -> weaken synapse proportional to post trace
        # Delta w_ij = -A_- * trace_post_j
        has_pre = np.where(pre_spikes)[0]
        if len(has_pre) > 0:
            ltd_matrix = np.outer(pre_spikes.astype(np.float64), self.trace_post) * self.p.a_minus
            self.weights -= ltd_matrix
            self.cum_depression += float(np.sum(ltd_matrix))

        # 4. Increment traces for new spikes
        self.trace_pre[pre_spikes] += 1.0
        self.trace_post[post_spikes] += 1.0

        # 5. Bound weights to physical range [w_min, w_max]
        np.clip(self.weights, self.p.w_min, self.p.w_max, out=self.weights)

        return self.weights

    def apply_homeostatic_scaling(self, post_activity: np.ndarray):
        """
        Synaptic scaling (Turrigiano et al.) ensures stable network excitation.
        Multiplicatively scales weights: dw = rate * (target - actual) * w.
        """
        scaling_factors = 1.0 + self.p.homeostatic_rate * (self.p.target_activity - post_activity)
        # Apply along columns (post-synaptic target)
        self.weights *= scaling_factors[np.newaxis, :]
        np.clip(self.weights, self.p.w_min, self.p.w_max, out=self.weights)
