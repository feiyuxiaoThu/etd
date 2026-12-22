"""Sinkhorn Coordinate Descent (SCD) from Pacelli, Ratheesh & Theodorou (2026).

Implements Algorithm 2 of *Sampling-Based Control via Entropy-Regularized
Optimal Transport* (arXiv:2605.02147):

1. Sample ``M`` proposals from the local + global mixture distribution
   (Eq. 18): ``R(y|z) = (1 - rho) / N * sum_i N(z_i, sigma^2 I) + rho * R_global``.
2. Assign pure Gibbs target marginal weights (Eq. 13, no VI IS correction):
   ``p_j = softmax(-beta * S(y_j))``, with uniform particle weights ``q_i = 1/N``.
3. Form the squared Euclidean transport cost ``C_ij = 0.5 * ||z_i - y_j||^2``,
   median-normalize it, and solve entropic OT via log-domain Sinkhorn.
4. Update each particle toward its Sinkhorn barycenter with relaxation
   ``eta in (0, 1]`` (Eq. 17): ``z_i <- (1 - eta) * z_i + eta * b_i``.

Also provides uniform cubic B-spline basis utilities so control trajectories
can be optimized in a low-dimensional, C^2-smooth knot space.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from etd.costs.normalize import normalize_cost
from etd.coupling.sinkhorn import sinkhorn_log_domain

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SCDConfig:
    """Hyperparameters for Sinkhorn Coordinate Descent (Algorithm 2).

    Attributes:
        n_particles: Number of tracked candidate sequences *N* (typically 8-20).
        n_proposals: Total proposals *M* per iteration (decoupled from *N*,
            typically ``N << M``, e.g., 128-256).
        n_iterations: SCD coordinate-descent rounds *K* per MPC frame.
        beta: Inverse temperature in the Gibbs target ``p_j ~ exp(-beta * S_j)``.
        epsilon: Sinkhorn entropy regularization on median-normalized costs
            (paper recommends ``[0.01, 0.1]``).
        eta: Barycentric relaxation step size in ``(0, 1]`` (paper recommends
            ``[0.3, 0.7]`` when proposals are resampled each iteration).
        sigma: Local proposal perturbation scale around particles.
        global_ratio: Mixture weight ``rho in [0, 1]`` of global proposals
            (Eq. 18).
        global_sigma: Exploration scale for global proposals around anchors
            (or zero when no anchors are supplied).
        sinkhorn_iterations: Inner Sinkhorn iteration cap.
        sinkhorn_tolerance: Inner Sinkhorn marginal convergence tolerance.
    """

    n_particles: int = 16
    n_proposals: int = 192
    n_iterations: int = 6
    beta: float = 0.15
    epsilon: float = 0.05
    eta: float = 0.5
    sigma: float = 0.25
    global_ratio: float = 0.2
    global_sigma: float = 0.5
    sinkhorn_iterations: int = 30
    sinkhorn_tolerance: float = 1e-3


# ---------------------------------------------------------------------------
# B-spline control basis
# ---------------------------------------------------------------------------


def make_bspline_basis(horizon: int, n_knots: int) -> jnp.ndarray:
    """Build a clamped uniform cubic B-spline basis matrix.

    Maps ``n_knots`` control points to ``horizon`` timesteps:
    ``u_seq = basis @ knots``.  Rows are non-negative and sum to 1
    (partition of unity), so knot bounds ``[-1, 1]`` guarantee
    ``u_seq in [-1, 1]`` with C^2 smoothness.

    Args:
        horizon: Trajectory length *H* (>= 1).
        n_knots: Number of spline control points (>= 4 for cubic; falls
            back to degree ``min(3, n_knots - 1)`` for smaller values).

    Returns:
        Basis matrix, shape ``(H, n_knots)``, dtype ``float32``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if n_knots < 1:
        raise ValueError(f"n_knots must be >= 1, got {n_knots}")
    if n_knots == 1:
        return jnp.ones((horizon, 1), dtype=jnp.float32)

    degree = min(3, n_knots - 1)
    n_internal = n_knots - degree - 1
    internal = (
        jnp.linspace(0.0, 1.0, n_internal + 2)[1:-1]
        if n_internal > 0
        else jnp.zeros((0,), dtype=jnp.float32)
    )
    knots = jnp.concatenate([
        jnp.zeros(degree + 1, dtype=jnp.float32),
        internal,
        jnp.ones(degree + 1, dtype=jnp.float32),
    ])

    t = jnp.linspace(0.0, 1.0, horizon, dtype=jnp.float32)
    # Clamp slightly below 1.0 so the last knot bin is active at t = 1.0.
    t_eval = jnp.where(t >= 1.0, 1.0 - 1e-6, t)

    # Cox-de Boor recursion (degree <= 3, small static loop).
    n_spans = len(knots) - 1
    basis = jnp.stack(
        [
            jnp.where(
                (t_eval >= knots[i]) & (t_eval < knots[i + 1]),
                1.0,
                0.0,
            )
            for i in range(n_spans)
        ],
        axis=1,
    )  # (H, n_spans)

    for deg in range(1, degree + 1):
        next_cols = []
        for i in range(n_spans - deg):
            d1 = knots[i + deg] - knots[i]
            d2 = knots[i + deg + 1] - knots[i + 1]
            left = (
                ((t_eval - knots[i]) / d1) * basis[:, i]
                if float(d1) > 0.0
                else jnp.zeros_like(t_eval)
            )
            right = (
                ((knots[i + deg + 1] - t_eval) / d2) * basis[:, i + 1]
                if float(d2) > 0.0
                else jnp.zeros_like(t_eval)
            )
            next_cols.append(left + right)
        basis = jnp.stack(next_cols, axis=1)

    # Enforce exact partition of unity at endpoints (float32 safety).
    row_sums = jnp.maximum(jnp.sum(basis, axis=1, keepdims=True), 1e-8)
    return (basis / row_sums).astype(jnp.float32)


def decode_knots(
    knots_flat: jnp.ndarray,   # (..., n_knots * control_dim)
    basis: jnp.ndarray,        # (H, n_knots)
    control_dim: int = 2,
) -> jnp.ndarray:              # (..., H, control_dim)
    """Decode flattened spline knots into smooth control sequences."""
    n_knots = basis.shape[1]
    leading = knots_flat.shape[:-1]
    knots = knots_flat.reshape(*leading, n_knots, control_dim)
    return jnp.einsum("hk,...kc->...hc", basis, knots)


def fit_knots(
    controls: jnp.ndarray,     # (..., H, control_dim)
    basis: jnp.ndarray,        # (H, n_knots)
) -> jnp.ndarray:              # (..., n_knots * control_dim)
    """Project control sequences onto spline knots via least squares."""
    pinv = jnp.linalg.pinv(basis)  # (n_knots, H)
    knots = jnp.einsum("kh,...hc->...kc", pinv, controls)
    return knots.reshape(*controls.shape[:-2], -1)


# ---------------------------------------------------------------------------
# SCD primitives
# ---------------------------------------------------------------------------


def sample_mixture_proposals(
    key: jax.Array,
    particles: jnp.ndarray,               # (N, d)
    config: SCDConfig,
    global_anchors: jnp.ndarray | None = None,  # (A, d)
) -> jnp.ndarray:                         # (M, d)
    """Sample ``M`` proposals from the local + global mixture (Eq. 18).

    Local proposals are stratified evenly across the ``N`` particles so
    every mode receives equal refinement budget.  Global proposals are
    drawn around ``global_anchors`` (e.g., E2E prior modes + safety seeds)
    when provided, or around zero otherwise.
    """
    n, d = particles.shape
    m = config.n_proposals
    m_global = int(round(config.global_ratio * m))
    m_global = max(0, min(m, m_global))
    m_local = m - m_global

    key_local, key_global = jax.random.split(key)

    parts = []
    if m_local > 0:
        parent_idx = jnp.arange(m_local) % n
        noise_local = jax.random.normal(key_local, (m_local, d))
        local_props = particles[parent_idx] + config.sigma * noise_local
        parts.append(local_props)

    if m_global > 0:
        noise_global = jax.random.normal(key_global, (m_global, d))
        if global_anchors is not None and global_anchors.shape[0] > 0:
            n_anchors = global_anchors.shape[0]
            anchor_idx = jnp.arange(m_global) % n_anchors
            # Keep exact anchors for the first min(m_global, n_anchors) slots
            # so deterministic safety/E2E seeds are never lost to noise.
            is_exact = jnp.arange(m_global) < n_anchors
            scale = jnp.where(is_exact[:, None], 0.0, config.global_sigma)
            global_props = global_anchors[anchor_idx] + scale * noise_global
        else:
            global_props = config.global_sigma * noise_global
        parts.append(global_props)

    return jnp.concatenate(parts, axis=0)


def scd_coupling_and_update(
    particles: jnp.ndarray,               # (N, d)
    proposals: jnp.ndarray,               # (M, d)
    proposal_costs: jnp.ndarray,          # (M,)
    config: SCDConfig,
    dual_f_init: jnp.ndarray | None = None,  # (N,)
    dual_g_init: jnp.ndarray | None = None,  # (M,)
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
    """Run one fixed-proposal SCD coupling + barycentric update (Alg. 2).

    Exposed separately so fixed-proposal monotone descent (Prop. 4) can
    be tested directly.

    Returns:
        Tuple ``(new_particles, dual_f, dual_g, info)``.
    """
    n = particles.shape[0]

    # Pure Gibbs target marginal (Eq. 13), shifted for numerical stability.
    shifted = proposal_costs - jnp.min(proposal_costs)
    log_p = jax.nn.log_softmax(-config.beta * shifted)          # (M,)
    log_q = -jnp.log(n) * jnp.ones(n, dtype=particles.dtype)    # (N,)

    # Squared Euclidean transport cost: C_ij = 0.5 * ||z_i - y_j||^2.
    diff = particles[:, None, :] - proposals[None, :, :]        # (N, M, d)
    C_raw = 0.5 * jnp.sum(diff * diff, axis=-1)                 # (N, M)
    C_norm, cost_scale = normalize_cost(C_raw, "median")

    log_gamma, dual_f, dual_g, sinkhorn_iters = sinkhorn_log_domain(
        C_norm,
        log_q,
        log_p,
        eps=config.epsilon,
        max_iter=config.sinkhorn_iterations,
        tol=config.sinkhorn_tolerance,
        dual_f_init=dual_f_init,
        dual_g_init=dual_g_init,
    )

    # Row-normalized barycentric projection (Eq. 17).
    log_w = log_gamma - logsumexp(log_gamma, axis=1, keepdims=True)  # (N, M)
    w = jnp.exp(log_w)                                               # (N, M)
    barycenters = w @ proposals                                      # (N, d)
    new_particles = (1.0 - config.eta) * particles + config.eta * barycenters

    # Entropic OT objective value L_eps(z, Gamma; y) on normalized cost.
    gamma = jnp.exp(log_gamma)
    ot_obj = jnp.sum(gamma * (C_norm + config.epsilon * (log_gamma - 1.0)))

    ess_per_row = 1.0 / jnp.sum(w * w, axis=1)
    info = {
        "sinkhorn_iters": sinkhorn_iters,
        "cost_scale": cost_scale,
        "coupling_ess": jnp.mean(ess_per_row),
        "ot_objective": ot_obj,
        "min_proposal_cost": jnp.min(proposal_costs),
    }
    return new_particles, dual_f, dual_g, info


def scd_step(
    key: jax.Array,
    particles: jnp.ndarray,                       # (N, d)
    cost_fn: Callable[[jnp.ndarray], jnp.ndarray],
    config: SCDConfig,
    global_anchors: jnp.ndarray | None = None,    # (A, d)
    dual_f_init: jnp.ndarray | None = None,       # (N,)
    dual_g_init: jnp.ndarray | None = None,       # (M,)
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
    """Execute one full SCD iteration: propose -> evaluate -> couple -> update."""
    proposals = sample_mixture_proposals(key, particles, config, global_anchors)
    proposal_costs = cost_fn(proposals)
    return scd_coupling_and_update(
        particles,
        proposals,
        proposal_costs,
        config,
        dual_f_init=dual_f_init,
        dual_g_init=dual_g_init,
    )


__all__ = [
    "SCDConfig",
    "decode_knots",
    "fit_knots",
    "make_bspline_basis",
    "sample_mixture_proposals",
    "scd_coupling_and_update",
    "scd_step",
]
