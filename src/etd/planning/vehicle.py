"""2D kinematic bicycle model, planning target, and scenario definition.

Provides the dynamics used by the rolling-horizon planners
(:mod:`etd.planning.ot_mpc`), a circular-obstacle/goal cost, and
:class:`VehiclePlanningTarget`, which exposes that cost as an
:class:`etd.types.Target` over *normalized control sequences*.

Control parametrization
-----------------------
Particles live in a normalized control space ``u in [-1, 1]^{2H}``,
flattened row-major from ``(H, 2)``:

    u[t, 0] -> acceleration a     = a_max * u[t, 0]
    u[t, 1] -> steering angle     = steer_max * u[t, 1]

Normalizing keeps the pooled proposal noise isotropic across
dimensions with different physical units (m/s^2 vs rad), which is
required because :func:`etd.step.step` perturbs every coordinate with
one scalar ``sigma``.

Target semantics
----------------
``log_prob(u) = -cost(u) / temperature`` and ``score`` is identically
zero: the planners run ETD in ``score_free`` mode, so no gradient of
the rollout is ever needed.  The target is a registered pytree, hence
usable as a ``jax.jit`` / ``lax.scan`` argument.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Vehicle model
# ---------------------------------------------------------------------------


class VehicleModel(NamedTuple):
    """Kinematic bicycle model in the plane.

    Semi-implicit Euler: the velocity is updated first, then used for
    the position and yaw updates, which keeps the rollout stable at the
    step sizes used here.

    Attributes:
        wheelbase: Distance between axles, in meters.
        dt: Integration step, in seconds.
        v_min: Lower speed bound, in m/s.
        v_max: Upper speed bound, in m/s.
        a_max: Acceleration magnitude bound, in m/s^2.
        steer_max: Steering angle magnitude bound, in radians.
    """

    wheelbase: float = 0.6
    dt: float = 0.1
    v_min: float = 0.0
    v_max: float = 2.0
    a_max: float = 2.0
    steer_max: float = 0.6

    def physical_controls(
        self, u_norm: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Map normalized controls onto physical bounds.

        Args:
            u_norm: Normalized controls, shape ``(..., 2)``.

        Returns:
            Tuple ``(a, steer)``, shape ``(...,)`` each.
        """
        u = jnp.clip(u_norm, -1.0, 1.0)
        return self.a_max * u[..., 0], self.steer_max * u[..., 1]

    def step_state(
        self,
        state: jnp.ndarray,      # (4,)
        u_norm: jnp.ndarray,     # (2,)
    ) -> jnp.ndarray:            # (4,)
        """Advance the state by one integration step.

        Args:
            state: ``(x, y, yaw, v)``, shape ``(4,)``.
            u_norm: Normalized control, shape ``(2,)``.

        Returns:
            Next state, shape ``(4,)``.
        """
        a, steer = self.physical_controls(u_norm)
        x, y, yaw, v = state[0], state[1], state[2], state[3]

        v_next = jnp.clip(v + self.dt * a, self.v_min, self.v_max)
        x_next = x + self.dt * v_next * jnp.cos(yaw)
        y_next = y + self.dt * v_next * jnp.sin(yaw)
        yaw_next = yaw + self.dt * v_next / self.wheelbase * jnp.tan(steer)

        return jnp.stack([x_next, y_next, yaw_next, v_next])

    def rollout(
        self,
        state: jnp.ndarray,      # (4,)
        u_norm: jnp.ndarray,     # (H, 2)
    ) -> jnp.ndarray:            # (H, 4)
        """Roll the model forward over a control sequence.

        Args:
            state: Initial ``(x, y, yaw, v)``, shape ``(4,)``.
            u_norm: Normalized controls, shape ``(H, 2)``.

        Returns:
            States after each control, shape ``(H, 4)``.
        """

        def body(s: jnp.ndarray, u: jnp.ndarray):
            s = self.step_state(s, u)
            return s, s

        _, traj = jax.lax.scan(body, state, u_norm)
        return traj


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def obstacle_gaps(
    positions: jnp.ndarray,       # (..., 2)
    obstacles: jnp.ndarray,       # (..., K, 2) or (K, 2)
    radii: jnp.ndarray,           # (K,)
    vehicle_radius: float,
) -> jnp.ndarray:                 # (..., K)
    """Signed clearance between the vehicle disc and each obstacle.

    Positive values are clearance, negative values are penetration.
    Supports both static ``(K, 2)`` and time-varying ``(..., K, 2)``
    obstacle center arrays broadcastable against ``positions[..., None, :]``.

    Args:
        positions: Vehicle centers, shape ``(..., 2)``.
        obstacles: Obstacle centers, shape ``(K, 2)`` or ``(..., K, 2)``.
        radii: Obstacle radii, shape ``(K,)``.
        vehicle_radius: Vehicle disc radius.

    Returns:
        Gaps, shape ``(..., K)``.
    """
    dist = jnp.linalg.norm(positions[..., None, :] - obstacles, axis=-1)
    return dist - (radii + vehicle_radius)


# ---------------------------------------------------------------------------
# Planning target
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VehiclePlanningTarget:
    """Cost-as-target over normalized control sequences.

    Satisfies :class:`etd.types.Target` with ``dim = 2 * horizon``.

    Attributes:
        start: Current vehicle state ``(x, y, yaw, v)``, shape ``(4,)``.
        goal: Goal position, shape ``(2,)``.
        obstacles: Obstacle centers, shape ``(K, 2)``.
        obstacle_radii: Obstacle radii, shape ``(K,)``.
        horizon: Rollout length *H* in control steps (static).
        model: Vehicle dynamics (static).
        vehicle_radius: Vehicle disc radius.
        safe_margin: Preferred clearance beyond the contact distance.
        goal_weight: Weight on the per-step squared goal distance.
        terminal_weight: Weight on the squared terminal goal distance.
        obstacle_weight: Weight on squared clearance intrusion.
        control_weight: Weight on squared normalized control effort.
        smooth_weight: Weight on squared control differences.
        box_weight: Weight on squared normalized-control box violation.
            Without it the cost is flat beyond ``|u| = 1`` (the dynamics
            saturate), so particles drift arbitrarily far outside the box.
        temperature: Target temperature; ``log_prob = -cost / temperature``.
    """

    start: jnp.ndarray
    goal: jnp.ndarray
    obstacles: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0, 2), dtype=jnp.float32),
    )
    obstacle_radii: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0,), dtype=jnp.float32),
    )
    obstacle_velocities: jnp.ndarray | None = None
    horizon: int = 30
    model: VehicleModel = VehicleModel()
    vehicle_radius: float = 0.3
    safe_margin: float = 0.5
    goal_weight: float = 1.0
    terminal_weight: float = 20.0
    obstacle_weight: float = 200.0
    control_weight: float = 0.05
    smooth_weight: float = 0.2
    box_weight: float = 100.0
    temperature: float = 5.0

    @property
    def dim(self) -> int:
        """Dimension of the control-sequence space, ``2 * horizon``."""
        return 2 * self.horizon

    @property
    def resolved_velocities(self) -> jnp.ndarray:
        """Obstacle velocities, defaulting to zeros with shape ``(K, 2)``."""
        if self.obstacle_velocities is None:
            return jnp.zeros_like(self.obstacles)
        return self.obstacle_velocities

    def obstacle_positions_over_horizon(self) -> jnp.ndarray:
        """Predicted obstacle centers at each rollout step, shape ``(H, K, 2)``."""
        t = (
            jnp.arange(1, self.horizon + 1, dtype=self.obstacles.dtype)
            * self.model.dt
        )[:, None, None]  # (H, 1, 1)
        return self.obstacles[None, :, :] + t * self.resolved_velocities[None, :, :]

    def rollout_sequences(
        self, controls: jnp.ndarray,   # (N, 2H)
    ) -> jnp.ndarray:                  # (N, H, 4)
        """Roll out a batch of control sequences from ``start``.

        Args:
            controls: Flattened normalized controls, shape ``(N, 2H)``.

        Returns:
            Predicted states, shape ``(N, H, 4)``.
        """
        u = controls.reshape(controls.shape[0], self.horizon, 2)
        return jax.vmap(lambda seq: self.model.rollout(self.start, seq))(u)

    def cost(
        self, controls: jnp.ndarray,   # (N, 2H)
    ) -> jnp.ndarray:                  # (N,)
        """Evaluate the planning cost of a batch of control sequences.

        Terms: per-step goal distance, terminal goal distance, obstacle
        clearance intrusion, control effort, control smoothness.

        Args:
            controls: Flattened normalized controls, shape ``(N, 2H)``.

        Returns:
            Costs, shape ``(N,)``.  Lower is better.
        """
        n = controls.shape[0]
        u = controls.reshape(n, self.horizon, 2)

        traj = self.rollout_sequences(controls)          # (N, H, 4)
        pos = traj[..., :2]                              # (N, H, 2)

        d_goal = jnp.linalg.norm(pos - self.goal, axis=-1)          # (N, H)
        tracking = jnp.sum(d_goal ** 2, axis=1) * self.goal_weight
        terminal = d_goal[:, -1] ** 2 * self.terminal_weight

        obs_traj = self.obstacle_positions_over_horizon()            # (H, K, 2)
        gaps = obstacle_gaps(
            pos, obs_traj[None, :, :, :], self.obstacle_radii, self.vehicle_radius,
        )                                                            # (N, H, K)
        intrusion = jnp.maximum(self.safe_margin - gaps, 0.0)
        obstacle_cost = jnp.sum(intrusion ** 2, axis=(1, 2)) * self.obstacle_weight

        u_clip = jnp.clip(u, -1.0, 1.0)
        control = jnp.sum(u_clip ** 2, axis=(1, 2)) * self.control_weight
        smooth = (
            jnp.sum(jnp.diff(u_clip, axis=1) ** 2, axis=(1, 2))
            * self.smooth_weight
        )
        exceed = jnp.maximum(jnp.abs(u) - 1.0, 0.0)
        box = jnp.sum(exceed ** 2, axis=(1, 2)) * self.box_weight

        total = tracking + terminal + obstacle_cost + control + smooth + box
        return total

    def log_prob(self, x: jnp.ndarray) -> jnp.ndarray:
        """Log-density of the planning target.

        Args:
            x: Flattened normalized controls, shape ``(N, 2H)``.

        Returns:
            ``-cost(x) / temperature``, shape ``(N,)``.
        """
        return -self.cost(x) / self.temperature

    def score(self, x: jnp.ndarray) -> jnp.ndarray:
        """Score function; identically zero.

        The planners run ETD with ``proposal.type="score_free"``, so
        the target is never differentiated.

        Args:
            x: Flattened normalized controls, shape ``(N, 2H)``.

        Returns:
            Zeros, shape ``(N, 2H)``.
        """
        return jnp.zeros_like(x)


# All numeric fields except ``horizon``/``model`` are leaves, so the target
# can travel through ``jax.jit`` / ``lax.scan`` without recompilation when
# the vehicle state or the goal changes.
jax.tree_util.register_dataclass(
    VehiclePlanningTarget,
    data_fields=[
        "start", "goal", "obstacles", "obstacle_radii", "obstacle_velocities",
        "vehicle_radius", "safe_margin", "goal_weight", "terminal_weight",
        "obstacle_weight", "control_weight", "smooth_weight", "box_weight",
        "temperature",
    ],
    meta_fields=["horizon", "model"],
)


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    """Closed-loop planning problem: start state, goal, circular obstacles.

    Holds the cost weights so that both the per-frame planning target and
    the running cost used for scoring are built from one source.

    Attributes:
        initial_state: ``(x, y, yaw, v)`` at t = 0, shape ``(4,)``.
        goal: Goal position, shape ``(2,)``.
        obstacles: Obstacle centers, shape ``(K, 2)``.
        obstacle_radii: Obstacle radii, shape ``(K,)``.
        model: Vehicle dynamics.
        vehicle_radius: Vehicle disc radius.
        safe_margin: Preferred clearance beyond the contact distance.
        goal_weight: Weight on squared goal distance per step.
        terminal_weight: Weight on squared terminal goal distance.
        obstacle_weight: Weight on squared clearance intrusion.
        control_weight: Weight on squared normalized control effort.
        smooth_weight: Weight on squared control differences.
        box_weight: Weight on squared normalized-control box violation.
        temperature: Target temperature.
        goal_tolerance: Distance to the goal counted as arrival, in meters.
    """

    initial_state: jnp.ndarray
    goal: jnp.ndarray
    obstacles: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0, 2), dtype=jnp.float32),
    )
    obstacle_radii: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0,), dtype=jnp.float32),
    )
    obstacle_velocities: jnp.ndarray | None = None
    model: VehicleModel = VehicleModel()
    vehicle_radius: float = 0.3
    safe_margin: float = 0.5
    goal_weight: float = 1.0
    terminal_weight: float = 20.0
    obstacle_weight: float = 200.0
    control_weight: float = 0.05
    smooth_weight: float = 0.2
    box_weight: float = 100.0
    temperature: float = 5.0
    goal_tolerance: float = 0.4

    @property
    def resolved_velocities(self) -> jnp.ndarray:
        """Obstacle velocities, defaulting to zeros with shape ``(K, 2)``."""
        if self.obstacle_velocities is None:
            return jnp.zeros_like(self.obstacles)
        return self.obstacle_velocities

    @property
    def has_dynamic_obstacles(self) -> bool:
        """Whether any obstacle has non-zero velocity."""
        return self.obstacle_velocities is not None

    def advance_obstacles(self, dt: float | None = None) -> Scenario:
        """Return a copy of the scenario with obstacles stepped by *dt*.

        Args:
            dt: Time increment in seconds.  Defaults to ``self.model.dt``.

        Returns:
            Updated :class:`Scenario` with shifted ``obstacles``.
        """
        if self.obstacle_velocities is None or self.obstacles.shape[0] == 0:
            return self
        step_dt = self.model.dt if dt is None else dt
        return replace(
            self,
            obstacles=self.obstacles + step_dt * self.obstacle_velocities,
        )

    def target(
        self,
        start: jnp.ndarray,
        horizon: int,
        temperature: float | None = None,
    ) -> VehiclePlanningTarget:
        """Build the planning target for the current state.

        Args:
            start: Current vehicle state, shape ``(4,)``.
            horizon: Rollout length *H*.
            temperature: Target temperature.  ``None`` uses this
                scenario's value.  The planners pass their own shared
                ``PlannerConfig.temperature`` so that both see the same
                landscape.

        Returns:
            The corresponding :class:`VehiclePlanningTarget`.
        """
        return VehiclePlanningTarget(
            start=start,
            goal=self.goal,
            obstacles=self.obstacles,
            obstacle_radii=self.obstacle_radii,
            obstacle_velocities=self.resolved_velocities,
            horizon=horizon,
            model=self.model,
            vehicle_radius=self.vehicle_radius,
            safe_margin=self.safe_margin,
            goal_weight=self.goal_weight,
            terminal_weight=self.terminal_weight,
            obstacle_weight=self.obstacle_weight,
            control_weight=self.control_weight,
            smooth_weight=self.smooth_weight,
            box_weight=self.box_weight,
            temperature=self.temperature if temperature is None else temperature,
        )

    def gaps(self, position: jnp.ndarray) -> jnp.ndarray:
        """Signed clearance to every obstacle, shape ``(K,)``.

        Args:
            position: Vehicle center, shape ``(2,)``.
        """
        return obstacle_gaps(
            position, self.obstacles, self.obstacle_radii, self.vehicle_radius,
        )

    def min_gap(self, position: jnp.ndarray) -> jnp.ndarray:
        """Smallest signed clearance over obstacles, scalar.

        Returns ``inf`` when the scenario has no obstacles.

        Args:
            position: Vehicle center, shape ``(2,)``.
        """
        if self.obstacles.shape[0] == 0:
            return jnp.asarray(jnp.inf)
        return jnp.min(self.gaps(position))

    def swept_min_gap(
        self,
        state: jnp.ndarray,      # (4,)
        u_norm: jnp.ndarray,     # (2,)
        n_substeps: int = 5,
    ) -> jnp.ndarray:            # scalar
        """Smallest clearance along the segment a control sweeps out.

        Checking only frame boundaries misses grazes: at ``dt = 0.1`` and
        ``v_max = 2.0`` the vehicle moves up to 0.2 m between checks, and
        a disc can clip an obstacle entirely between samples.  This
        interpolates the straight segment between consecutive poses and
        takes the minimum clearance over it.

        Args:
            state: State the control is applied from, shape ``(4,)``.
            u_norm: Normalized control, shape ``(2,)``.
            n_substeps: Number of interior samples, ``>= 1``.

        Returns:
            Minimum signed clearance over the segment, scalar.
        """
        if self.obstacles.shape[0] == 0:
            return jnp.asarray(jnp.inf)
        nxt = self.model.step_state(state, u_norm)
        s = jnp.linspace(0.0, 1.0, n_substeps + 2)               # (S,)
        positions = state[:2] + s[:, None] * (nxt[:2] - state[:2])  # (S, 2)
        obs_pos = (
            self.obstacles[None, :, :]
            + (s * self.model.dt)[:, None, None] * self.resolved_velocities[None, :, :]
        )                                                        # (S, K, 2)
        gaps = obstacle_gaps(
            positions, obs_pos, self.obstacle_radii, self.vehicle_radius,
        )
        return jnp.min(gaps)

    def stage_cost(
        self,
        state: jnp.ndarray,      # (4,)
        u_norm: jnp.ndarray,     # (2,)
    ) -> jnp.ndarray:            # scalar
        """Running cost of one executed step; identical for all planners.

        Args:
            state: State the control is applied from, shape ``(4,)``.
            u_norm: Normalized control, shape ``(2,)``.

        Returns:
            Scalar cost.
        """
        d_goal = jnp.linalg.norm(state[:2] - self.goal)
        gap = self.min_gap(state[:2])
        intrusion = jnp.maximum(self.safe_margin - gap, 0.0)
        u = jnp.clip(u_norm, -1.0, 1.0)
        return (
            self.goal_weight * d_goal ** 2
            + self.obstacle_weight * intrusion ** 2
            + self.control_weight * jnp.sum(u ** 2)
        )


jax.tree_util.register_dataclass(
    Scenario,
    data_fields=[
        "initial_state", "goal", "obstacles", "obstacle_radii",
        "obstacle_velocities",
        "vehicle_radius", "safe_margin", "goal_weight", "terminal_weight",
        "obstacle_weight", "control_weight", "smooth_weight", "box_weight",
        "temperature", "goal_tolerance",
    ],
    meta_fields=["model"],
)
