import time
import numpy as np
import jax
import jax.numpy as jnp
from jaxopt import LBFGS, ProjectedGradient
from jaxopt.projection import projection_box, projection_non_negative
from dataclasses import dataclass
from joblib import Parallel, delayed
from kinopt.local.config.logconf import setup_logger

logger = setup_logger()
jax.config.update("jax_enable_x64", True)

def run_optimization(obj_fun, params_initial, opt_method, bounds, constraints):
    """
    Run optimization using the specified method.

    Args:
        obj_fun: Objective function to minimize.
        params_initial: Initial parameters for the optimization.
        opt_method: Optimization method to use (e.g., 'SLSQP', 'trust-constr').
        bounds: Bounds for the parameters.
        constraints: Constraints for the optimization.

    Returns:
        result: Result of the optimization.
        optimized_params: Optimized parameters.
    """
    method = str(opt_method).strip().lower()
    x0 = jnp.asarray(params_initial, dtype=jnp.float64)
    lb = jnp.asarray([b[0] for b in bounds], dtype=jnp.float64)
    ub = jnp.asarray([b[1] for b in bounds], dtype=jnp.float64)

    def loss(x):
        # Keep JAX tracers alive for gradient-based solvers.
        return jnp.asarray(obj_fun(x), dtype=jnp.float64)

    def _constraint_penalty(x):
        if not constraints:
            return jnp.array(0.0, dtype=jnp.float64)
        penalty = jnp.array(0.0, dtype=jnp.float64)
        for c in constraints:
            ctype = c.get("type", "eq") if isinstance(c, dict) else "eq"
            cfun = c.get("fun") if isinstance(c, dict) else None
            if cfun is None:
                continue
            val = jnp.asarray(cfun(np.asarray(x, dtype=np.float64)), dtype=jnp.float64)
            if ctype == "eq":
                penalty = penalty + jnp.sum(jnp.square(val))
            elif ctype == "ineq":
                penalty = penalty + jnp.sum(jnp.square(jnp.minimum(val, 0.0)))
            else:
                raise ValueError(f"Unsupported constraint type: {ctype}")
        return penalty

    def penalized_loss(x):
        return loss(x) + 1e4 * _constraint_penalty(x)

    result = None
    if method in {"l-bfgs-b", "lbfgs", "slsqp", "trust-constr", "trust_constr"}:
        # Map legacy local solver names onto JAXopt bounded projected gradient.
        pg = ProjectedGradient(fun=penalized_loss, projection=projection_box, maxiter=20000)
        result = pg.run(x0, hyperparams_proj=(lb, ub))
        x_opt = np.asarray(result.params, dtype=float)
    elif method in {"non-negative", "nonnegative"}:
        pg = ProjectedGradient(fun=penalized_loss, projection=projection_non_negative, maxiter=20000)
        result = pg.run(x0)
        x_opt = np.asarray(result.params, dtype=float)
    elif method in {"unconstrained", "lbfgs-unconstrained"}:
        solver = LBFGS(fun=penalized_loss, maxiter=20000)
        result = solver.run(x0)
        x_opt = np.asarray(result.params, dtype=float)
    else:
        raise ValueError(
            f"Unsupported local solver '{opt_method}'. "
            "Supported mappings: SLSQP/L-BFGS-B/trust-constr -> ProjectedGradient(box), "
            "non-negative -> ProjectedGradient(non-negative), unconstrained -> LBFGS."
        )

    class JaxoptResult:
        pass
    out = JaxoptResult()
    out.x = x_opt
    out.fun = float(obj_fun(x_opt))
    out.success = True
    out.constr_violation = float(_constraint_penalty(jnp.asarray(x_opt, dtype=jnp.float64)))
    out.jaxopt_state = result.state if hasattr(result, "state") else None
    return out, out.x


@dataclass
class StartOutcome:
    """
    Outcome of a single optimization start.

    :param start_id: ID of the start.
    :param seed: Seed used for the start.
    :param result: Result of the optimization.
    :param optimized_params: Optimized parameters.
    :param fun: Objective function value.
    :param success: Whether the optimization was successful.
    :param constr_violation: Constraint violation.
    :param runtime_s: Runtime of the optimization.
    """
    start_id: int
    seed: int
    result: object
    optimized_params: np.ndarray
    fun: float
    success: bool
    constr_violation: float
    runtime_s: float


def _get_attr(x, name, default=None):
    """
    Get attribute or dict item from x by name, with default fallback.

    Args:
        x: Object or dict to get attribute/item from.
        name: Name of the attribute/item.
        default: Default value if not found.

    Returns:
        Value of the attribute/item or default.
    """
    if hasattr(x, name):
        return getattr(x, name)
    if isinstance(x, dict) and name in x:
        return x[name]
    return default


def _extract_fun(result):
    """
    Extract objective function value from result.

    Args:
        result: Result of the optimization.
    Returns:
        float: Objective function value.
    """
    fun = _get_attr(result, "fun", None)
    if fun is None:
        # some optimizers use "fval" or similar
        fun = _get_attr(result, "fval", np.inf)
    return float(fun)


def _extract_success(result):
    """
    Extract success flag from result.

    Args:
        result: Result of the optimization.
    Returns:
        bool: Success flag.
    """
    s = _get_attr(result, "success", None)
    if s is None:
        # being conservative: treat missing as False
        return False
    return bool(s)


def _extract_constr_violation(result):
    """
    Extract constraint violation from result.

    Args:
        result: Result of the optimization.
    Returns:
        float: Constraint violation.
    """
    cv = _get_attr(result, "constr_violation", None)
    if cv is None:
        cv = _get_attr(result, "maxcv", None)
    if cv is None:
        # if optimizer doesn’t expose it, we cannot know; default to 0
        return 0.0
    return float(cv)


def _sample_initial(params_initial, bounds, rng, strategy="jitter", jitter_scale=0.15):
    """
    Produce a new start point within bounds with minimal assumptions.

    strategy:
      - "jitter": multiplicative jitter around current init, then clip to bounds
      - "uniform": full random in bounds
      - "hybrid": mostly jitter, sometimes uniform
    """
    p0 = np.asarray(params_initial, dtype=float).copy()

    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)

    if strategy == "uniform":
        p = rng.uniform(lb, ub)
        return p

    if strategy == "hybrid":
        if rng.random() < 0.25:
            return rng.uniform(lb, ub)
        # else fall through to jitter

    # default: jitter
    # If p0 can be 0, additive jitter is safer than multiplicative-only
    span = (ub - lb)
    noise = rng.normal(loc=0.0, scale=jitter_scale, size=p0.shape)
    p = p0 + noise * span
    p = np.clip(p, lb, ub)
    return p


def _run_one_start(start_id, seed, obj_fun, params_initial, opt_method, bounds, constraints,
                   init_strategy="hybrid", jitter_scale=0.15):
    """
    Run a single optimization start.
    
    Args:
        start_id: ID of the start.
        seed: Seed for random number generation.
        obj_fun: Objective function to optimize.
        params_initial: Initial parameters for optimization.
        opt_method: Optimization method to use.
        bounds: Parameter bounds for optimization.
        constraints: Constraints for optimization.
        init_strategy: Strategy for sampling initial parameters.
        jitter_scale: Scale for jittering initial parameters.

    Returns:
        StartOutcome: Outcome of the optimization start.

    """
    rng = np.random.default_rng(seed)
    p0 = _sample_initial(params_initial, bounds, rng, strategy=init_strategy, jitter_scale=jitter_scale)

    t0 = time.time()
    result, optimized_params = run_optimization(obj_fun, p0, opt_method, bounds, constraints)
    runtime_s = time.time() - t0

    fun = _extract_fun(result)
    success = _extract_success(result)
    cv = _extract_constr_violation(result)

    logger.info(f"[Start {start_id}] fun={fun:.6g} cv={cv:.3g} success={success} runtime={runtime_s:.2f}s")

    return StartOutcome(
        start_id=start_id,
        seed=seed,
        result=result,
        optimized_params=np.asarray(optimized_params, dtype=float),
        fun=fun,
        success=success,
        constr_violation=cv,
        runtime_s=runtime_s
    )


def multistart_run_optimization(obj_fun, params_initial, opt_method, bounds, constraints,
                                n_starts=24, n_jobs=-1, base_seed=1234,
                                init_strategy="hybrid", jitter_scale=0.15, prefer_feasible=True,
                                logger=None):
    """
    Runs run_optimization multiple times in parallel and returns (best_result, best_params, outcomes).

    Selection logic (sophisticated but simple):
      1) If prefer_feasible: prefer (cv <= 0) or smallest constraint violation.
      2) Then lowest objective.
      3) Then success=True as tie-breaker.
      4) Then shortest runtime as final tie-breaker.

    Args:
        obj_fun: Objective function to optimize.
        params_initial: Initial parameters for optimization.
        opt_method: Optimization method to use (e.g., 'SLSQP', 'trust-constr').
        bounds: Parameter bounds for optimization.
        constraints: Constraints for optimization.
        n_starts: Number of optimization starts to run (default: 24).
        n_jobs: Number of parallel jobs to run. -1 means use all processors (default: -1).
        base_seed: Base seed for random number generation (default: 1234).
        init_strategy: Strategy for sampling initial parameters: 'jitter', 'uniform', or 'hybrid' (default: 'hybrid').
        jitter_scale: Scale for jittering initial parameters (default: 0.15).
        prefer_feasible: If True, prefer feasible solutions over infeasible ones (default: True).
        logger: Logger instance for logging messages (default: None).

    Returns:
        tuple: A tuple containing:
            - best_result: The optimization result object with the best outcome.
            - best_params: The optimized parameters corresponding to the best result.
            - outcomes: List of StartOutcome objects for all optimization starts.
    """
    seeds = [base_seed + i for i in range(n_starts)]

    if logger:
        logger.info(f"[Multistart] n_starts={n_starts}, n_jobs={n_jobs}, strategy={init_strategy}")

    outcomes = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_run_one_start)(
            i, seeds[i], obj_fun, params_initial, opt_method, bounds, constraints,
            init_strategy, jitter_scale
        )
        for i in range(n_starts)
    )

    # Rank outcomes
    def key(o: StartOutcome):
        # feasibility-first: smaller constraint violation preferred
        # if prefer_feasible, hard-prioritize feasible (cv <= 0 or very small)
        feasible = (o.constr_violation <= 1e-12)
        if prefer_feasible:
            return (
                0 if feasible else 1,           # feasible first
                o.constr_violation,             # then smallest violation
                o.fun,                          # then objective
                0 if o.success else 1,          # then success
                o.runtime_s                     # then runtime
            )
        return (o.fun, 0 if o.success else 1, o.constr_violation, o.runtime_s)

    best = min(outcomes, key=key)

    if logger:
        # brief summary
        best_feas = best.constr_violation <= 1e-12
        logger.info(
            f"[Multistart] Best start={best.start_id} seed={best.seed} "
            f"fun={best.fun:.6g} cv={best.constr_violation:.3g} "
            f"success={best.success} feasible={best_feas} runtime={best.runtime_s:.2f}s"
        )

    return best.result, best.optimized_params, outcomes
