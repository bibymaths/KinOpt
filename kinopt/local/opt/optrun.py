import time
import numpy as np
import jax
import jax.numpy as jnp
from jaxopt import LBFGS, LBFGSB, ProjectedGradient
from jaxopt.projection import projection_box, projection_non_negative
from dataclasses import dataclass
from joblib import Parallel, delayed
from scipy.optimize import minimize
from kinopt.local.config.logconf import setup_logger

logger = setup_logger()
jax.config.update("jax_enable_x64", True)

CONSTRAINT_TOL = 1e-8
OPT_SUCCESS_TOL = 1e-4
MAXITER = 200000
PENALTY_WEIGHT = 1e4
SLSQP_MAXITER = 20000  # as in the SciPy SLSQP backend of phoskintime@6eb04fa


def _run_scipy_slsqp(obj_fun, params_initial, bounds, constraints):
    """
    SciPy SLSQP with the equality constraints and bounds as hard constraints (no penalty), as used for the
    shipped KinOpt workbook. The objective is the same JAX function, jitted; gradients by finite differences
    (SciPy default, as before).
    """
    obj_jit = jax.jit(obj_fun)

    def f(x):
        return float(obj_jit(jnp.asarray(x, dtype=jnp.float64)))

    res = minimize(f, np.asarray(params_initial, dtype=np.float64), method="SLSQP",
                   bounds=bounds, constraints=constraints, options={"maxiter": SLSQP_MAXITER})
    x = np.asarray(res.x, dtype=np.float64)
    eq = np.array([float(c["fun"](x)) for c in constraints if c.get("type", "eq") == "eq"])
    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    bound_violation = np.maximum(np.maximum(lb - x, x - ub), 0.0)
    # Same measure as the JAXopt paths (sum of squared equality residuals); maxcv is the largest residual.
    res.constr_violation = float(np.sum(eq * eq) + np.sum(bound_violation ** 2))
    res.maxcv = float(max(np.max(np.abs(eq), initial=0.0), np.max(bound_violation, initial=0.0)))
    res.fun = f(x)
    res.success = bool(res.success)
    return res, x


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
    if method == "scipy-slsqp":
        return _run_scipy_slsqp(obj_fun, params_initial, bounds, constraints)
    x0 = jnp.asarray(params_initial, dtype=jnp.float64)
    lb = jnp.asarray([b[0] for b in bounds], dtype=jnp.float64)
    ub = jnp.asarray([b[1] for b in bounds], dtype=jnp.float64)

    def loss(x):
        # Keep JAX tracers alive for gradient-based solvers.
        # obj_fun must be JAX-compatible when called inside JAXopt.
        return jnp.asarray(obj_fun(x), dtype=jnp.float64)

    def _constraint_penalty_jax(x):
        """
        JAX-compatible quadratic penalty for scipy-style constraints.

        Important:
        Constraint functions must accept a JAX array and must not force
        conversion to NumPy internally. If a constraint function is still
        NumPy-only, it must be rewritten before it can be used by JAXopt.
        """
        if not constraints:
            return jnp.array(0.0, dtype=jnp.float64)

        penalty = jnp.array(0.0, dtype=jnp.float64)

        for c in constraints:
            ctype = c.get("type", "eq") if isinstance(c, dict) else "eq"
            cfun = c.get("fun") if isinstance(c, dict) else None

            if cfun is None:
                continue

            try:
                val = jnp.asarray(cfun(x), dtype=jnp.float64)
            except Exception as exc:
                raise TypeError(
                    "A constraint function is not JAX-compatible. "
                    "Rewrite constraint callables so they operate on jax.numpy arrays "
                    "and do not call np.asarray/np.array on traced values."
                ) from exc

            if ctype == "eq":
                penalty = penalty + jnp.sum(jnp.square(val))
            elif ctype == "ineq":
                # scipy-style inequality convention: fun(x) >= 0 is feasible.
                penalty = penalty + jnp.sum(jnp.square(jnp.minimum(val, 0.0)))
            else:
                raise ValueError(f"Unsupported constraint type: {ctype}")

        return penalty

    def _constraint_penalty_numpy(x):
        """
        Non-traced constraint penalty for final reporting only.
        This path can tolerate NumPy-style constraint functions.
        """
        if not constraints:
            return 0.0

        x_np = np.asarray(x, dtype=np.float64)
        penalty = 0.0

        for c in constraints:
            ctype = c.get("type", "eq") if isinstance(c, dict) else "eq"
            cfun = c.get("fun") if isinstance(c, dict) else None

            if cfun is None:
                continue

            val = np.asarray(cfun(x_np), dtype=np.float64)

            if ctype == "eq":
                penalty += float(np.sum(val * val))
            elif ctype == "ineq":
                penalty += float(np.sum(np.minimum(val, 0.0) ** 2))
            else:
                raise ValueError(f"Unsupported constraint type: {ctype}")

        return penalty

    def penalized_loss(x):
        return loss(x) + PENALTY_WEIGHT * _constraint_penalty_jax(x)

    result = None

    if method in {"l-bfgs-b", "lbfgs-b", "lbfgsb"}:
        # Closest JAXopt replacement for SciPy L-BFGS-B.
        solver = LBFGSB(
            fun=penalized_loss,
            maxiter=MAXITER,
            tol=OPT_SUCCESS_TOL,
        )
        result = solver.run(x0, bounds=(lb, ub))
        x_opt = np.asarray(result.params, dtype=float)

    elif method in {"slsqp", "trust-constr", "trust_constr"}:
        # JAXopt does not provide a direct SLSQP/trust-constr equivalent.
        # Use box-constrained LBFGSB with quadratic penalties for constraints.
        # This is closer to smooth constrained optimization than plain projected gradient.
        solver = LBFGSB(
            fun=penalized_loss,
            maxiter=MAXITER,
            tol=OPT_SUCCESS_TOL,
        )
        result = solver.run(x0, bounds=(lb, ub))
        x_opt = np.asarray(result.params, dtype=float)

    elif method in {"projected-gradient", "projected_gradient"}:
        # Keep projected gradient available explicitly, but do not use it as the default
        # replacement for all legacy SciPy solvers.
        pg = ProjectedGradient(
            fun=penalized_loss,
            projection=projection_box,
            maxiter=MAXITER,
            tol=OPT_SUCCESS_TOL,
        )
        result = pg.run(x0, hyperparams_proj=(lb, ub))
        x_opt = np.asarray(result.params, dtype=float)

    elif method in {"non-negative", "nonnegative"}:
        pg = ProjectedGradient(
            fun=penalized_loss,
            projection=projection_non_negative,
            maxiter=MAXITER,
            tol=OPT_SUCCESS_TOL,
        )
        result = pg.run(x0)
        x_opt = np.asarray(result.params, dtype=float)

    elif method in {"unconstrained", "lbfgs-unconstrained"}:
        solver = LBFGS(
            fun=penalized_loss,
            maxiter=MAXITER,
            tol=OPT_SUCCESS_TOL,
        )
        result = solver.run(x0)
        x_opt = np.asarray(result.params, dtype=float)

    else:
        raise ValueError(
            f"Unsupported local solver '{opt_method}'. "
            "Supported: scipy-slsqp (SciPy SLSQP, hard constraints), L-BFGS-B/lbfgsb, SLSQP/trust-constr via LBFGSB+penalty, "
            "projected-gradient, non-negative, unconstrained."
        )

    class JaxoptResult:
        pass

    out = JaxoptResult()
    out.x = x_opt
    out.fun = float(obj_fun(x_opt))
    out.success = True

    # SciPy OptimizeResult compatibility for downstream exporter code.
    # sheetutils.output_results expects these attributes to exist.
    state = result.state if hasattr(result, "state") else None
    iter_num = getattr(state, "iter_num", None) if state is not None else None
    error = getattr(state, "error", None) if state is not None else None

    try:
        nit = int(np.asarray(iter_num)) if iter_num is not None else 0
    except Exception:
        nit = 0

    try:
        final_error = float(np.asarray(error)) if error is not None else np.nan
    except Exception:
        final_error = np.nan

    constr_violation = float(_constraint_penalty_numpy(x_opt))

    converged = (
            np.isfinite(out.fun)
            and (
                    np.isfinite(final_error)
                    and final_error <= OPT_SUCCESS_TOL
            )
    )

    feasible = constr_violation <= CONSTRAINT_TOL

    out.success = bool(converged and feasible)
    out.status = 0 if out.success else 1

    out.message = (
        f"JAXopt {type(result).__name__} completed; "
        f"success={out.success}; "
        f"converged={converged}; "
        f"feasible={feasible}; "
        f"final_error={final_error:.6g}" if np.isfinite(final_error)
        else f"JAXopt {type(result).__name__} completed; final_error unavailable"
    )

    out.nit = nit
    out.nfev = max(nit + 1, 1)
    out.constr_violation = constr_violation
    out.maxcv = constr_violation
    out.jaxopt_state = state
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
      1) If prefer_feasible: feasible starts (cv <= CONSTRAINT_TOL) first.
      2) Then success=True first.
      3) Feasible starts: lowest objective, then smallest violation.
         Infeasible starts: smallest violation, then lowest objective.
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
        feasible = (o.constr_violation <= CONSTRAINT_TOL)
        if prefer_feasible:
            # Among feasible starts the objective decides; violation only orders infeasible starts
            return (
                0 if feasible else 1,  # feasible first
                0 if o.success else 1,  # converged/successful first
                o.fun if feasible else o.constr_violation,
                o.constr_violation if feasible else o.fun,
                o.runtime_s  # then runtime
            )
        return (o.fun, 0 if o.success else 1, o.constr_violation, o.runtime_s)

    best = min(outcomes, key=key)

    if logger:
        # brief summary
        best_feas = best.constr_violation <= CONSTRAINT_TOL
        logger.info(
            f"[Multistart] Best start={best.start_id} seed={best.seed} "
            f"fun={best.fun:.6g} cv={best.constr_violation:.3g} "
            f"success={best.success} feasible={best_feas} runtime={best.runtime_s:.2f}s"
        )

    return best.result, best.optimized_params, outcomes
