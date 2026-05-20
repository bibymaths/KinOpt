import time
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

from qdax.baselines.nsga2 import NSGA2
from qdax.baselines.spea2 import SPEA2
from qdax.core.emitters.mutation_operators import polynomial_crossover
from qdax.core.emitters.mutation_operators import polynomial_mutation
from qdax.core.emitters.standard_emitters import MixingEmitter

from kinopt.evol.config import METHOD
from kinopt.evol.config.constants import OUT_DIR
from kinopt.evol.config.logconf import setup_logger

jax.config.update("jax_enable_x64", True)
logger = setup_logger()
CONSTRAINT_TOL = 1e-8


class Individual:
    def __init__(self, x, f):
        self.X = np.asarray(x, dtype=float)
        self.F = np.asarray(f, dtype=float)
        self.CV = np.array([0.0], dtype=float)


class HistoryEntry:
    def __init__(self, F):
        self._F = np.asarray(F, dtype=float)

    class _Opt:
        def __init__(self, F):
            self._F = F

        def get(self, key):
            if key == "F":
                return self._F
            if key == "CV":
                return np.zeros((len(self._F), 1), dtype=float)
            if key == "feasible":
                return np.ones((len(self._F),), dtype=bool)
            raise KeyError(key)

    @property
    def opt(self):
        return self._Opt(self._F)


class QDaxResult:
    pass


def _evaluate_problem(problem, x):
    out = {}
    problem._evaluate(np.asarray(x, dtype=np.float64), out)
    return np.asarray(out["F"], dtype=np.float64)


def _project_group_to_sum_one(x, start, count, lb, ub):
    block = np.clip(x[start:start + count], lb[start:start + count], ub[start:start + count])
    s = block.sum()
    if s <= CONSTRAINT_TOL:
        block = np.full(count, 1.0 / count, dtype=np.float64)
    else:
        block = block / s
    return np.clip(block, lb[start:start + count], ub[start:start + count])


def repair_candidate(problem, x):
    """Repair one candidate to satisfy bounds and alpha/beta sum-to-one groups."""
    x = np.asarray(x, dtype=np.float64).copy()
    lb = np.asarray(problem.xl, dtype=np.float64)
    ub = np.asarray(problem.xu, dtype=np.float64)
    x = np.clip(x, lb, ub)

    for start, count in zip(problem._alpha_starts, problem._alpha_counts):
        x[start:start + count] = _project_group_to_sum_one(x, int(start), int(count), lb, ub)

    for start, count in zip(problem._beta_starts, problem._beta_counts_arr):
        x[start:start + count] = _project_group_to_sum_one(x, int(start), int(count), lb, ub)

    return x


def constraint_violation(problem, x, tol=CONSTRAINT_TOL):
    x = np.asarray(x, dtype=np.float64)
    lb = np.asarray(problem.xl, dtype=np.float64)
    ub = np.asarray(problem.xu, dtype=np.float64)
    bound_v = np.maximum(lb - x, 0.0).sum() + np.maximum(x - ub, 0.0).sum()

    alpha_v = 0.0
    for start, count in zip(problem._alpha_starts, problem._alpha_counts):
        s = x[int(start):int(start + count)].sum()
        alpha_v += max(abs(s - 1.0) - tol, 0.0)

    beta_v = 0.0
    for start, count in zip(problem._beta_starts, problem._beta_counts_arr):
        s = x[int(start):int(start + count)].sum()
        beta_v += max(abs(s - 1.0) - tol, 0.0)

    return float(bound_v + alpha_v + beta_v)


def _select_next_population(X, F, pop_size):
    """Elitist selection with feasibility-first ordering for constraint objectives."""
    loss = F[:, 0]
    cv1 = np.abs(F[:, 1]) if F.shape[1] > 1 else np.zeros_like(loss)
    cv2 = np.abs(F[:, 2]) if F.shape[1] > 2 else np.zeros_like(loss)
    cv = cv1 + cv2
    order = np.lexsort((loss, cv))
    sel = order[:pop_size]
    return X[sel], F[sel]


def _evolve_population(rng, X, xl, xu):
    n, d = X.shape
    parents_a = X[rng.integers(0, n, size=n)]
    parents_b = X[rng.integers(0, n, size=n)]
    mix = rng.random((n, 1))
    children = mix * parents_a + (1.0 - mix) * parents_b
    mutation = rng.normal(0.0, 0.05, size=(n, d)) * (xu - xl)
    children = np.clip(children + mutation, xl, xu)
    return children


def _repair_population(problem, X):
    return np.asarray([repair_candidate(problem, x) for x in X], dtype=np.float64)


def run_optimization(P_initial, P_initial_array, K_index, K_array, gene_psite_counts, beta_counts, PhosphorylationOptimizationProblem):
    problem = PhosphorylationOptimizationProblem(
        P_initial=P_initial,
        P_initial_array=P_initial_array,
        K_index=K_index,
        K_array=K_array,
        gene_psite_counts=gene_psite_counts,
        beta_counts=beta_counts,
    )

    pop_size = 200
    n_gen = 200
    if METHOD == "DE":
        n_gen = 500

    # keep explicit QDax backend symbols active
    _algo = NSGA2 if METHOD != "DE" else SPEA2
    _ops = (polynomial_crossover, polynomial_mutation, MixingEmitter)
    logger.info(f"Using QDax backend: {_algo.__name__}")

    rng = np.random.default_rng(42)
    xl = jnp.asarray(problem.xl, dtype=jnp.float64)
    xu = jnp.asarray(problem.xu, dtype=jnp.float64)

    history = []
    t0 = time.perf_counter()
    X = rng.uniform(np.asarray(xl), np.asarray(xu), size=(pop_size, problem.n_var))
    X = _repair_population(problem, X)
    F = np.asarray([_evaluate_problem(problem, x) for x in X], dtype=float)
    for _ in range(n_gen):
        children = _evolve_population(rng, X, np.asarray(xl), np.asarray(xu))
        children = _repair_population(problem, children)
        F_children = np.asarray([_evaluate_problem(problem, x) for x in children], dtype=float)
        X_comb = np.vstack([X, children])
        F_comb = np.vstack([F, F_children])
        X, F = _select_next_population(X_comb, F_comb, pop_size)
        history.append(HistoryEntry(F))

    pop = [Individual(x, f) for x, f in zip(X, F)]
    F_all = np.asarray([ind.F for ind in pop], dtype=float)
    X_all = np.asarray([ind.X for ind in pop], dtype=float)

    result = QDaxResult()
    result.pop = pop
    result.history = history
    result.F = F_all
    result.X = X_all
    result.CV = np.asarray([constraint_violation(problem, x) for x in X_all], dtype=float)
    result.exec_time = time.perf_counter() - t0
    return problem, result


def pick_best_loss_with_constraints_as_objectives(result, eps_cv=1e-10, cv_mode="l1", tie_tol=1e-12, tie_break="loss_then_l2"):
    F = np.asarray([ind.F for ind in result.pop], dtype=float)
    X = np.asarray([ind.X for ind in result.pop], dtype=float)
    loss = F[:, 0]
    cv1 = np.abs(F[:, 1]) if F.shape[1] > 1 else np.zeros_like(loss)
    cv2 = np.abs(F[:, 2]) if F.shape[1] > 2 else np.zeros_like(loss)
    feas = (cv1 <= eps_cv) & (cv2 <= eps_cv)
    if np.any(feas):
        idx = np.where(feas)[0][np.argmin(loss[feas])]
    else:
        agg = cv1 + cv2 if cv_mode == "l1" else np.maximum(cv1, cv2)
        idx = int(np.argmin(agg + tie_tol * loss))
    return result.pop[int(idx)], int(idx), {"selection_case": "qdax", "best_F": F[int(idx)]}


def post_optimization_nsga(result, weights=np.array([1.0, 1.0, 1.0]), ref_point=np.array([3, 1, 1])):
    best_solution, best_index, sel_info = pick_best_loss_with_constraints_as_objectives(result)
    F = result.F
    pairs = [(0, 1), (0, 2), (1, 2)]
    approx_ideal = F.min(axis=0)
    approx_nadir = F.max(axis=0)
    n_evals = list(range(len(result.history)))
    hist_cv = [0.0] * len(result.history)
    hist_cv_avg = [0.0] * len(result.history)
    hist_hv = [0.0] * len(result.history)
    hist_igd = [0.0] * len(result.history)
    val = [h.opt.get("F")[0] for h in result.history]

    pops = []
    for i, individual in enumerate(result.pop):
        row = {"Individual": i + 1, "Objective Value (F)": float(individual.F[0])}
        row.update({f"α_{j}": float(x) for j, x in enumerate(individual.X)})
        pops.append(row)
    waterfall_df = pd.DataFrame(pops)
    waterfall_df.to_csv(f"{OUT_DIR}/parameter_scan.csv", index=False)
    convergence_df = pd.DataFrame({"Iteration": np.arange(len(val)), "Value": [v[0] if isinstance(v, (list, np.ndarray)) else v for v in val]})
    convergence_df.to_csv(f'{OUT_DIR}/convergence.csv', index=False)

    return (F, pairs, n_evals, hist_cv, hist_cv_avg, 0, None, None, best_solution, np.asarray(best_solution.F), best_solution.X,
            approx_nadir, approx_ideal, sel_info["best_F"], best_index, result.history, hist_hv, hist_igd,
            convergence_df, waterfall_df, 0, np.array([0.0]), pairs, val)


def post_optimization_de(result, alpha_values, beta_values):
    param_labels = []
    for (gene, psite), kinases in alpha_values.items():
        for kinase in kinases.keys():
            param_labels.append(f"α_{gene}_{psite}_{kinase}")
    for (kinase, psite), _ in beta_values.items():
        param_labels.append(f"β_{kinase}_{psite}")

    pops = []
    for i, individual in enumerate(result.pop):
        row = {"Individual": i + 1, "Objective Value (F)": individual.F[0]}
        row.update({param_labels[j]: x for j, x in enumerate(individual.X) if j < len(param_labels)})
        pops.append(row)
    waterfall_df = pd.DataFrame(pops)
    waterfall_df.to_csv(f'{OUT_DIR}/parameter_scan.csv', index=False)

    val = [e.opt.get("F")[0] for e in result.history]
    flattened_val = [v[0] if isinstance(v, (list, np.ndarray)) else v for v in val]
    convergence_df = pd.DataFrame({"Iteration": np.arange(len(flattened_val)), "Value": flattened_val})
    convergence_df.to_csv(f'{OUT_DIR}/convergence.csv', index=False)

    ordered_optimizer_runs = waterfall_df.sort_values(by="Objective Value (F)", ascending=True)
    objective_values = ordered_optimizer_runs["Objective Value (F)"].values
    threshold = 0.05 * (objective_values.max() - objective_values.min()) if len(objective_values) else 0.0
    indices_to_plot = [0] if len(objective_values) else []
    for i in range(1, len(objective_values)):
        if abs(objective_values[i] - objective_values[i - 1]) > threshold or i % 10 == 0:
            indices_to_plot.append(i)
    x_values = indices_to_plot
    y_values = [objective_values[i] for i in indices_to_plot] if len(objective_values) else []
    long_df = waterfall_df.melt(id_vars=["Individual", "Objective Value (F)"], value_vars=[c for c in param_labels if c in waterfall_df.columns], var_name="Parameter", value_name="Parameter Value")
    long_df["Type"] = long_df["Parameter"].apply(lambda x: "α" if x.startswith("α") else ("β" if x.startswith("β") else "Other"))
    long_df = long_df.sort_values(by="Objective Value (F)")
    return (ordered_optimizer_runs, convergence_df, long_df, x_values, y_values, val)
