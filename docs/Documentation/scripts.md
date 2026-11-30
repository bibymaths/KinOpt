# Post-Processing Scripts

The `scripts/` directory contains stand-alone analysis and visualization utilities that operate on
the outputs of the main pipeline. These are not part of the installable package and are intended to
be run directly with Python from the project root.

---

## When to Run These Scripts

Run scripts **after** the main pipeline has produced result files (Excel exports, CSV predictions,
JSON parameters). The scripts require outputs from `kinopt`.

---

## Script Reference

### `curve_similarity.py`

**Purpose:** Compute per-row discrete Fréchet distances between "Observed" and "Estimated" curves
from `kinopt_results.xlsx`. Useful for ranking best/worst model fits.

**When to run:** After `kinopt` optimization.

**Inputs:**
- Excel file(s) with sheets named `"Observed"` and `"Estimated"` (wide format: one row per
  entity, columns are time points)

**Outputs:**
- CSV file with per-row Fréchet scores (lower = better fit)

**Example:**
```bash
python scripts/curve_similarity.py \
  --kinopt-xlsx data/kinopt_results.xlsx \
  --out-dir results_scripts
```

**Interpretation:**
- Fréchet distance = minimum "leash length" to walk both curves in order
- Lower is better; 0 means identical curves
- Scale-dependent: only compare values within the same dataset/scale

---
### `kinopt_network_readout.py`

**Purpose:** Read out the fitted network from a results workbook: the kinase activities
$a_k(t) = \sum_j \beta_{kj} X_{kj}(t)$, each kinase's contribution $\alpha_{ik}\, a_k(t)$ to each target site, and
in-silico knockouts (one α set to 0, the others renormalized).

**Inputs / outputs:** reads `data/kinopt_results.xlsx` (set in the script, `XLSX`); writes CSV tables to
`results_scripts/figures_kinopt/`.

```bash
python scripts/kinopt_network_readout.py
```

### `kinopt_network_viz.py`

**Purpose:** Figures (PDF and SVG) from the tables of `kinopt_network_readout.py`, in
`results_scripts/figures_kinopt/`. Uses Graphviz through pydot when available.

```bash
python scripts/kinopt_network_viz.py
```

### `make_kinopt_diagram.py`

**Purpose:** Schematic diagrams of the constraint structure (Graphviz via pygraphviz or pydot), written to PNG files
in the current folder.

```bash
pixi run -e viz python scripts/make_kinopt_diagram.py
```

### `build_brand.py`

**Purpose:** Regenerates the logo, wordmarks and favicons in `docs/assets/brand/` (development only; see the
README in that folder).
