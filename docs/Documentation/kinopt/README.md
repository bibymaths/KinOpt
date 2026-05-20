# KinOpt Optimization Package

The `kinopt` package contains the kinase-phosphorylation optimization workflow.

---

## Package Structure

```text
kinopt/
├── __init__.py
├── evol/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config/
│   ├── exporter/
│   ├── objfn/
│   ├── opt/
│   ├── optcon/
│   └── utils/
├── fitanalysis/
│   ├── __init__.py
│   ├── __main__.py
│   └── helpers/
├── local/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config/
│   ├── exporter/
│   ├── objfn/
│   ├── opt/
│   ├── optcon/
│   └── utils/
└── optimality/
    ├── __init__.py
    └── KKT.py
```

---

## `kinopt.local`

`kinopt.local` runs constrained local optimization for kinase-phosphorylation time-series data. It contains:

- Objective-function code in `objfn`.
- Constraint and input construction helpers in `optcon`.
- JAX/JAXopt-based local optimization routines in `opt`.
- Export helpers in `exporter`.
- Data and parameter utilities in `utils`.

Run it with:

```bash
pixi run kinopt-local
```

or:

```bash
PYTHONPATH=. python -m kinopt.local
```

---

## `kinopt.evol`

`kinopt.evol` runs evolutionary optimization for the same KinOpt problem surface. It contains:

- Evolutionary objective functions in `objfn`.
- Constraint and input construction helpers in `optcon`.
- QDax-based evolutionary optimization routines in `opt` (NSGA2/SPEA2).
- Export helpers in `exporter`.
- Data and parameter utilities in `utils`.

Run it with:

```bash
pixi run kinopt-evol
```

or:

```bash
PYTHONPATH=. python -m kinopt.evol
```

---

## `kinopt.fitanalysis`

`kinopt.fitanalysis` provides post-fit analysis helpers for reviewing optimization outputs.

Run it with:

```bash
pixi run kinopt-fitanalysis
```

or:

```bash
PYTHONPATH=. python -m kinopt.fitanalysis
```

---

## `kinopt.optimality`

`kinopt.optimality` contains KKT and feasibility diagnostics used to inspect optimization results after a run.
