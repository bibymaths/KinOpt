# KinOpt: Optimization-based estimation of cumulative kinase effects on substrate phosphorylation, including the effects of kinase autophosphorylation on its own activity.

**kinopt** is a modular framework designed for the analysis and optimization of gene–phosphorylation time-series data.
It integrates several specialized submodules that cater to different optimization strategies and post-processing
analyses. Whether you need a global evolutionary approach, a local constrained optimization, or a Julia-based Powell
optimization routine, **kinopt** offers the tools to process your experimental data and generate in-depth reports on
model performance.

---

## [Documentation](https://bibymaths.github.io/KinOpt/)

---
## Usage

Go to the one top level up in the terminal from root and run:

### Running Optimization 

```bash
python -m phoskintime kinopt --mode local
```

---