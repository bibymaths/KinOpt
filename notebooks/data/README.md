# KinOpt toy local dataset

This directory contains a tiny synthetic phosphorylation dataset for the KinOpt tutorial notebooks.

## Files

- `toy_input1_hgnc.csv`: HGNC-style phosphorylation time series with columns `GeneID`, `Psite`, and `x1` through `x14`. It includes four substrate phosphosite rows and five kinase phosphosite rows.
- `toy_input2_interactions.csv`: kinase-substrate relationships with columns `GeneID`, `Psite`, and `Kinase`. The `Kinase` column uses the brace-delimited format expected by the local parser, for example `{MAPK1,MAPK3}`.

## Dimensions

- 3 substrate proteins: RAF1, ELK1, JUN
- 4 substrate phosphosite rows
- 3 kinases: MAPK1, MAPK3, RPS6KA1
- 5 kinase phosphosite rows
- 14 time columns matching `config.toml` (`x1` to `x14`)

The values are deterministic, smooth, positive fold-change-like signals created from simple kinase activity curves. They are intended for education and quick CPU execution, not biological inference.
