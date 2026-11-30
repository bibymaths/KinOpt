"""Post-fit analysis of a KinOpt optimization run.

Reads the results workbook written by `kinopt.local` and produces goodness-of-fit plots, parameter
distribution plots, PCA and t-SNE plots of the estimated α and β, a Sankey diagram of kinase-substrate
connections, and CSV tables. The entry point is `optimization_performance`.
"""
from kinopt.fitanalysis.performance import optimization_performance
