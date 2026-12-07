FINAL RESEARCH ANALYSIS

1. Back up the old Python files. Copy these files into the existing project root.
   Keep data/, consensus_data/, energy_data/ unchanged.
2. Run analysis.py directly to reproduce the final five-feature analysis.
   USE_SAVED_DIAGNOSTICS=True (default) reads the existing joint_null CSV files.
   It does not rerun network simulations or load SentenceTransformer.
   Outputs: energy_data/final_analysis/ (PCA, convergence, event null, PC rates).
3. To compute new network-null simulations, set USE_SAVED_DIAGNOSTICS=False.
   N_NULL=50; RECALCULATE_NULL=False reuses compatible NEW checkpoints.
   RECALCULATE_NULL=True forces new simulations and overrides saved diagnostics.
   Old six-feature NPZ checkpoints are not automatically migrated. The saved
   diagnostics reuse assumes the original data/settings are unchanged.
4. main.py is for individual subjects, and retains existing Hamiltonian cache
   compatibility. Default RECALCULATE=False, RECALCULATE_CONSENSUS=False,
   SHOW_PLOTS=True, SHOW_CONSENSUS=False. Select SUBJECT at top of main.py.
   RUN_NULL in main.py is only the older marginal border/novelty check;
   analysis.py provides the joint null model used for the final PCA.
5. The old pca_analysis.py, pca_evolution.py, pca_null.py,
   pca_without_insertion.py, pca_rate.py, convergence.py, event_null.py
   are superseded for the final analysis. Keep archived originals if needed.
   community_tracking.py is retained as an optional earlier investigation.

The five-feature selection was made after exploratory analysis. Report the
result as exploratory; do not imply the selection was prespecified.
