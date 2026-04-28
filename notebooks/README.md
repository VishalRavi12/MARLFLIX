# Final Notebook Set

This folder contains the consolidated five-notebook version of the project.

1. `01_data_environment.ipynb`
   Loads MovieLens and TMDb-linked metadata, engineers features, and defines the reusable recommendation environment.
2. `02_baselines_cf_tabular_rl.ipynb`
   Contains the baseline models: collaborative filtering (SVD), Q-Learning, and SARSA.
3. `02_dqn_and_independent_marl.ipynb`
   Covers the single-agent DQN and the independent multi-agent DQN movie recommender.
4. `03_advanced_marl_methods.ipynb`
   Focuses on the advanced MARL methods, centered on MAPPO and QMIX.
5. `04_evaluation_and_final_results.ipynb`
   Centralizes the final comparison tables, significance tests, qualitative analysis, aggregation, and ablation results.

The original notebooks are still available in the parent `notebooks/` directory.

Additional merged notebook:

- `01_data_environment_and_baselines.ipynb`
  Combines notebook 1 and notebook 2 into a single linear workflow covering data setup, environment construction, collaborative filtering, Q-Learning, and SARSA.
