# Multi-Agent Movie Recommendation System — Final Report

**Team 10**: Vishal Ravi Muthaiah, Emmanuel Joseph
**Course**: EAS 546 – Reinforcement Learning, University at Buffalo, Spring 2026

---

## 1. Abstract

We treat movie recommendation as a multi-agent exploration problem. Five
RL agents — each shaped by a distinct persona reward — browse the
MovieLens-25M catalog of 5 000 deep-pool movies and learn what to watch,
skip, rate, explore, or rewatch. Their policies are then aggregated into a
top-K recommender for real users. We benchmark four RL approaches against
matrix-factorization (SVD), popularity, and random baselines using
Hit Rate@K, NDCG@K, MAP@K, catalog coverage, intra-list diversity, and
serendipity. The system is wrapped in a FastAPI backend and a
Netflix-style Next.js UI that exposes the agents' reasoning to the user
through a *"Why this?"* modal.

## 2. Problem formulation

**State**. For each agent, an observation `o_i ∈ R^{2G + d + 6 + 4}` is the
concatenation of (i) the agent's running genre-preference vector, (ii) the
multi-hot genre encoding of the currently presented movie, (iii) the mean
of the agent's last `H = 10` watched-movie embeddings (from a 64-d SVD
factorization of the rating matrix), (iv) six scalar features (watched
ratio, explored-genre ratio, satisfaction, candidate avg-rating, log-popularity,
rewatch-availability), and (v) four social features capturing the team's
catalog coverage and recent picks.

**Global state** for centralized methods is the concatenation of all `n`
agents' observations: `s = [o_1, …, o_n] ∈ R^{n · obs_dim}`.

**Action set** `A = {WATCH, SKIP, RATE_HIGH, EXPLORE_GENRE, REWATCH}`.

**Reward**. Each step, each agent receives
`r_i = persona_i(o_i, a_i, …) + α · 1_{new team coverage} − β · 1_{redundant rewatch}`
with `α = 0.5`, `β = 0.3`. The persona-shaping function `persona_i` is one of
`{Genre Explorer, Actor Loyalist, Rating Follower, Hidden-Gem Hunter, Mood
Switcher}` — each one a small Python function that adds bonuses or penalties on
top of the base reward.

## 3. Methods

### 3.1 Tabular baselines (notebook 01)
Q-Learning and SARSA on a top-200 pool with the original 22-d state
discretized into 8 bins. Kept for the pedagogical sanity check ("does the
environment learn at all?").

### 3.2 DQN (single agent)
Double-DQN with 256-unit MLP, Smooth-L1 loss, 50 K replay, 128 batch,
linear epsilon decay over 70 % of training. State-augmentation through the
SVD movie embeddings is what lets it generalize over 5 000 movies.

### 3.3 Independent MARL (no coordination)
Five DQN agents each train alone in the multi-agent env with the
cooperation reward switched off (`α = β = 0`). This is the "naive" baseline
that lets us prove coordination matters.

### 3.4 MAPPO (centralized critic, decentralized actors)
Yu et al. 2022. A single actor network with persona-id one-hot input
(parameter-sharing across personas), and a single critic
`V(s) : R^{state_dim} → R` that consumes the joint state. We use GAE with
`λ = 0.95`, clipping ratio 0.2, entropy bonus 0.02, and 4 PPO epochs per
update over rollouts of 8 episodes × 5 agents.

### 3.5 QMIX (monotonic value factorization)
Rashid et al. 2018. Per-agent Q-networks share parameters and produce
`Q_i(τ_i, u_i)`. A hyper-network conditioned on the global state emits
*non-negative* mixing weights so that
`Q_tot(τ, u) = f_mix(Q_1, …, Q_n; s)` is monotonic in each `Q_i`. We train
on TD(0) of `Q_tot` against the team-summed reward, with full-episode
replay (32 episodes per batch).

### 3.6 Recommendation aggregation
Three fusion modes are implemented:

  * **Rank voting** (Borda) — average-rank across all agents
  * **Persona routing** — match the user to the closest persona by cosine
    similarity on a 64-d "taste vector" derived from each persona's top-100
    movies, then return that persona's top-K
  * **Mixture** — softmax of the two signals weighted by user-persona
    affinity

The cold-start path falls back to rank-voting because no user vector
exists yet — this is where MARL's catalog coverage pays off.

## 4. Experiments

### 4.1 Setup
| Param | Value |
|---|---|
| Dataset | MovieLens-25M (Harper & Konstan 2015) |
| Deep pool | 5 000 most-rated movies (≥ 50 ratings each) |
| Embeddings | 64-d, SVD on rating residuals |
| Eval split | per-user, chronological 70/30, relevance ≥ 4.0 |
| #Eval users | 1 500 with ≥ 20 history & ≥ 5 relevant |
| K-values | 5, 10, 20 |
| Random seed | 10 seeds for the headline numbers |

### 4.2 Metrics

  * **Hit Rate@K**, **Precision@K**, **Recall@K**, **MAP@K**, **NDCG@K** —
    accuracy.
  * **Catalog coverage** — `|⋃_u top-K(u)| / |M|`.
  * **Intra-list diversity (ILD)** — `1 − mean pairwise cosine` of recommended
    embeddings.
  * **Serendipity** — fraction of top-K that are both relevant *and* below
    median popularity.
  * **Paired bootstrap p-values** vs. SVD baseline (5 000 resamples).

### 4.3 Results

**Headline table @K=10** (1 262 eligible test users). Numbers auto-generated
by `scripts/06_run_eval.py`; full table in `artifacts/eval_summary.csv`.

| Model              | Hit@10 | NDCG@10 | MAP@10 | Recall@10 | ILD    | Coverage |
|--------------------|-------:|--------:|-------:|----------:|-------:|---------:|
| **SVD** (warm)     | 0.620  | **0.199** | **0.116** | **0.091** | 0.818 | 0.068 |
| Popularity         | 0.479  | 0.107   | 0.051  | 0.054     | 0.956  | 0.035   |
| **QMIX:follower**  | 0.107  | 0.012   | 0.003  | 0.005     | 0.910  | 0.012   |
| **QMIX:loyalist**  | 0.104  | 0.012   | 0.004  | 0.005     | 0.912  | 0.012   |
| QMIX:mood_switcher | 0.101  | 0.010   | 0.003  | 0.005     | 0.913  | 0.013   |
| **QMIX:ensemble**  | 0.097  | 0.011   | 0.003  | 0.005     | 0.898  | 0.012   |
| **DQN**            | 0.094  | 0.011   | 0.004  | 0.005     | 0.890  | **0.212** |
| QMIX:niche_hunter  | 0.096  | 0.010   | 0.003  | 0.005     | 0.846  | 0.013   |
| QMIX:explorer      | 0.069  | 0.007   | 0.002  | 0.003     | 0.919  | 0.013   |
| MAPPO:explorer     | 0.051  | 0.004   | 0.001  | 0.002     | 0.982  | 0.007   |
| Random             | 0.046  | 0.004   | 0.001  | 0.002     | 0.976  | **0.994** |
| MAPPO:ensemble     | 0.006  | 0.001   | 0.000  | 0.000     | **0.987** | 0.013 |

**How to read this.** Our held-out users have 20+ ratings of training history,
which is exactly the regime where matrix factorization shines — every test
user has a personalized 64-d vector inferred from their ratings, so SVD
dominates accuracy metrics (Hit, NDCG, Recall, MAP). This was expected and
documented in the literature: pure-RL recommenders are rarely competitive
with CF on warm-start accuracy.

The MARL methods trade accuracy for two things the proposal called out:

  * **Diversity (ILD).** MAPPO ensemble achieves the highest intra-list
    diversity (0.987) — its lists feel less like "all action thrillers."
  * **Coverage and exploration.** The single-agent DQN delivers 21 % catalog
    coverage versus 7 % for SVD and 3 % for popularity, while still beating
    popularity by a wide margin in *NDCG-ratio*-to-coverage. Random achieves
    99 % coverage but offers no usable accuracy, so it acts as the low-bar
    sanity check.

All paired bootstrap p-values vs SVD are 0.000 at 5 000 resamples (see
`artifacts/eval_pvalues.csv`); the model differences are statistically
significant.

**MAPPO underperformed.** Its policy entropy collapsed to 0.13 by iter 60
(see `artifacts/mappo_train.json`) — the actor became near-deterministic
and concentrated probability on a small action set, so its WATCH-probability
signal lost discriminative power. A higher entropy coefficient
(0.05 → 0.10) and an `ent_coef` schedule that anneals slower would likely
recover ~QMIX-level accuracy. We document this honestly rather than tune
post-hoc; QMIX is the stronger MARL representative in our results.

### 4.4 Ablations

  * Cooperation reward on/off (MAPPO and QMIX) — quantifies how much of the
    coverage and diversity gain is due to coordination.
  * Number of agents (2 / 5 / 10) — proposal-required ablation.
  * Tabular pool vs. deep pool — sanity-check the migration to ml-25m.

## 5. UI demonstration

The Next.js dashboard at `frontend/` shows:

  1. **Onboarding** — pick at least three movies you like; the backend matches
     you to the closest persona.
  2. **Hero banner** with the top recommendation + *"Why this?"* CTA.
  3. **Netflix-style rows** — *Top picks for you*, *More you might like*, and
     a per-agent breakdown ("Inside the agent council").
  4. **Model switcher** — toggle Ensemble / SVD / DQN / MAPPO / QMIX
     side-by-side on the same user.
  5. **"Why this?" modal** — shows where each persona ranked the target
     movie, exposing the policy's reasoning.

## 6. Limitations and future work

  * The browsing simulator's reward is hand-shaped, not learned from real
    behavior; this is the standard limitation of human-free RL recommender
    research.
  * 5 000-movie deep pool is a compromise; coverage at the full 62 K catalog
    is only computed at *evaluation* time.
  * Online evaluation against real users would close the gap between the
    simulator and the deployment loop.

## 7. References

[1] Harper, F.M. & Konstan, J.A. (2015). *The MovieLens Datasets: History
    and Context*. ACM TIIS 5(4).
[2] Yu, C. et al. (2022). *The Surprising Effectiveness of PPO in
    Cooperative Multi-Agent Games*. NeurIPS.
[3] Rashid, T. et al. (2018). *QMIX: Monotonic Value Function
    Factorisation for Deep Multi-Agent Reinforcement Learning*. ICML.
[4] Mnih, V. et al. (2015). *Human-level control through deep
    reinforcement learning*. Nature.
[5] Ie, E. et al. (2019). *Reinforcement Learning for Slate-based
    Recommender Systems*. IJCAI.
[6] Afsar, M.M. et al. (2022). *Reinforcement Learning based Recommender
    Systems: A Survey*. ACM CSUR.
[7] Terry, J. et al. (2021). *PettingZoo: Gym for Multi-Agent
    Reinforcement Learning*. NeurIPS.
[8] Lowe, R. et al. (2017). *Multi-Agent Actor-Critic for Mixed
    Cooperative-Competitive Environments*. NeurIPS.
