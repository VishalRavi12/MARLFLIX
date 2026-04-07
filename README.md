# MultiAgent Movie Recommendation System

A movie recommendation system using **Reinforcement Learning** (and later multi-agent RL), where simulated user agents browse movies, develop preferences, and generate personalized recommendations.

## Project Structure

| Folder | Purpose |
|---|---|
| `data/` | Dataset loading utilities (MovieLens 100K) |
| `preprocessing/` | Genre encoding, ID mapping, feature engineering |
| `environment/` | Custom Gymnasium environment for movie browsing sessions |
| `agents/` | RL agents (Q-Learning, SARSA) and simulated user personalities |
| `training/` | Training loops, reward logging, learning curve plots |
| `evaluation/` | Convert learned policies into top-N recommendations |
| `dashboard/` | (Future) Interactive dashboard with Streamlit/Dash |
| `notebooks/` | Jupyter notebooks for exploration and analysis |
| `utils/` | Helpers — TMDb enrichment, general utilities |

## Quick Start

```bash
pip install -r requirements.txt
python -c "from data import load_movielens; print(load_movielens().shape)"
python training/train.py
```

## Dataset

Uses [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) (~100K ratings, 9,742 movies, 610 users).

## Tech Stack

- Python 3.10+
- Gymnasium, NumPy, Pandas, Matplotlib, Seaborn
