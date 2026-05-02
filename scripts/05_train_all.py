"""Step 5: train DQN, Independent-MARL, MAPPO, and QMIX end-to-end."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mrec.training.train_dqn import train as t_dqn
from mrec.training.train_independent import train as t_indep
from mrec.training.train_mappo import train as t_mappo
from mrec.training.train_qmix import train as t_qmix


def header(name: str):
    print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)


if __name__ == "__main__":
    overall = time.time()

    header("DQN (single-agent sequential, 800 episodes)")
    t_dqn(n_episodes=800, save_name="dqn", seed=42)

    header("Independent MARL DQN (5 agents x 400 episodes)")
    t_indep(n_episodes=400, save_name="indep_marl", seed=42)

    header("MAPPO (80 iters x 8 episodes/iter, sequential)")
    t_mappo(n_iters=80, episodes_per_iter=8, save_name="mappo", seed=42)

    header("QMIX (2000 episodes, sequential)")
    t_qmix(n_episodes=2000, save_name="qmix", seed=42)

    print(f"\nTOTAL training time: {(time.time()-overall)/60:.1f} min")
