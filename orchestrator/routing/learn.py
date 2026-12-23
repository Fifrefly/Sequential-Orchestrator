"""Model-free tabular Q-learning over public history IDs."""

import numpy as np

from .model import Episode, NAMES, STOP0, TaskBank, draw_tasks, random_stream
from .replay import replay, sample_means


CHECKPOINTS = tuple(range(10_000, 100_001, 10_000))
TRAIN_SEEDS = tuple(range(5))


def seeds_for(job):
    return range(10) if job.experiment == "E7" else TRAIN_SEEDS


def efficient_checkpoint(log):
    """Validation accuracy first, then cost at the common prices, then time."""
    return min(range(len(log)), key=lambda i: (
        -log[i]["accuracy"], round(log[i]["compute"] + 2*log[i]["communication"], 12),
        log[i]["episodes"]))


def train(protocol, seed, validation, checkpoints=CHECKPOINTS):
    config = protocol.config
    total = checkpoints[-1]
    rng = random_stream(config.seed, "Q-learning", config.physical_key(), seed)
    tasks = draw_tasks(config, total, "train", seed)
    episode = Episode(protocol, TaskBank(config, tasks))
    eval_order = rng.permutation(len(NAMES)).tolist()
    legal = [state.legal for state in protocol.states]
    ordered = [[a for a in eval_order if a in actions] for actions in legal]
    q = [[0.]*len(NAMES) for _ in legal]
    visits = [[0]*len(NAMES) for _ in legal]
    rates = [0.] + [visit**-.6 for visit in range(1, total+1)]
    log, snapshots = [], []
    best, best_score, best_episode = None, -float("inf"), None
    eps_span = max(1, int(total*.8)-1)
    checkpoint_set = frozenset(checkpoints)

    for t in range(1, total+1):
        epsilon = max(.05, 1-.95*(t-1)/eps_span)
        state = episode.reset(t-1)
        while True:
            row = q[state]
            actions = legal[state]
            if rng.random() < epsilon:
                action = actions[int(rng.integers(len(actions)))]
            else:
                value = max(row[a] for a in actions)
                ties = [a for a in actions if row[a] == value]
                action = ties[int(rng.integers(len(ties)))] if len(ties) > 1 else ties[0]
            next_state, _, reward, done = episode.step(action)
            visits[state][action] += 1
            if not done:
                reward += max(q[next_state][a] for a in legal[next_state])
            row[action] += rates[visits[state][action]]*(reward-row[action])
            if done:
                break
            state = next_state
        if t in checkpoint_set:
            policy = np.array([
                max(actions, key=q[i].__getitem__) for i, actions in enumerate(ordered)
            ], dtype=np.uint8)
            codes, correct = replay(protocol, validation, policy)
            metrics = sample_means(protocol, codes, correct)
            log.append(dict(episodes=t, epsilon=epsilon, first_action=NAMES[policy[0]],
                            root_visits=visits[0].copy(), **metrics))
            snapshots.append(policy)
            if metrics["utility"] > best_score + 1e-12:
                best, best_score, best_episode = policy, metrics["utility"], t

    return best, best_episode, log, np.array(q), np.array(visits), np.array(snapshots)
