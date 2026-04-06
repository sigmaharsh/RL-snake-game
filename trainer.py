"""
trainer.py — Training orchestrator. Manages episode loop and surfaces stats
for Streamlit to consume step-by-step.
"""

import os
from dataclasses import dataclass, field
from typing import Generator

from snake_env import SnakeEnv
from agent import DQNAgent


MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "snake_dqn.pth")


@dataclass
class EpisodeResult:
    episode: int
    score: int
    total_steps: int
    loss: float
    epsilon: float
    best_score: int
    mean_score: float
    grid: list          # 2D render grid (list[list[str]])


@dataclass
class TrainingState:
    episodes: list = field(default_factory=list)       # List[EpisodeResult]
    scores: list = field(default_factory=list)
    losses: list = field(default_factory=list)
    best_score: int = 0
    episode_count: int = 0
    running: bool = False
    paused: bool = False


def make_agent(lr: float, epsilon_decay: float) -> DQNAgent:
    return DQNAgent(
        lr=lr,
        epsilon_decay=epsilon_decay,
    )


def make_env(grid_size: int) -> SnakeEnv:
    return SnakeEnv(grid_size=grid_size)


def run_one_episode(
    env: SnakeEnv,
    agent: DQNAgent,
    episode_num: int,
    best_score: int,
    scores: list,
    losses: list,
    render_every: int = 1,
) -> Generator[dict, None, EpisodeResult]:
    """
    Generator that yields a dict snapshot every step.
    The caller (Streamlit) uses this to update the display.
    Finally returns an EpisodeResult via StopIteration.
    """
    state = env.reset()
    done = False
    ep_loss = []
    step = 0

    while not done:
        action = agent.select_action(state, training=True)
        next_state, reward, done = env.step(action)
        agent.remember(state, action, reward, next_state, done)
        loss = agent.train_step()
        if loss > 0:
            ep_loss.append(loss)
        state = next_state
        step += 1

        # Yield a lightweight snapshot for rendering
        yield {
            "grid": env.render_grid(),
            "score": env.score,
            "step": step,
            "epsilon": agent.get_epsilon(),
        }

    score = env.score
    best_score = max(best_score, score)
    scores.append(score)
    losses.append(float(sum(ep_loss) / len(ep_loss)) if ep_loss else 0.0)
    mean_score = sum(scores[-100:]) / min(len(scores), 100)

    return EpisodeResult(
        episode=episode_num,
        score=score,
        total_steps=step,
        loss=losses[-1],
        epsilon=agent.get_epsilon(),
        best_score=best_score,
        mean_score=mean_score,
        grid=env.render_grid(),
    )


def save_model(agent: DQNAgent, path: str = MODEL_PATH):
    agent.save(path)


def load_model(agent: DQNAgent, path: str = MODEL_PATH) -> bool:
    if os.path.exists(path):
        agent.load(path)
        return True
    return False
