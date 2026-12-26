"""Racing car MDP from the Berkeley CS188 lectures (Klein and Abbeel).

A car wants to travel far. Going fast doubles the reward but heats the engine.
States: Cool, Warm, Overheated (terminal). Actions: slow, fast.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

STATES = ("Cool", "Warm", "Overheated")
ACTIONS = ("slow", "fast")
COOL, WARM, OVERHEATED = range(3)
SLOW, FAST = range(2)
GAMMA = 2 / 3

# [s][a][s'] -> K(s'|s,a)
K: FloatArray = np.zeros((3, 2, 3))
K[COOL, SLOW, COOL] = 1
K[COOL, FAST, [COOL, WARM]] = 1 / 2
K[WARM, SLOW, [COOL, WARM]] = 1 / 2
K[WARM, FAST, OVERHEATED] = 1
K[OVERHEATED, :, OVERHEATED] = 1

# [s][a] -> r(s,a); every transition from (s, a) gives this same reward
R: FloatArray = np.array([[1.0, 2.0], [1.0, -10.0], [0.0, 0.0]])

# [s][a] -> pi(a|s)
UNIFORM: FloatArray = np.full((3, 2), 1 / 2)

STATE_COLORS = ("#4C9BE8", "#F28E2B", "#4D4D4D")


def deterministic_policy(cool: int, warm: int) -> FloatArray:
    """[s][a] -> pi(a|s) of the policy that takes `cool` at Cool and `warm` at Warm."""
    pi = np.zeros((3, 2))
    pi[[COOL, WARM, OVERHEATED], [cool, warm, SLOW]] = 1
    return pi


@dataclass(frozen=True)
class Episode:
    states: IntArray  # S_0, ..., S_n
    actions: IntArray  # A_0, ..., A_{n-1}
    rewards: FloatArray  # R_1, ..., R_n

    def discounted_return(self, gamma: float = GAMMA, n_steps: int | None = None) -> float:
        """Sum of gamma^i R_{i+1} over the first `n_steps` steps (all of them by default)."""
        rewards = self.rewards[:n_steps]
        return float(gamma ** np.arange(len(rewards)) @ rewards)


def _sample(p: FloatArray, u: float) -> int:
    return min(int(np.searchsorted(np.cumsum(p), u, side="right")), len(p) - 1)


def sample_episode(pi: FloatArray, n_steps: int, rng: np.random.Generator, s0: int = COOL) -> Episode:
    """Follow `pi` from `s0` for `n_steps` steps, or until the terminal state is reached."""
    states, actions, rewards = [s0], [], []
    for u_action, u_state in rng.random((n_steps, 2)):
        s = states[-1]
        if s == OVERHEATED:
            break
        a = _sample(pi[s], u_action)
        actions.append(a)
        rewards.append(R[s, a])
        states.append(_sample(K[s, a], u_state))
    return Episode(np.array(states, dtype=np.int64), np.array(actions, dtype=np.int64), np.array(rewards))


def _distance(episode: Episode) -> FloatArray:
    """Position of the car after each step: the sum of the positive rewards."""
    return np.concatenate([[0.0], np.cumsum(np.maximum(episode.rewards, 0))])


def draw_race(ax: Axes, episodes: dict[str, Episode], t: int, gamma: float = GAMMA) -> None:
    """One lane per episode after `t` steps: position = distance, colour = engine state, X = overheated."""
    ax.clear()
    for lane, (name, episode) in enumerate(episodes.items()):
        n = min(t, len(episode.rewards))
        x = _distance(episode)
        for i in range(n):
            ax.plot([x[i] + 0.05, x[i + 1] - 0.05], [lane, lane], color=STATE_COLORS[episode.states[i]],
                    lw=9, solid_capstyle="butt")
        s = episode.states[n]
        ax.scatter(x[n], lane, s=260, marker="X" if s == OVERHEATED else ">", color=STATE_COLORS[s],
                   edgecolor="black", zorder=3)
        ax.text(1.02, lane, f"$G_0\\approx{episode.discounted_return(gamma, n):.2f}$", va="center",
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(episodes)), list(episodes))
    ax.set_ylim(len(episodes) - 0.5, -0.5)
    ax.set_xlim(-0.7, max(_distance(episode)[-1] for episode in episodes.values()) + 0.7)
    ax.set_xlabel("distance (sum of the positive rewards)")
    ax.set_title(f"t = {t}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=color, lw=6) for color in STATE_COLORS]
    ax.legend(handles, STATES, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False)


def animate_race(episodes: dict[str, Episode], gamma: float = GAMMA, interval: int = 500) -> FuncAnimation:
    """Animation of `draw_race` with one frame per step."""
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(episodes) + 1.5), dpi=72, layout="constrained")
    n_steps = max(len(episode.rewards) for episode in episodes.values())
    animation = FuncAnimation(fig, lambda t: draw_race(ax, episodes, t, gamma), frames=n_steps + 1, interval=interval)
    plt.close(fig)
    return animation
