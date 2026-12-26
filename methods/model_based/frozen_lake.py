"""Plots for the FrozenLake environment of Gymnasium on its grid.

Tiles: S start, F frozen, H hole (terminal), G goal (terminal).
The state of a tile is row * n_cols + col. Actions: 0 left, 1 down, 2 right, 3 up.
"""

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
StrArray = npt.NDArray[np.str_]

ACTIONS = ("left", "down", "right", "up")

# a -> (dx, dy) of the move in the plot, where y grows downwards
_MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
_ICE_COLOR = "#EAF3FB"
_TERMINAL = {"H": ("hole", "#3B4252", "white"), "G": ("goal", "#F2C14E", "black")}


def is_terminal(tiles: StrArray) -> BoolArray:
    """[s] -> True if the tile of s is a hole or the goal."""
    return np.isin(tiles.ravel(), tuple(_TERMINAL))


def _draw_tiles(tiles: StrArray, ax: Axes) -> None:
    """Holes, goal and start on top of what is already drawn, and the grid lines."""
    n_rows, n_cols = tiles.shape
    for (row, col), tile in np.ndenumerate(tiles):
        if tile in _TERMINAL:
            name, color, text_color = _TERMINAL[tile]
            ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, color=color))
            ax.text(col, row - 0.25, name, ha="center", va="center", color=text_color)
        elif tile == "S":
            ax.text(col - 0.44, row + 0.42, "start", fontsize=8, color="dimgray")
    ax.set_xticks(np.arange(n_cols + 1) - 0.5)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5)
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.grid(color="white", lw=2)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_aspect("equal")


def draw_policy(
    tiles: StrArray,
    v: FloatArray,
    pi: IntArray,
    ax: Axes | None = None,
    label: str = r"$V^{*}(s)$",
) -> Axes:
    """Grid with v(s) as colour and number, and an arrow for the action pi(s)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 4.6))
    n_cols = tiles.shape[1]
    image = ax.imshow(v.reshape(tiles.shape), cmap="YlGn", vmin=0, vmax=1.2 * v.max())
    ax.figure.colorbar(image, ax=ax, label=label, fraction=0.046, pad=0.04)
    _draw_tiles(tiles, ax)
    for s in np.flatnonzero(~is_terminal(tiles)):
        row, col = divmod(int(s), n_cols)
        dx, dy = _MOVES[pi[s]]
        ax.arrow(
            col - 0.2 * dx,
            row + 0.1 - 0.2 * dy,
            0.4 * dx,
            0.4 * dy,
            width=0.03,
            head_width=0.14,
            length_includes_head=True,
            color="black",
        )
        ax.text(col, row - 0.33, f"{v[s]:.3f}", ha="center", va="center", fontsize=9)
    return ax


def draw_episode(tiles: StrArray, states: list[int], ax: Axes | None = None) -> Axes:
    """Path S_0, ..., S_n of an episode on the grid, coloured by the time step.

    The points are moved a bit inside their tile so that repeated visits can be seen.
    The circle is S_0 and the red marker is S_n (a star if it is the goal).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 4.6))
    n_cols = tiles.shape[1]
    ax.set_facecolor(_ICE_COLOR)
    _draw_tiles(tiles, ax)
    rows, cols = np.divmod(np.array(states), n_cols)
    points = np.column_stack([cols, rows]).astype(np.float64)
    points += np.random.default_rng(0).uniform(-0.28, 0.28, points.shape)
    points[-1] = cols[-1], rows[-1] + 0.2
    steps = np.arange(len(states))
    segments = list(np.stack([points[:-1], points[1:]], axis=1))
    path = LineCollection(segments, cmap="viridis", lw=1.4, zorder=2)
    path.set_array(steps[:-1])
    ax.add_collection(path)
    ax.scatter(*points.T, c=steps, cmap="viridis", s=16, zorder=3)
    ax.scatter(*points[0], s=150, facecolor="none", edgecolor="black", zorder=4)
    marker = "*" if tiles.ravel()[states[-1]] == "G" else "X"
    ax.scatter(
        *points[-1], s=220, marker=marker, color="crimson", edgecolor="white", zorder=4
    )
    ax.figure.colorbar(path, ax=ax, label="step $t$", fraction=0.046, pad=0.04)
    return ax
