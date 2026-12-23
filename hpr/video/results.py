"""Pages with the test results for the end of a film, read from the tables in ``docs/results``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .film import SIZE, title_card

OURS = "Hybrid RL (proposed)"
PUBLISHED = ("PPO", "CLS-TD3", "MPC + PPO", "TD3 + zonotope shield", "Conformal MPC")
COLUMNS = {                                      # row of the tables: head of the column
    "Success rate (%)": "Success\n(%)",
    "Collision rate (%)": "Collision\n(%)",
    "Average episodic reward": "Average\nreward",
    "Path length (m)": "Path\nlength (m)",
    "Time to goal (s)": "Time to\ngoal (s)",
    "Minimum obstacle distance (m)": "Minimum\ndistance (m)",
    "Convergence (1000 steps)": "Convergence\n(1000 steps)",
}
REWARD = "The reward includes a term for the safety margins of the proposed method, which the others cannot see."


def read_table(file) -> dict[str, dict[str, str]]:
    """The first table of a report of ``hpr.rl.evaluation.report``: {method: {metric: "mean ± deviation"}}."""
    lines = Path(file).read_text(encoding="utf-8").splitlines()
    start = next(k for k, line in enumerate(lines) if line.startswith("|"))
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    head, _, *body = rows
    return {method: {row[0]: row[k] for row in body} for k, method in enumerate(head[1:], 1)}


def agent_page(folder, size=SIZE, mark: str = "") -> np.ndarray:
    """Every metric of the proposed agent, in normal and in denser traffic."""
    normal, dense = (read_table(Path(folder) / f"{name}.md")[OURS] for name in ("normal", "dense"))
    table = [("", "Normal traffic", "Denser traffic")]
    table += [(metric.replace("(1000 steps)", "(1000 training steps)"), value, dense.get(metric, "–"))
              for metric, value in normal.items() if metric != "Path length / route length"]
    return title_card("Metrics of the agent", [
        "Tests in MetaDrive: 5 agents, 200 drives each, on roads not used in training"],
        "Mean ± standard deviation over the 5 agents. The reward includes a term for the agent's own safety margins.",
        size=size, table=table, mark=mark)


def comparison_page(file, title: str, notes=(), size=SIZE, mark: str = "") -> np.ndarray:
    """The proposed agent beside the published methods."""
    results = read_table(file)
    metrics = [m for m in COLUMNS if m in results[OURS]]
    table = [("Method", *(COLUMNS[m] for m in metrics))]
    table += [(method, *(results[method][m] for m in metrics)) for method in (OURS, *PUBLISHED)]
    return title_card(title, ["The same 200 test drives in MetaDrive for every method, 5 training runs each"],
                      "Mean ± standard deviation over the 5 training runs.", size=size, table=table, mark=mark,
                      notes=[*notes, REWARD])


__all__ = ["read_table", "agent_page", "comparison_page"]
