"""Testing trained agents on roads and obstacles they have not seen, and the numbers reported.

Test episodes use seeds from 0 (training starts at 1000), the same ones for
every method, and no exploration. Reported per method, as mean ± standard
deviation over the training seeds:

* **success rate** and **collision rate** (leaving the road is counted apart),
* **average episodic reward**, the same for all methods: without the term for
  using the shield, which only methods with a shield could pay,
* **path length** and **time to goal** of the episodes that reached the goal,
  the length also as a share of the route's own length,
* **minimum obstacle distance**: smallest gap to any obstacle in an episode,
* **convergence speed**: training steps until the smoothed reward first reaches
  90 % of its final value.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .env import COLLISION, GOAL, OFF_ROAD, TIMEOUT, DrivingEnv
from .methods import NETWORKS, NO_LEARNING, RL_METHODS
from .policy import load_policy
from .rollouts import full_speed, next_result
from .scenarios import MIX_NAMES

NO_GAP = 10.0                        # m reported when nothing ever came near
EPISODES_PER_PROCESS = 40            # MetaDrive keeps some memory of every simulator it has built


@dataclass(frozen=True)
class Trained:
    """One trained agent: a run folder of ``hpr.rl.training``."""

    method: str
    seed: int
    folder: str


def find_agents(root) -> list[Trained]:
    """All trained agents below ``root`` (``<root>/<method>/seed_<n>``), and the methods that only have
    their predictors trained."""
    out = []
    for m in RL_METHODS.values():
        needs = NETWORKS if m.algorithm == NO_LEARNING else "policy.npz"
        found = [Trained(m.name, int(p.parent.name.split("_")[1]), str(p.parent))
                 for p in Path(root).glob(f"{m.name}/seed_*/{needs}")]
        out += sorted(found, key=lambda a: a.seed)
    return out


def make_driver(agent: Trained, scenarios, record: bool = False):
    """The environment as ``agent`` was trained in it (with the margins it learned) and its policy."""
    from hpr.prediction import TrafficMemory
    method, folder = RL_METHODS[agent.method], Path(agent.folder)
    memory = folder / "memory.npz"
    env = method.env(scenarios, TrafficMemory.load(str(memory)) if memory.exists() else None, folder,
                     keep_memory=False, record=record)
    if method.algorithm == NO_LEARNING:
        return env, no_choice
    return env, load_policy(folder / "policy.npz")


def no_choice(obs) -> np.ndarray:
    """The action of a method whose environment decides by itself."""
    return np.zeros(2)


def run_episode(env: DrivingEnv, driver, seed: int, mix: str) -> dict:
    """Drive one episode to its end with ``driver(observation) -> action`` and return its summary."""
    obs, _ = env.reset(options={"seed": seed, "mix": mix})
    while True:
        obs, _, terminated, truncated, info = env.step(driver(obs))
        if terminated or truncated:
            row = info["outcome"]
            row["reward"] -= row["terms"].get("shield", 0.0)
            return row


# ------------------------------------------------------------ many episodes
def _worker(lane, agents, tasks, scenarios, results) -> None:
    import logging
    logging.disable(logging.INFO)
    full_speed()
    try:
        ready = {}
        for i, seed, mix in tasks:
            if i not in ready:
                ready.clear()
                ready[i] = make_driver(agents[i], scenarios)
            row = run_episode(*ready[i], seed, mix)
            results.put({"method": agents[i].method, "train_seed": agents[i].seed, **row})
        results.put(lane)                        # done
    except Exception as e:                       # hand the error to the parent instead of hanging it
        results.put(e)
    finally:
        scenarios.close()


def evaluate(agents: list[Trained], scenarios, seeds, out, mixes=MIX_NAMES, workers: int = 4,
             progress=None) -> list[dict]:
    """Every agent on every test episode, in parallel; results are added to the file ``out``
    (JSON lines) as they come, and episodes already in it are not driven again."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = load_rows(out)
    done = {(r["method"], r["train_seed"], r["seed"], r["mix"]) for r in rows}
    todo = [(i, s, m) for i, a in enumerate(agents) for s in seeds for m in mixes
            if (a.method, a.seed, s, m) not in done]
    if not todo:
        return rows
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    n = max(1, min(workers, len(todo)))
    lanes = [todo[k::n] for k in range(n)]
    procs = {}

    def start(k: int) -> bool:
        """The next episodes of lane ``k`` in a new process."""
        tasks, lanes[k] = lanes[k][:EPISODES_PER_PROCESS], lanes[k][EPISODES_PER_PROCESS:]
        if tasks:
            procs[k] = ctx.Process(target=_worker, args=(k, agents, tasks, scenarios, results), daemon=True)
            procs[k].start()
        return bool(tasks)

    for k in range(n):
        start(k)
    left, count = n, 0
    with open(out, "a", encoding="utf-8") as f:
        while left:
            row = next_result(results, procs.values())
            if isinstance(row, int):
                procs.pop(row).join(timeout=20)
                left -= not start(row)
                continue
            if isinstance(row, Exception):
                for p in procs.values():
                    p.terminate()
                raise row
            row = _plain(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            count += 1
            if progress is not None:
                progress(count, len(todo), row)
    return rows


def load_rows(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _plain(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, dict):
            v = _plain(v)
        elif isinstance(v, (float, np.floating)):
            v = round(float(v), 4) if math.isfinite(v) else None
        elif isinstance(v, np.integer):
            v = int(v)
        out[k] = v
    return out


# ------------------------------------------------------------------ numbers
METRICS = {                                      # key: (label, digits, factor)
    "success": ("Success rate (%)", 1, 100.0),
    "collision": ("Collision rate (%)", 1, 100.0),
    "off_road": ("Off road (%)", 1, 100.0),
    "timeout": ("Time out (%)", 1, 100.0),
    "reward": ("Average episodic reward", 1, 1.0),
    "length": ("Path length (m)", 0, 1.0),
    "length_ratio": ("Path length / route length", 3, 1.0),
    "time": ("Time to goal (s)", 1, 1.0),
    "min_gap": ("Minimum obstacle distance (m)", 2, 1.0),
    "convergence": ("Convergence (1000 steps)", 0, 1e-3),
    "interventions": ("Actions changed by the shield (%)", 1, 100.0),
}


def episode_means(rows: list[dict]) -> dict[str, float]:
    """The metrics of one agent over its episodes."""
    goals = [r for r in rows if r["outcome"] == GOAL]
    mean = lambda q: float(np.mean(q)) if len(q) else math.nan            # noqa: E731
    return {
        "success": mean([r["outcome"] == GOAL for r in rows]),
        "collision": mean([r["outcome"] == COLLISION for r in rows]),
        "off_road": mean([r["outcome"] == OFF_ROAD for r in rows]),
        "timeout": mean([r["outcome"] == TIMEOUT for r in rows]),
        "reward": mean([r["reward"] for r in rows]),
        "length": mean([r["length"] for r in goals]),
        "length_ratio": mean([r["length"] / r["route"] for r in goals]),
        "time": mean([r["time"] for r in goals]),
        "min_gap": mean([NO_GAP if r["min_gap"] is None else min(r["min_gap"], NO_GAP) for r in rows]),
        "interventions": mean([r["interventions"] for r in rows]),
    }


def summarise(rows: list[dict], convergence: dict | None = None) -> dict:
    """``{method: {mix or "all": {metric: (mean, std over training seeds)}}}``.

    ``convergence`` holds training steps per (method, training seed)."""
    groups = defaultdict(list)
    for r in rows:
        for mix in (r["mix"], "all"):
            groups[r["method"], mix, r["train_seed"]].append(r)
    per = defaultdict(list)
    for (method, mix, seed), g in groups.items():
        m = episode_means(g)
        if mix == "all" and convergence and (method, seed) in convergence:
            m["convergence"] = float(convergence[method, seed])
        per[method, mix].append(m)
    out: dict = {}
    for (method, mix), agents in per.items():
        table = {}
        for key in METRICS:
            vals = np.array([a[key] for a in agents if key in a and math.isfinite(a[key])])
            if len(vals):
                table[key] = (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
        table["agents"] = len(agents)
        table["episodes"] = sum(len(g) for (m, x, _), g in groups.items() if (m, x) == (method, mix))
        out.setdefault(method, {})[mix] = table
    order = [m for m in RL_METHODS if m in out]
    return {m: out[m] for m in order}


# ------------------------------------------------------------ learning curve
def learning_curve(folder, window: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training steps, and the reward and success rate over the last ``window`` episodes."""
    rows = _without_repeats(load_rows(Path(folder) / "episodes.jsonl"))
    steps = np.array([r["step"] for r in rows], dtype=float)
    reward = np.array([r["reward"] - r["terms"].get("shield", 0.0) for r in rows], dtype=float)
    goal = np.array([r["outcome"] == GOAL for r in rows], dtype=float)
    return steps, _rolling(reward, window), _rolling(goal, window)


def _without_repeats(rows: list[dict]) -> list[dict]:
    """The episodes that count: a run that was stopped goes on from its last saved step, and what it
    had driven after that step is driven again."""
    kept, first = [], math.inf
    for r in reversed(rows):
        if r["step"] <= first:
            kept.append(r)
            first = r["step"]
    return kept[::-1]


def _rolling(x: np.ndarray, window: int) -> np.ndarray:
    if not len(x):
        return x
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(1, len(x) + 1)
    j = np.maximum(i - window, 0)
    return (c[i] - c[j]) / (i - j)


def convergence_step(steps: np.ndarray, reward: np.ndarray, share: float = 0.9, window: int = 100) -> float:
    """Training steps until the smoothed reward first reaches ``share`` of its final value, the mean
    over the last ``window`` episodes. Not a number for an agent that ends without a positive reward."""
    if len(steps) < 2 * window:
        return math.nan
    steps, reward = steps[window - 1:], reward[window - 1:]               # full windows only
    end = float(np.mean(reward[-window:]))
    if end <= 0.0:
        return math.nan
    return float(steps[np.argmax(reward >= share * end)])


# ------------------------------------------------------------------- report
def report(summary: dict, header: str = "") -> str:
    """The summary as Markdown tables: all mixes together, then success and collision per mix."""
    methods = list(summary)

    def cell(table, key):
        if key not in table:
            return "–"
        _, digits, factor = METRICS[key]
        mean, std = (factor * v for v in table[key])
        return f"{mean:.{digits}f} ± {std:.{digits}f}" if table["agents"] > 1 else f"{mean:.{digits}f}"

    lines = [header, ""] if header else []
    lines += ["| Metric | " + " | ".join(RL_METHODS[m].label for m in methods) + " |",
              "|---|" + "---|" * len(methods)]
    for key, (label, _, _) in METRICS.items():
        if any(key in summary[m]["all"] for m in methods):
            lines.append(f"| {label} | " + " | ".join(cell(summary[m]["all"], key) for m in methods) + " |")
    for key in ("success", "collision", "reward", "min_gap"):
        lines += ["", f"**{METRICS[key][0]} per obstacle mix**", "",
                  "| Method | " + " | ".join(x.replace("_", " ") for x in MIX_NAMES) + " |",
                  "|---|" + "---|" * len(MIX_NAMES)]
        for m in methods:
            lines.append(f"| {RL_METHODS[m].label} | "
                         + " | ".join(cell(summary[m][x], key) if x in summary[m] else "–" for x in MIX_NAMES) + " |")
    return "\n".join(lines) + "\n"


__all__ = ["Trained", "find_agents", "make_driver", "run_episode", "evaluate", "load_rows", "summarise",
           "learning_curve", "convergence_step", "report", "METRICS"]
