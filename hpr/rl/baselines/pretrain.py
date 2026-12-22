"""Training the compared methods' motion predictors on recorded traffic (PyTorch).

Every training seed of a method gets its own networks: another start, another order, and another
split of the recorded episodes into 70 % for training, 10 % to choose the best epoch and 20 % to
calibrate the conformal radii of ``conformal_mpc`` on.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from ..methods import NETWORKS
from .networks import CORRECTION, SHAPES, TrajectoryNetwork, save_networks, straight_on
from .tracks import AHEAD, STEP, features, record, windows


def build(shape: str, inputs: int = 5):
    """The PyTorch network of ``SHAPES[shape]``."""
    import torch
    from torch import nn
    convs, lstms, denses = SHAPES[shape]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            sizes = [inputs, *(c for c, _ in convs)]
            self.conv = nn.ModuleList(nn.Conv1d(a, b, k) for a, (b, k) in zip(sizes, convs))
            sizes = [sizes[-1], *lstms]
            self.lstm = nn.ModuleList(nn.LSTM(a, b, batch_first=True) for a, b in zip(sizes, lstms))
            sizes = [lstms[-1], *denses, 2 * AHEAD]
            self.dense = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
            self.drop = nn.Dropout(0.1 if denses else 0.0)

        def forward(self, x):
            if len(self.conv):
                x = x.transpose(1, 2)
                for layer in self.conv:
                    x = torch.relu(layer(x))
                x = torch.max_pool1d(x, 2).transpose(1, 2)
            for layer in self.lstm:
                x, _ = layer(x)
            x = x[:, -1]
            for layer in self.dense[:-1]:
                x = torch.relu(layer(x))
            return self.dense[-1](self.drop(x)).view(-1, AHEAD, 2)

    return Net()


def split(episode: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which samples train, which choose the epoch and which calibrate: whole episodes each."""
    names = np.random.default_rng(seed).permutation(np.unique(episode))
    a, b = int(0.7 * len(names)), int(0.8 * len(names))
    return tuple(np.isin(episode, part) for part in (names[:a], names[a:b], names[b:]))


def fit(shape: str, samples: dict, seed: int, epochs: int = 20, batch: int = 256, learning_rate: float = 2e-3,
        verbose: bool = False) -> TrajectoryNetwork:
    """Train one network on ``tracks.windows`` samples; the best epoch on the held-out part is kept."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(features(samples["past"]))
    wanted = (samples["ahead"] - straight_on(samples["past"])) / CORRECTION[:, None]
    y = torch.as_tensor(np.clip(wanted, -8.0, 8.0).astype(np.float32))
    use, check, _ = (np.nonzero(q)[0] for q in split(samples["episode"], seed))
    net = build(shape)
    steps = epochs * math.ceil(len(use) / batch)
    optimiser = torch.optim.Adam(net.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, learning_rate, total_steps=steps)
    best, kept, t0 = math.inf, None, time.time()
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(use)
        for i in range(0, len(order), batch):
            pick = torch.as_tensor(order[i:i + batch])
            loss = torch.nn.functional.smooth_l1_loss(net(x[pick]), y[pick], beta=0.1)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            out = torch.cat([net(x[torch.as_tensor(check[i:i + 2048])]) for i in range(0, len(check), 2048)])
        off = (out - y[torch.as_tensor(check)]).numpy() * CORRECTION[:, None]
        error = float(np.hypot(off[..., 0], off[..., 1]).mean())
        if error < best:
            best, kept = error, {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
        if verbose:
            print(f"{shape} epoch {epoch + 1}: held-out mean error {error:.2f} m, {time.time() - t0:.0f} s", flush=True)
    return TrajectoryNetwork(kept)


def errors(net: TrajectoryNetwork | None, samples: dict, which: np.ndarray) -> np.ndarray:
    """(N, AHEAD) distance between predicted and real places; without a network, of going straight on."""
    past, ahead = samples["past"][which], samples["ahead"][which]
    out = []
    for i in range(0, len(past), 4096):
        local = straight_on(past[i:i + 4096])
        if net is not None:
            local = local + net.correction(features(past[i:i + 4096])) * CORRECTION[:, None]
        out.append(np.hypot(*np.moveaxis(local - ahead[i:i + 4096], -1, 0)))
    return np.vstack(out)


def error_table(samples: dict, networks: dict, which: np.ndarray, times=(1.0, 2.0, 3.0, 4.0)) -> dict:
    """Mean error (m) at each time, per network and for going straight on."""
    k = [int(round(t / STEP)) - 1 for t in times]
    table = {"straight_on": errors(None, samples, which), **{n: errors(net, samples, which) for n, net in networks.items()}}
    return {name: [round(float(q), 3) for q in e[:, k].mean(axis=0)] for name, e in table.items()}


def prepare(scenarios, out, shapes: tuple, seed: int, tracks, resume: bool = True, verbose: bool = True,
            episodes=range(2000, 2240), epochs: int = 20) -> Path:
    """Train the networks ``shapes`` of a run into ``out/networks.npz``, with the conformal errors per
    step of its calibration episodes, and note their accuracy in ``networks.json``. Does nothing
    when they are there already. The traffic is recorded into ``tracks`` first if need be."""
    import torch
    torch.set_num_threads(1)
    out, tracks = Path(out), Path(tracks)
    path = out / NETWORKS
    if resume and path.exists():
        return path
    if not tracks.exists():
        if verbose:
            print(f"recording {len(episodes)} episodes of traffic into {tracks}", flush=True)
        record(scenarios, tracks, episodes)
    with np.load(tracks) as f:
        samples = windows(f["rows"])
    networks = {shape: fit(shape, samples, seed, epochs, verbose=verbose) for shape in shapes}
    calibration = split(samples["episode"], seed)[2]
    out.mkdir(parents=True, exist_ok=True)
    save_networks(out / "networks.new.npz", networks,
                  **{f"errors_{n}": errors(net, samples, calibration).astype(np.float32) for n, net in networks.items()})
    report = {"seed": seed, "samples": len(calibration), "epochs": epochs,
              "mean_error_after_1_2_3_4_s": error_table(samples, networks, calibration)}
    (out / "networks.json").write_text(json.dumps(report, indent=2))
    os.replace(out / "networks.new.npz", path)
    return path


__all__ = ["build", "fit", "split", "errors", "error_table", "prepare"]
