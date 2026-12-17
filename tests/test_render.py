import matplotlib

matplotlib.use("Agg")

from hpr.env import make_scenario  # noqa: E402
from hpr.env.render import animate, plot_snapshot  # noqa: E402


def test_snapshot_and_gif_are_written(tmp_path):
    sim = make_scenario("straight_cut_in")
    for _ in range(40):
        sim.step()
    png, gif = tmp_path / "snap.png", tmp_path / "anim.gif"
    plot_snapshot(sim, str(png))
    animate(sim, str(gif), every=4, fps=5)
    assert png.stat().st_size > 10_000
    assert gif.stat().st_size > 10_000
