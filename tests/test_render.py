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


def test_draw_map_region_draws_only_nearby_lanes():
    from matplotlib import pyplot as plt
    from hpr.env import load_map
    from hpr.env.generator import sample_map
    from hpr.env.render import draw_map
    m = load_map(sample_map("sample_area"))
    fig, (a, b) = plt.subplots(1, 2)
    draw_map(a, m)
    draw_map(b, m, region=(80.0, 200.0, 120.0, 230.0))
    full, part = len(a.collections[0].get_paths()), len(b.collections[0].get_paths())
    assert 0 < part < full == len(m.lanes)
    assert b.get_xlim() == (80.0, 200.0)
    plt.close(fig)
