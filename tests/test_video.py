"""Recorded drives and the writing over the pictures. The 3D pictures themselves need MetaDrive."""

import shutil

import numpy as np
import pytest

pytest.importorskip("cv2", reason="OpenCV is not installed")

from hpr.env.map_loader import load_map  # noqa: E402
from hpr.rl.env import COLLISION, GOAL, DrivingEnv  # noqa: E402
from hpr.rl.evaluation import run_episode  # noqa: E402
from hpr.rl.scenarios import BuiltInScenarios  # noqa: E402
from hpr.rl.shield import FAILSAFE, PROPOSED, REPLACED  # noqa: E402
from hpr.video.film import HOLD, Writer, frame_times, join, still, title_card  # noqa: E402
from hpr.video.hud import AMBER, GREEN, RED, SHIELD, Hud, describe  # noqa: E402
from hpr.video.recording import Drive, Moment, record_drive  # noqa: E402

SIZE = (960, 540)


def full_speed(obs):
    return np.array([1.0, 0.0])


def made_up(outcome=GOAL):
    """Two seconds along a straight road, past a parked car, with another car that brakes."""
    kinds = [PROPOSED, REPLACED, FAILSAFE]
    moments = [Moment(0.2 * k, (2.0 * k, 0.0, 0.0, 10.0, 0.0),
                      {"parked": (15.0, 3.0, 0.0, 0.0), "car": (30.0 + k, 0.0, 0.0, 5.0), "far": (400.0, 0.0, 0.0, 5.0)},
                      events={"car": "sudden_brake"}, target=10.0, shield=kinds[k % 3]) for k in range(11)]
    sizes = {"ego": ("ego", 4.5, 1.8), "parked": ("parked_car", 4.4, 1.8), "car": ("vehicle", 4.4, 1.8),
             "far": ("vehicle", 4.4, 1.8)}
    return Drive(3, "mostly_static", moments, {"outcome": outcome, "time": 2.0}, sizes,
                 np.array([[x, 0.0] for x in range(0, 60)], dtype=float))


@pytest.fixture(scope="module")
def recorded():
    env = DrivingEnv(BuiltInScenarios())
    return record_drive(env, full_speed, 2, "mostly_static")


def test_recording_does_not_change_the_drive(recorded):
    plain = run_episode(DrivingEnv(BuiltInScenarios()), full_speed, 2, "mostly_static")
    for key in ("outcome", "time", "reward", "min_gap"):
        assert recorded.outcome[key] == plain[key]


def test_a_moment_for_every_decision(recorded):
    assert np.allclose(np.diff(recorded.times)[:-1], 0.2)
    assert recorded.times[-1] == pytest.approx(recorded.outcome["time"])
    for m in recorded.moments[:-1]:
        assert m.chosen.shape[1] == 2 and np.hypot(*(m.chosen[0] - m.ego[:2])) < 3.5
        assert (m.asked is not None) == (m.shield != PROPOSED)
        assert set(m.sets) <= set(m.obstacles) and set(m.obstacles) <= set(recorded.sizes)
    assert np.hypot(*(recorded.route[0] - recorded.moments[0].ego[:2])) < 1.0


def test_a_saved_drive_comes_back(recorded, tmp_path):
    recorded.save(tmp_path / "deep" / "drive.pkl.gz")
    back = Drive.load(tmp_path / "deep" / "drive.pkl.gz")
    assert back.outcome == recorded.outcome and np.array_equal(back.times, recorded.times)
    assert np.array_equal(back.moments[5].chosen, recorded.moments[5].chosen)


def test_obstacles_are_counted_by_kind_and_distance():
    assert describe(made_up()) == "1 standing and 2 moving obstacles"
    assert describe(made_up(), within=60.0) == "1 standing and 1 moving obstacles"


def test_pictures_run_in_real_time_and_the_last_one_stays():
    t = frame_times(made_up(), fps=30)
    assert len(t) == 61 + int(HOLD * 30)
    assert np.allclose(np.diff(t[:61]), 1 / 30) and np.all(t[61:] == t[-1]) and t[-1] == pytest.approx(2.0)


def drawn(drive, t, title="Title"):
    hud = Hud(drive, load_map("maps/sample_grid.net.xml"), SIZE, title, "Note")
    return hud.draw(np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8), t, lambda x, y, z: (480.0, 300.0))


def light(picture):
    """The colour of the light beside what the shield says: the brightest spot at the top of the middle."""
    top = picture[int(51 * 0.5):int(71 * 0.5), 250:710].reshape(-1, 3).astype(int)
    colours = np.array([GREEN, AMBER, RED])
    near = np.abs(top[:, None] - colours[None]).sum(axis=2) < 12
    return tuple(colours[near.sum(axis=0).argmax()])


def test_the_light_shows_what_the_shield_did():
    for k, kind in enumerate((PROPOSED, REPLACED, FAILSAFE)):
        assert light(drawn(made_up(), 0.2 * k + 0.1)) == SHIELD[kind][0]


def test_the_end_says_how_the_drive_went():
    assert light(drawn(made_up(GOAL), 2.0)) == GREEN
    assert light(drawn(made_up(COLLISION), 2.0)) == RED


def test_a_long_title_stays_readable_when_the_drive_ends():
    title = "Bus stand and lake road, Ukkadam"
    before, after = drawn(made_up(GOAL), 0.1, title), drawn(made_up(GOAL), 2.0, title)
    assert (before[18:70, 18:375] == after[18:70, 18:375]).all()


def test_an_event_is_written_above_the_vehicle():
    calm = made_up()
    for m in calm.moments:
        m.events = {}
    assert (drawn(made_up(), 0.1) != drawn(calm, 0.1))[230:300, 380:580].any()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_clips_are_joined(tmp_path):
    import cv2
    page = still(title_card("Title", ["a line"], size=(320, 180), table=[("a", "b"), ("c", 1)]), 0.5, tmp_path / "a.mp4")
    writer = Writer(tmp_path / "b.mp4", (320, 180))
    for _ in range(10):
        writer.add(np.full((180, 320, 3), 200, dtype=np.uint8))
    writer.close()
    film = cv2.VideoCapture(str(join([page, tmp_path / "b.mp4"], tmp_path / "all.mp4")))
    assert int(film.get(cv2.CAP_PROP_FRAME_COUNT)) == 25
