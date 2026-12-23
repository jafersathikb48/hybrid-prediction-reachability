"""The pages with results at the end of a film."""

from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="OpenCV is not installed")

from hpr.video.results import OURS, PUBLISHED, agent_page, comparison_page, read_table  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "docs" / "results" / "comparison"


def test_a_report_is_read_by_method_and_metric(tmp_path):
    file = tmp_path / "report.md"
    file.write_text("Head\n\n| Metric | A | B |\n|---|---|---|\n| Success rate (%) | 99.0 ± 1.0 | – |\n\n"
                    "| Other | A |\n|---|---|\n| x | 1 |\n", encoding="utf-8")
    assert read_table(file) == {"A": {"Success rate (%)": "99.0 ± 1.0"}, "B": {"Success rate (%)": "–"}}


@pytest.mark.parametrize("name", ["normal", "dense"])
def test_every_method_is_in_the_reports(name):
    assert {OURS, *PUBLISHED} <= set(read_table(FOLDER / f"{name}.md"))


def test_the_pages_stay_inside_the_picture():
    size = (960, 540)
    for page in (agent_page(FOLDER, size), comparison_page(FOLDER / "normal.md", "Title", ["A note"], size)):
        assert page.shape == (540, 960, 3)
        assert (page[:, :20] == 255).all() and (page[:, -20:] == 255).all() and page.min() < 50
