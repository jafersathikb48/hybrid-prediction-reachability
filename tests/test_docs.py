"""The README, the docs pages and the scripts' own help only name files, options and headings that exist."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
CODE = [p for folder in ("hpr", "scripts", "examples") for p in sorted((ROOT / folder).rglob("*.py"))]
OPTIONS = {p.name: set(re.findall(r"""["'](--[a-z][\w-]*)["']""", p.read_text(encoding="utf-8")))
           for folder in ("scripts", "examples") for p in (ROOT / folder).glob("*.py")}


def name(path):
    return path.relative_to(ROOT).as_posix()


def headings(page):
    """The anchors GitHub gives the headings of a page."""
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    return {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}


def test_links_lead_somewhere():
    wrong = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
            if link.startswith(("http://", "https://")):
                continue
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            if not target.exists() or anchor and anchor not in headings(target):
                wrong.append((name(page), link))
    assert not wrong


def test_commands_use_scripts_and_options_that_exist():
    wrong, seen = [], 0
    for file in PAGES + CODE:
        for line in file.read_text(encoding="utf-8").splitlines():
            for script, rest in re.findall(r"python (?:scripts|examples)[\\/](\w+\.py)([^#`]*)", line):
                seen += 1
                if script not in OPTIONS or not set(re.findall(r"(?<![\w-])--[a-z][\w-]*", rest)) <= OPTIONS[script]:
                    wrong.append((name(file), line.strip()))
    assert not wrong and seen > 100
