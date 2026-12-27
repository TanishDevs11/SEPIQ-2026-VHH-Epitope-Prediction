"""Structure checks for the root README: short paragraphs, live links, honest badges."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from urllib.parse import unquote

from sepiq_b import REPO_ROOT, TRACK_B_ROOT

README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
PROSE = re.sub(r"^```.*?^```", "", README, flags=re.MULTILINE | re.DOTALL)
MAX_LINES = 4
COLUMNS = 100


def paragraphs(text: str) -> list[str]:
    """Paragraphs and list items; tables, headings and HTML lines are not prose."""
    blocks: list[list[str]] = [[]]
    for raw in text.splitlines():
        line = re.sub(r"^\s*(>\s?)?", "", raw)
        if not line or re.match(r"[#|<!]|\[!", line):
            blocks.append([])
        elif re.match(r"([-*]|\d+\.)\s", line):
            blocks.append([line])
        else:
            blocks[-1].append(line)
    return [" ".join(b) for b in blocks if b]


def anchors(text: str) -> set[str]:
    seen: Counter[str] = Counter()
    result = set()
    for title in re.findall(r"^#{1,6} (.+)$", text, re.MULTILINE):
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        result.add(slug if not seen[slug] else f"{slug}-{seen[slug]}")
        seen[slug] += 1
    return result


def test_no_paragraph_is_longer_than_four_lines():
    long = [p[:80] for p in paragraphs(PROSE) if math.ceil(len(p) / COLUMNS) > MAX_LINES]
    assert not long


def test_every_relative_link_and_image_resolves():
    targets = re.findall(r"\]\(([^)\s]+)\)", PROSE) + re.findall(r'src="([^"]+)"', PROSE)
    known = anchors(PROSE)
    broken = []
    for target in targets:
        if target.startswith("#"):
            if target[1:] not in known:
                broken.append(target)
        elif not target.startswith("http") and not (REPO_ROOT / target).exists():
            broken.append(target)
    assert len(targets) > 50
    assert not broken


def test_every_image_has_alt_text():
    assert all(re.search(r'alt="[^"]{20,}"', tag) for tag in re.findall(r"<img [^>]+>", PROSE))
    assert "![](" not in PROSE


def test_track_a_commands_name_real_modules():
    modules = re.findall(r"^python -m (src[\w.]*)", README, re.MULTILINE)
    assert modules
    assert all((REPO_ROOT / (m.replace(".", "/") + ".py")).is_file() for m in modules)


def test_gate_badge_matches_the_last_gate_run():
    data = json.loads((TRACK_B_ROOT / "reports" / "gates.json").read_text(encoding="utf-8"))
    counts = Counter(g["status"] for g in data["gates"])
    expected = " · ".join(f"{counts[s]} {s}" for s in ("PASS", "WARN", "BLOCKED", "FAIL"))
    assert f"gates-{expected}-" in unquote(README)


def test_details_blocks_are_balanced():
    assert PROSE.count("<details>") == PROSE.count("</details>") == PROSE.count("<summary>")
