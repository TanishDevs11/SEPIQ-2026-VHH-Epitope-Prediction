"""Every documented command must point at something that exists.

Three times a documented command turned out not to run (``make data``, the G8
gate module, ``make cv``/``train_cv.py``). This test walks the commands the
docs advertise and asserts that each script, module and ``make`` target they
name is real, so the docs cannot drift from the code without a test going red.

Sources:

* the root ``README.md`` Track B, Data access and Quickstart sections (fenced
  blocks + inline commands),
* ``track_b/README.md`` (except its "Planned, not implemented" section, which
  names missing files on purpose and contains no runnable command),
* ``track_b/CLAUDE.md``,
* ``track_b/Makefile`` (recipes and the ``make help`` text).

A command is a fenced shell line, or an inline code span that starts with
``make``, ``python``, ``pytest``, ``cd track_b`` or ``../.venv``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from sepiq_b import REPO_ROOT, TRACK_B_ROOT

PLANNED_HEADING = "## Planned, not implemented"
INLINE_PREFIXES = ("make ", "python ", "pytest", "cd track_b", "../.venv")


@dataclass(frozen=True)
class Reference:
    source: str
    command: str
    kind: str  # "script" | "module" | "make"
    target: str

    def exists(self, make_targets: set[str]) -> bool:
        if self.kind == "make":
            return self.target in make_targets
        if self.kind == "script":
            return (TRACK_B_ROOT / self.target).is_file()
        module = TRACK_B_ROOT / "src" / Path(*self.target.split("."))
        return module.with_suffix(".py").is_file() or (module / "__init__.py").is_file()


def _root_section(text: str, heading: str) -> str:
    start = text.index(f"\n## {heading}\n") + 1
    end = text.index("\n## ", start + 1)
    return text[start:end]


def _without_planned(text: str) -> str:
    if PLANNED_HEADING not in text:
        return text
    start = text.index(PLANNED_HEADING)
    nxt = text.find("\n## ", start + 1)
    return text[:start] + (text[nxt:] if nxt != -1 else "")


def _commands_from_markdown(text: str) -> list[str]:
    commands: list[str] = []
    for block in re.findall(r"```(?:bash|sh)?\n(.*?)```", text, re.DOTALL):
        for line in block.splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                commands.append(line)
    for span in re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.DOTALL)):
        if span.startswith(INLINE_PREFIXES):
            commands.append(span.strip())
    return commands


def _references(source: str, command: str) -> list[Reference]:
    refs: list[Reference] = []
    command = re.sub(r"^cd track_b\s*&&\s*", "", command)
    make = re.match(r"^make\s+([A-Za-z][\w-]*)", command)
    if make:
        refs.append(Reference(source, command, "make", make.group(1)))
    for script in re.findall(r"(scripts/[\w./-]+\.py)", command):
        refs.append(Reference(source, command, "script", script))
    for module in re.findall(r"-m\s+(sepiq_b[\w.]*)", command):
        refs.append(Reference(source, command, "module", module))
    for module in re.findall(r"from\s+(sepiq_b[\w.]*)\s+import", command):
        refs.append(Reference(source, command, "module", module))
    return refs


def makefile_targets() -> set[str]:
    text = (TRACK_B_ROOT / "Makefile").read_text(encoding="utf-8")
    return set(re.findall(r"^([A-Za-z][\w-]*):(?!=)", text, re.MULTILINE))


def documented_references() -> list[Reference]:
    refs: list[Reference] = []
    root = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for heading in ("Track B", "Data access", "Quickstart"):
        for cmd in _commands_from_markdown(_root_section(root, heading)):
            refs += _references(f"README.md ({heading})", cmd)
    readme = _without_planned((TRACK_B_ROOT / "README.md").read_text(encoding="utf-8"))
    for cmd in _commands_from_markdown(readme):
        refs += _references("track_b/README.md", cmd)
    for cmd in _commands_from_markdown((TRACK_B_ROOT / "CLAUDE.md").read_text(encoding="utf-8")):
        refs += _references("track_b/CLAUDE.md", cmd)

    makefile = (TRACK_B_ROOT / "Makefile").read_text(encoding="utf-8")
    for line in makefile.splitlines():
        if line.startswith("\t@echo"):
            for target in re.findall(r"\bmake\s+([a-z][\w-]*)", line):
                refs.append(Reference("track_b/Makefile (help)", line.strip(), "make", target))
        elif line.startswith("\t"):
            refs += _references("track_b/Makefile (recipe)", line.strip())
    return refs


REFERENCES = documented_references()


def test_the_walker_finds_the_known_commands():
    """Guard against the parser silently finding nothing."""
    targets = {(r.kind, r.target) for r in REFERENCES}
    assert ("script", "scripts/run_gates.py") in targets
    assert ("make", "data") in targets
    assert ("module", "sepiq_b.submit.validator") in targets
    assert len(REFERENCES) >= 20


@pytest.mark.parametrize("ref", REFERENCES, ids=lambda r: f"{r.source}:{r.kind}:{r.target}")
def test_documented_command_target_exists(ref):
    assert ref.exists(makefile_targets()), f"{ref.source} documents `{ref.command}`, but {ref.kind} {ref.target!r} does not exist"


def test_planned_files_are_not_advertised_as_commands():
    planned = ("train_cv.py", "predict.py", "cnn.py", "ensemble.py")
    for ref in REFERENCES:
        assert not ref.target.endswith(planned), f"{ref.source} still runs {ref.target}"


def test_module_commands_put_src_on_the_path():
    """`sepiq_b` is not pip-installed in the shared .venv, so `python -m sepiq_b...`
    fails with ModuleNotFoundError (this is how `make submit-check` was broken).
    A documented command that imports it must add src/ to the path itself."""
    for ref in REFERENCES:
        if ref.kind == "module":
            assert "-m sepiq_b" not in ref.command, f"{ref.source}: `{ref.command}` cannot import sepiq_b"
            assert "sys.path.insert(0, 'src')" in ref.command or "PYTHONPATH" in ref.command, ref.command
