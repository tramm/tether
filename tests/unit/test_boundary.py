"""The library (src/tether) never imports an application (src/app).

docs/state_machine.md, section 11.6: imports point one way.
"""

import ast
from pathlib import Path

LIBRARY = Path(__file__).parents[2] / "src" / "tether"
APPLICATION_PACKAGES = {"app"}


def imported_modules(source: Path) -> list[str]:
    tree = ast.parse(source.read_text(), filename=str(source))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return names


def test_library_does_not_import_applications():
    offenders = [
        f"{source.relative_to(LIBRARY.parent)}: {name}"
        for source in sorted(LIBRARY.rglob("*.py"))
        for name in imported_modules(source)
        if name.split(".")[0] in APPLICATION_PACKAGES
    ]
    assert offenders == []


def test_the_check_sees_the_library():
    assert (LIBRARY / "agent.py").exists()
