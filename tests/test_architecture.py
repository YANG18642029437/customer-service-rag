from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_business_layers_do_not_import_concrete_entrypoints_or_adapters():
    restricted_prefixes = (
        "src.adapters",
        "src.api",
        "src.container",
    )
    checked_roots = (
        PROJECT_ROOT / "src" / "services",
        PROJECT_ROOT / "src" / "workflows",
    )

    violations = []
    for root in checked_roots:
        for path in root.rglob("*.py"):
            for module in _imported_modules(path):
                if module.startswith(restricted_prefixes):
                    violations.append(
                        f"{path.relative_to(PROJECT_ROOT)} imports {module}"
                    )

    assert violations == []
