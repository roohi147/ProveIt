"""Tests for symbol index, cross-file call graph, test mapping, blast radius, and cache."""

from __future__ import annotations

import subprocess
from pathlib import Path

from proveit.codegraph import (
    CodeGraphCache,
    SymbolKind,
    build_code_graph,
    build_code_graph_from_repo,
)
from proveit.git import GitRepo


def _fixture_files() -> dict[str, str]:
    return {
        "billing/__init__.py": "",
        "billing/tax.py": ("def compute_tax(amount: float) -> float:\n    return amount * 0.1\n"),
        "billing/invoice.py": (
            "from .tax import compute_tax\n\n"
            "class Invoice:\n"
            "    def _round(self, value: float) -> float:\n"
            "        return round(value, 2)\n\n"
            "    def apply_discount(self, subtotal: float, rate: float) -> float:\n"
            "        taxed = compute_tax(subtotal)\n"
            "        return self._round((subtotal + taxed) * (1.0 - rate))\n"
        ),
        "billing/checkout.py": (
            "from billing.invoice import Invoice\n"
            "from billing import tax as tax_mod\n\n"
            "def finalize_order(total: float) -> float:\n"
            "    inv = Invoice()\n"
            "    discounted = inv.apply_discount(total, 0.1)\n"
            "    extra = tax_mod.compute_tax(discounted)\n"
            "    return discounted + extra\n"
        ),
        "tests/test_invoice.py": (
            "from billing.invoice import Invoice\n\n"
            "def test_apply_discount() -> None:\n"
            "    inv = Invoice()\n"
            "    assert inv.apply_discount(100.0, 0.0) > 0\n"
        ),
        "web/calc.ts": ("export function doubleVal(x: number): number {\n  return x * 2;\n}\n"),
        "web/calc.test.ts": (
            "import { doubleVal } from './calc';\ntest('doubles', () => { doubleVal(2); });\n"
        ),
    }


def test_call_graph_callers_callees_test_mapping_and_blast_radius() -> None:
    graph = build_code_graph(_fixture_files(), commit_sha="sha-v1")

    # Symbol lookup
    discount_syms = graph.find_symbol("apply_discount")
    assert len(discount_syms) == 1
    assert discount_syms[0].qualified_name == "billing.invoice.Invoice.apply_discount"
    assert discount_syms[0].kind == SymbolKind.METHOD

    # Callers of compute_tax: both apply_discount and finalize_order (via alias tax_mod)
    tax_callers = graph.callers_of("compute_tax")
    caller_names = {edge.caller_name for edge in tax_callers}
    assert caller_names == {"Invoice.apply_discount", "finalize_order"}
    assert all(edge.callee_file == "billing/tax.py" for edge in tax_callers)

    # Callees of Invoice.apply_discount: compute_tax + self._round
    callees = graph.callees_of("billing.invoice.Invoice.apply_discount")
    callee_names = {edge.callee_name for edge in callees}
    assert {"compute_tax", "_round"} <= callee_names
    round_edge = next(e for e in callees if e.callee_name == "_round")
    assert round_edge.callee_id == "billing/invoice.py::billing.invoice.Invoice._round"

    # Test mapping
    assert graph.tests_for("billing/invoice.py", "apply_discount") == ["tests/test_invoice.py"]
    assert graph.tests_for("web/calc.ts") == ["web/calc.test.ts"]

    # Blast radius when modifying line 2 of billing/tax.py (`return amount * 0.1`)
    blast = graph.blast_radius({"billing/tax.py": [2]})
    assert [s.name for s in blast.impacted_symbols] == ["compute_tax"]
    assert {e.caller_name for e in blast.caller_edges} == {
        "Invoice.apply_discount",
        "finalize_order",
    }

    # Blast radius when modifying line 8 of billing/invoice.py
    inv_blast = graph.blast_radius({"billing/invoice.py": [8]})
    assert [s.name for s in inv_blast.impacted_symbols] == ["apply_discount"]
    assert "tests/test_invoice.py" in inv_blast.related_tests
    assert any(e.caller_name == "finalize_order" for e in inv_blast.caller_edges)


def test_codegraph_cache_reuses_unchanged_files_across_commits(tmp_path: Path) -> None:
    files_v1 = _fixture_files()
    cache = CodeGraphCache(tmp_path / "cg_cache")

    g1, hits1 = cache.build_or_load_graph(files_v1, commit_sha="commit-1")
    assert hits1 == 0
    assert len(g1.chunks) > 0

    # Same commit hits the full graph cache immediately.
    g1_again, hits1_again = cache.build_or_load_graph(files_v1, commit_sha="commit-1")
    assert hits1_again == len(files_v1)
    assert len(g1_again.chunks) == len(g1.chunks)

    # Modify only one file in commit-2 -> all other files hit the content-hash cache.
    files_v2 = dict(files_v1)
    files_v2["billing/tax.py"] = (
        "def compute_tax(amount: float) -> float:\n    return amount * 0.15\n"
    )
    g2, hits2 = cache.build_or_load_graph(files_v2, commit_sha="commit-2")
    assert hits2 == len(files_v1) - 1
    assert g2.commit_sha == "commit-2"
    assert all(c.commit_sha == "commit-2" for c in g2.chunks)


def test_build_code_graph_from_real_git_repo(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "T"], cwd=repo_dir, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], cwd=repo_dir, check=True, capture_output=True
    )

    (repo_dir / "app.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    (repo_dir / "data.bin").write_bytes(b"\x00\x01\x02")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    repo = GitRepo(repo_dir)
    graph = build_code_graph_from_repo(repo, "HEAD")
    assert "app.py" in graph.file_results
    assert "data.bin" not in graph.file_results
    assert graph.find_symbol("greet")[0].file == "app.py"
