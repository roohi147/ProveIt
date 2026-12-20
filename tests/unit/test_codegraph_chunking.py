"""Property-based and unit tests for AST-aware chunking line coverage."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proveit.codegraph import ChunkKind, Language, SymbolKind, parse_file

_PY_BLOCKS = st.lists(
    st.sampled_from(
        [
            "import os\nimport sys",
            "# module comment\nCONST = 42",
            "def alpha(x: int) -> int:\n    '''Alpha doc.'''\n    y = x + 1\n    return y",
            "@staticmethod\ndef beta(a: str, b: str) -> str:\n    res = a + b\n    return res",
            ("class EmptyBox:\n    '''An empty class.'''\n    VALUE = 1\n"),
            (
                "class Worker:\n"
                "    '''Worker class.'''\n"
                "    retries = 3\n\n"
                "    def run(self, item: int) -> int:\n"
                "        step1 = item * 2\n"
                "        step2 = step1 + 1\n"
                "        return step2\n\n"
                "    def stop(self) -> None:\n"
                "        return None"
            ),
            "",
        ]
    ),
    min_size=1,
    max_size=8,
)

_MD_BLOCKS = st.lists(
    st.sampled_from(
        [
            "Intro paragraph before headings.",
            "# Overview\nLine one\nLine two",
            "## Usage\n```python\n# not a heading inside fence\nprint(1)\n```\nAfter fence.",
            "### Details\nMore text.",
        ]
    ),
    min_size=1,
    max_size=6,
)


def _assert_exact_line_partition(rel_path: str, content: str, max_chunk_lines: int) -> None:
    lines = content.splitlines()
    result = parse_file(
        rel_path,
        content,
        commit_sha="deadbeef" * 5,
        max_chunk_lines=max_chunk_lines,
        overlap_lines=2,
    )
    if not lines:
        assert result.chunks == ()
        return

    chunks = result.chunks
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == len(lines)

    seen_lines: list[int] = []
    for idx, chunk in enumerate(chunks):
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
        if idx > 0:
            assert chunk.start_line == chunks[idx - 1].end_line + 1
        seen_lines.extend(range(chunk.start_line, chunk.end_line + 1))

    assert seen_lines == list(range(1, len(lines) + 1))
    reconstructed = "\n".join(chunk.text for chunk in chunks)
    assert reconstructed == "\n".join(lines)


@given(blocks=_PY_BLOCKS, max_lines=st.integers(min_value=3, max_value=25))
@settings(max_examples=80, deadline=None)
def test_python_chunk_coverage_property(blocks: list[str], max_lines: int) -> None:
    content = "\n\n".join(blocks) + "\n"
    _assert_exact_line_partition("pkg/sample.py", content, max_lines)


@given(blocks=_MD_BLOCKS, max_lines=st.integers(min_value=3, max_value=20))
@settings(max_examples=40, deadline=None)
def test_markdown_chunk_coverage_property(blocks: list[str], max_lines: int) -> None:
    content = "\n\n".join(blocks) + "\n"
    _assert_exact_line_partition("docs/guide.md", content, max_lines)


def test_large_function_splits_on_statement_boundaries_with_overlap() -> None:
    body_lines = [f"    x{i} = {i}" for i in range(1, 21)]
    content = (
        "def big_fn(n: int) -> int:\n    '''Big.'''\n"
        + "\n".join(body_lines)
        + "\n    return x20\n"
    )
    res = parse_file("big.py", content, commit_sha="abc123", max_chunk_lines=8, overlap_lines=2)

    assert len(res.chunks) >= 3
    assert res.chunks[0].chunk_kind == ChunkKind.FUNCTION
    assert res.chunks[0].docstring == "Big."
    assert any(c.chunk_kind == ChunkKind.FUNCTION_PART for c in res.chunks[1:])
    assert all(c.overlap_text for c in res.chunks[1:])
    _assert_exact_line_partition("big.py", content, max_chunk_lines=8)


def test_markdown_ignores_fenced_headings() -> None:
    content = "Preamble line\n# First\n```bash\n# bash comment not heading\n```\n## Second\nBody\n"
    res = parse_file("README.md", content, commit_sha="sha1")
    titles = [c.symbol_name for c in res.chunks]
    assert titles == ["README (preamble)", "First", "Second"]
    assert all(c.chunk_kind == ChunkKind.DOC_SECTION for c in res.chunks)


def test_js_ts_and_tsx_parsing_and_empty_file() -> None:
    ts_code = (
        "import { helper } from './util';\n"
        "export class Service {\n"
        "  process(id: number): number {\n"
        "    return helper(id);\n"
        "  }\n"
        "}\n"
        "export const arrowFn = (a: number, b: number): number => {\n"
        "  return a + b;\n"
        "};\n"
    )
    res = parse_file("web/service.ts", ts_code, commit_sha="sha2")
    assert res.language == Language.TYPESCRIPT
    sym_names = {s.name: s.kind for s in res.symbols}
    assert sym_names["Service"] == SymbolKind.CLASS
    assert sym_names["process"] == SymbolKind.METHOD
    assert sym_names["arrowFn"] == SymbolKind.FUNCTION
    assert len(res.imports) == 1
    assert res.imports[0].name == "helper"
    assert any(c.callee_name == "helper" for c in res.calls)
    _assert_exact_line_partition("web/service.ts", ts_code, max_chunk_lines=80)

    tsx_res = parse_file("web/App.tsx", "export function App() { return <div />; }\n")
    assert tsx_res.language == Language.TSX
    assert any(s.name == "App" for s in tsx_res.symbols)

    empty_res = parse_file("empty.py", "")
    assert empty_res.chunks == ()
    assert empty_res.symbols == ()

    with pytest.raises(ValueError, match="max_chunk_lines"):
        parse_file("empty.py", "", max_chunk_lines=0)
