"""Content-hash and SHA-keyed JSON caching for parsed files and CodeGraphs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from proveit.codegraph.graph import CodeGraph
from proveit.codegraph.models import FileParseResult
from proveit.codegraph.parser import PARSER_VERSION, compute_content_hash, parse_file


class CodeGraphCache:
    """Disk cache storing parsed `FileParseResult`s by content hash and graphs by commit SHA."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.files_dir = cache_dir / "files"
        self.graphs_dir = cache_dir / "graphs"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)

    def _file_cache_path(
        self,
        rel_path: str,
        content_hash: str,
        max_chunk_lines: int,
        overlap_lines: int,
    ) -> Path:
        key_raw = f"{PARSER_VERSION}:{rel_path}:{content_hash}:{max_chunk_lines}:{overlap_lines}"
        key = compute_content_hash(key_raw)[:24]
        return self.files_dir / f"{key}.json"

    def get_or_parse_file(
        self,
        rel_path: str,
        content: str,
        commit_sha: str,
        *,
        max_chunk_lines: int = 80,
        overlap_lines: int = 4,
    ) -> tuple[FileParseResult, bool]:
        """Return `(FileParseResult, cache_hit)` using content-hash lookup."""
        content_hash = compute_content_hash(content)
        cache_path = self._file_cache_path(rel_path, content_hash, max_chunk_lines, overlap_lines)
        if cache_path.exists():
            cached = FileParseResult.model_validate_json(cache_path.read_text(encoding="utf-8"))
            # Re-stamp commit_sha onto chunks so reused content reflects the queried SHA.
            updated_chunks = tuple(
                chunk.model_copy(update={"commit_sha": commit_sha}) for chunk in cached.chunks
            )
            return cached.model_copy(update={"chunks": updated_chunks}), True

        parsed = parse_file(
            rel_path,
            content,
            commit_sha=commit_sha,
            max_chunk_lines=max_chunk_lines,
            overlap_lines=overlap_lines,
        )
        cache_path.write_text(parsed.model_dump_json(), encoding="utf-8")
        return parsed, False

    def build_or_load_graph(
        self,
        files: Mapping[str, str],
        commit_sha: str,
        *,
        max_chunk_lines: int = 80,
        overlap_lines: int = 4,
    ) -> tuple[CodeGraph, int]:
        """Build or load a `CodeGraph` for `commit_sha`, returning `(graph, cache_hits)`."""
        graph_path = self.graphs_dir / f"{commit_sha}.json"
        if commit_sha and graph_path.exists():
            raw_list = json.loads(graph_path.read_text(encoding="utf-8"))
            loaded = [FileParseResult.model_validate(item) for item in raw_list]
            return CodeGraph(commit_sha=commit_sha, file_results=loaded), len(loaded)

        results: list[FileParseResult] = []
        hits = 0
        for rel_path, content in sorted(files.items()):
            parsed, hit = self.get_or_parse_file(
                rel_path,
                content,
                commit_sha=commit_sha,
                max_chunk_lines=max_chunk_lines,
                overlap_lines=overlap_lines,
            )
            results.append(parsed)
            if hit:
                hits += 1

        if commit_sha:
            payload = [item.model_dump(mode="json") for item in results]
            graph_path.write_text(json.dumps(payload), encoding="utf-8")
        return CodeGraph(commit_sha=commit_sha, file_results=results), hits
