"""AST safety pre-checks for synthesized proof tests (spec 5.8)."""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable

from proveit.codegraph.models import Language
from proveit.codegraph.parser import _get_parser
from proveit.proof.models import ASTPrecheckResult

# Stdlib modules that enable network, subprocess execution, native code, or arbitrary FS copy.
BLOCKED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "ctypes",
        "ftplib",
        "http",
        "imaplib",
        "multiprocessing",
        "poplib",
        "shutil",
        "smtplib",
        "socket",
        "socketserver",
        "ssl",
        "subprocess",
        "telnetlib",
        "urllib",
        "webbrowser",
    }
)

BLOCKED_BUILTINS: frozenset[str] = frozenset({"__import__", "compile", "eval", "exec"})


def _is_disallowed_path_literal(raw: str) -> bool:
    norm = raw.strip().replace("\\", "/")
    if not norm:
        return False
    if ".." in norm.split("/"):
        return True
    if norm.startswith("/"):
        return not (norm == "/tmp" or norm.startswith("/tmp/"))
    return bool(len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha())


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def run_ast_precheck(
    test_code: str,
    *,
    repo_packages: Iterable[str] = (),
    declared_test_deps: Iterable[str] = (),
) -> ASTPrecheckResult:
    """Verify synthesized test parses, defines `test_*`, and imports only safe allowed modules."""
    if not test_code.strip():
        return ASTPrecheckResult(ok=False, errors=("empty test_code",))

    try:
        tree = ast.parse(test_code)
    except SyntaxError as exc:
        return ASTPrecheckResult(
            ok=False,
            errors=(f"syntax_error:line={exc.lineno}:{exc.msg}",),
        )

    allowed = (
        set(sys.stdlib_module_names)
        | {"pytest", "proveit"}
        | {pkg.split(".")[0].strip().lower() for pkg in repo_packages if pkg.strip()}
        | {
            dep.split(".")[0].strip().lower().replace("-", "_")
            for dep in declared_test_deps
            if dep.strip()
        }
    ) - BLOCKED_STDLIB_MODULES

    errors: list[str] = []
    imported: set[str] = set()
    test_funcs: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            test_funcs.append(node.name)

        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0].strip()
                imported.add(top)
                if top in BLOCKED_STDLIB_MODULES or top.lower() not in allowed:
                    errors.append(f"disallowed_import:{alias.name}")

        elif isinstance(node, ast.ImportFrom):
            # Pytest files inside `/extra` should not rely on package-relative imports.
            if node.level > 0:
                errors.append("disallowed_relative_import")
            elif node.module:
                top = node.module.split(".")[0].strip()
                imported.add(top)
                if top in BLOCKED_STDLIB_MODULES or top.lower() not in allowed:
                    errors.append(f"disallowed_import:{node.module}")

        elif isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname in BLOCKED_BUILTINS:
                errors.append(f"disallowed_builtin_call:{cname}")
            elif cname in {"open", "Path", "PurePosixPath", "PureWindowsPath"}:
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and _is_disallowed_path_literal(arg.value)
                    ):
                        errors.append(f"disallowed_path_outside_tmp:{arg.value}")

    if not test_funcs:
        errors.append("missing_test_function:no def test_* found")

    dedup_errors = tuple(dict.fromkeys(errors))
    return ASTPrecheckResult(
        ok=len(dedup_errors) == 0,
        errors=dedup_errors,
        imported_modules=tuple(sorted(imported)),
        test_functions=tuple(test_funcs),
    )


BLOCKED_JS_MODULES: frozenset[str] = frozenset(
    {
        "child_process",
        "cluster",
        "dgram",
        "dns",
        "fs",
        "fs/promises",
        "http",
        "http2",
        "https",
        "net",
        "node:child_process",
        "node:cluster",
        "node:dgram",
        "node:dns",
        "node:fs",
        "node:fs/promises",
        "node:http",
        "node:http2",
        "node:https",
        "node:net",
        "node:tls",
        "node:vm",
        "node:worker_threads",
        "tls",
        "vm",
        "worker_threads",
    }
)

BLOCKED_JS_CALLS: frozenset[str] = frozenset(
    {"eval", "Function", "fetch", "exec", "execSync", "spawn", "spawnSync", "fork"}
)

DEFAULT_ALLOWED_JS_TEST_DEPS: frozenset[str] = frozenset(
    {"vitest", "jest", "@jest/globals", "assert", "node:assert", "node:test"}
)


def _strip_js_quotes(raw: str) -> str:
    txt = raw.strip()
    if len(txt) >= 2 and txt[0] == txt[-1] and txt[0] in ("'", '"', "`"):
        return txt[1:-1]
    return txt


def run_js_ast_precheck(
    test_code: str,
    *,
    language: Language = Language.TYPESCRIPT,
    declared_test_deps: Iterable[str] = (),
) -> ASTPrecheckResult:
    """Validate synthesized JS/TS Vitest/Jest test syntax, test case, and sandbox safety."""
    if not test_code.strip():
        return ASTPrecheckResult(ok=False, errors=("empty test_code",))

    ts_lang = (
        language
        if language in (Language.JAVASCRIPT, Language.TYPESCRIPT, Language.TSX)
        else Language.TYPESCRIPT
    )
    parser = _get_parser(ts_lang)
    src_bytes = test_code.encode("utf-8")
    tree = parser.parse(src_bytes)
    if tree.root_node.has_error:
        return ASTPrecheckResult(ok=False, errors=("syntax_error:js_ts_parse_error",))

    allowed_deps = DEFAULT_ALLOWED_JS_TEST_DEPS | {
        d.strip() for d in declared_test_deps if d.strip()
    }
    errors: list[str] = []
    imported: set[str] = set()
    test_funcs: list[str] = []

    def _validate_module_spec(mod: str) -> None:
        clean = _strip_js_quotes(mod)
        if not clean:
            return
        imported.add(clean)
        lowered = clean.lower()
        if lowered.startswith(("http://", "https://")):
            errors.append(f"disallowed_remote_import:{clean}")
            return
        if clean in BLOCKED_JS_MODULES:
            errors.append(f"disallowed_import:{clean}")
            return
        if clean.startswith("./") or clean.startswith("../"):
            return
        pkg_root = (
            clean
            if clean.startswith("@") and clean.count("/") <= 1
            else ("/".join(clean.split("/")[:2]) if clean.startswith("@") else clean.split("/")[0])
        )
        if pkg_root not in allowed_deps and clean not in allowed_deps:
            errors.append(f"disallowed_import:{clean}")

    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        for ch in reversed(node.children):
            stack.append(ch)

        if node.type == "import_statement":
            for ch in node.children:
                if ch.type == "string":
                    _validate_module_spec(src_bytes[ch.start_byte : ch.end_byte].decode("utf-8"))

        elif node.type == "new_expression":
            ctor = node.child_by_field_name("constructor")
            if ctor is not None:
                cname = src_bytes[ctor.start_byte : ctor.end_byte].decode("utf-8").strip()
                if cname == "Function":
                    errors.append("disallowed_js_call:Function")

        elif node.type == "call_expression":
            fn = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if fn is None:
                continue
            fn_name = src_bytes[fn.start_byte : fn.end_byte].decode("utf-8").strip()
            short_name = fn_name.split(".")[-1]

            if fn_name in ("test", "it"):
                label = "test_case"
                if args is not None:
                    for arg_ch in args.children:
                        if arg_ch.type == "string":
                            label = _strip_js_quotes(
                                src_bytes[arg_ch.start_byte : arg_ch.end_byte].decode("utf-8")
                            )
                            break
                test_funcs.append(label)

            if fn_name == "require" and args is not None:
                for arg_ch in args.children:
                    if arg_ch.type == "string":
                        _validate_module_spec(
                            src_bytes[arg_ch.start_byte : arg_ch.end_byte].decode("utf-8")
                        )
            elif short_name in BLOCKED_JS_CALLS or fn_name in BLOCKED_JS_CALLS:
                errors.append(f"disallowed_js_call:{fn_name}")

    if not test_funcs:
        errors.append("missing_test_function:no test(...) or it(...) call found")

    dedup = tuple(dict.fromkeys(errors))
    return ASTPrecheckResult(
        ok=len(dedup) == 0,
        errors=dedup,
        imported_modules=tuple(sorted(imported)),
        test_functions=tuple(test_funcs),
    )
