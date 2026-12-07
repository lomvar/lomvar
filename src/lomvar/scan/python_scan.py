"""Python call-site scanner: ``ast`` first, regex fallback when the file does not parse."""

from __future__ import annotations

import ast

from lomvar.schema import CodeCallSite

from ._common import (
    MAX_TOKEN_KEYS,
    RETRY_RE,
    build_flags,
    clean_model,
    has_cache_marker,
    match_api,
    passes_guard,
)
from ._regex import scan_regex

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _chain(node: ast.AST) -> list[str] | None:
    """Attribute names of ``a.b().c.d`` as [a, b, c, d]; calls and subscripts are walked through."""
    names: list[str] = []
    while True:
        if isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Name):
            names.append(node.id)
            return names[::-1]
        else:
            return None


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _str_value(node: ast.AST | None, consts: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return clean_model(node.value)
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    return None


def _module_consts(tree: ast.Module) -> dict[str, str]:
    consts: dict[str, str] = {}
    for stmt in tree.body:
        target: ast.AST | None = None
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if isinstance(target, ast.Name) and isinstance(value, ast.Constant):
            model = clean_model(value.value)
            if model:
                consts[target.id] = model
    return consts


def _gemini_model_from_ctor(call: ast.AST, consts: dict[str, str]) -> str | None:
    """Model id of ``GenerativeModel("gemini-...")`` (legacy Google SDK), else None."""
    if not isinstance(call, ast.Call):
        return None
    names = _chain(call.func)
    if not names or names[-1] != "GenerativeModel":
        return None
    arg = call.args[0] if call.args else None
    for kw in call.keywords:
        if kw.arg in ("model_name", "model"):
            arg = kw.value
    return _str_value(arg, consts)


def _gemini_vars(tree: ast.AST, consts: dict[str, str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        model = _gemini_model_from_ctor(value, consts)
        if model:
            for t in targets:
                key = _dotted(t)
                if key:
                    found[key] = model
    return found


def _has_try(nodes: list[ast.stmt], exits: bool) -> bool:
    """True if a ``try`` sits directly in ``nodes``; with ``exits``, its body must return/break."""
    for stmt in nodes:
        if isinstance(stmt, ast.Try):
            if not exits:
                return True
            if any(isinstance(n, (ast.Return, ast.Break)) for n in ast.walk(stmt)):
                return True
    return False


def _is_retry_for(node: ast.For | ast.AsyncFor) -> bool:
    """A for loop that retries one call: named for retries, or range(n) with try that exits."""
    header = ast.unparse(node.target) + " " + ast.unparse(node.iter)
    if RETRY_RE.search(header):
        return True
    it = node.iter
    is_range = isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
    return is_range and _has_try(node.body, exits=True)


def _is_retry_while(node: ast.While) -> bool:
    """A while loop that retries one call: named for retries, or its body wraps work in try."""
    return bool(RETRY_RE.search(ast.unparse(node.test))) or _has_try(node.body, exits=False)


class _Finder(ast.NodeVisitor):
    def __init__(self, text: str, rel: str, tree: ast.Module) -> None:
        self.rel = rel
        self.lower = text.lower()
        self.has_cc = has_cache_marker(text)
        self.consts = _module_consts(tree)
        self.gemini = _gemini_vars(tree, self.consts)
        self.litellm_names = {
            (a.asname or a.name)
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module == "litellm"
            for a in n.names
            if a.name in ("completion", "acompletion")
        }
        self.depth = 0
        self.sites: list[CodeCallSite] = []

    # --- loop tracking -------------------------------------------------------------
    def _loop_body(self, nodes: list[ast.AST]) -> None:
        self.depth += 1
        for n in nodes:
            self.visit(n)
        self.depth -= 1

    def _plain_body(self, nodes: list[ast.AST]) -> None:
        """Visit a retry loop's body without counting it as a loop."""
        for n in nodes:
            self.visit(n)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        if _is_retry_for(node):
            self._plain_body(list(node.body))
        else:
            self._loop_body(list(node.body))
        for n in node.orelse:
            self.visit(n)

    visit_AsyncFor = visit_For  # type: ignore[assignment]

    def visit_While(self, node: ast.While) -> None:
        if _is_retry_while(node):
            self._plain_body([node.test, *node.body])
        else:
            self._loop_body([node.test, *node.body])
        for n in node.orelse:
            self.visit(n)

    def _comp(self, node: ast.AST) -> None:
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comp  # type: ignore[assignment]

    def _scope(self, node: ast.AST) -> None:
        saved, self.depth = self.depth, 0
        self.generic_visit(node)
        self.depth = saved

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = _scope  # type: ignore[assignment]

    # --- call-sites ----------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        self._maybe_site(node)
        self.generic_visit(node)

    def _maybe_site(self, node: ast.Call) -> None:
        func = node.func
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        spread = any(k.arg is None for k in node.keywords)
        provider = api = None
        if isinstance(func, ast.Name) and func.id in self.litellm_names:
            provider, api = "litellm", func.id
        elif (
            isinstance(func, ast.Attribute)
            and func.attr in ("completion", "acompletion")
            and isinstance(func.value, ast.Name)
            and func.value.id == "litellm"
        ):
            provider, api = "litellm", func.attr
        elif isinstance(func, ast.Attribute):
            names = _chain(func)
            hit = match_api(names) if names else None
            if hit and passes_guard(hit[0], hit[1], self.lower, "model" in kw):
                provider, api = hit
        if provider is None or api is None:
            return

        model = _str_value(kw.get("model"), self.consts)
        if model is None and provider == "google" and "model" not in kw:
            recv = func.value if isinstance(func, ast.Attribute) else None
            model = _gemini_model_from_ctor(recv, self.consts) if recv is not None else None
            if model is None and recv is not None:
                model = self.gemini.get(_dotted(recv) or "")
        has_max = spread or any(k in kw for k in MAX_TOKEN_KEYS)
        stream = isinstance(kw.get("stream"), ast.Constant) and kw["stream"].value is True
        line = getattr(func, "end_lineno", None) or node.lineno
        flags = build_flags(
            provider,
            api,
            in_loop=self.depth > 0,
            has_max_tokens=has_max,
            stream=stream,
            file_has_cache_control=self.has_cc,
        )
        self.sites.append(CodeCallSite(self.rel, line, "python", provider, api, model, flags))


def scan_python_source(text: str, rel: str) -> tuple[list[CodeCallSite], list[str]]:
    """Return (call-sites, warnings) for one Python file."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        sites = scan_regex(text, rel, "python")
        return sites, [f"{rel}: could not be parsed as Python; used the regex fallback"]
    finder = _Finder(text, rel, tree)
    finder.visit(tree)
    finder.sites.sort(key=lambda s: (s.line, s.api))
    return finder.sites, []
