"""Parse Code_Aster-style command catalog Python sources without importing ``libaster``.

The official ``Cata/Commands/*.py`` files define operator metadata using ``SIMP``, ``FACT``,
and related helpers. This module loads those files as **text**, parses a conservative subset
with the ``ast`` module, and exports JSON-schema-friendly structures for IDE completion.

If no catalog directory is present, callers still get a working API with empty results.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

_CATA_ENV_VAR: Final[str] = "CODE_ASTER_CATA_COMMANDS"


@dataclass
class KeywordSpec:
    """One keyword slot (SIMP/FACT-like) extracted heuristically from AST."""

    name: str
    kind: str  # 'SIMP' | 'FACT' | 'UNKNOWN'
    value_type: str
    required: bool
    default: Any | None
    validators: list[str] = field(default_factory=list)
    doc: str | None = None


@dataclass
class CommandSpec:
    """Single Code_Aster command / operator definition."""

    name: str
    category: str  # 'OPER' | 'MACRO' | 'PROC' | 'UNKNOWN'
    keywords: list[KeywordSpec] = field(default_factory=list)
    source_file: str | None = None
    raw_doc: str | None = None


def _type_name_from_ast(node: ast.expr | None) -> str:
    if node is None:
        return "any"
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return type(node.value).__name__
    if isinstance(node, ast.Tuple):
        inner = [_type_name_from_ast(elt) for elt in node.elts]
        return "tuple[" + ", ".join(inner) + "]"
    if isinstance(node, ast.Subscript):
        return ast.unparse(node) if hasattr(ast, "unparse") else "subscript"
    if isinstance(node, ast.Attribute):
        return ast.unparse(node) if hasattr(ast, "unparse") else "attr"
    return "expr"


def _literal_eval_safe(node: ast.expr) -> Any | None:
    try:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return None
    return None


class _CommandAstVisitor(ast.NodeVisitor):
    """Walk a catalog module AST and harvest command-like class bodies."""

    def __init__(self, source_path: Path) -> None:
        self.source_path = source_path
        self.commands: list[CommandSpec] = []
        self._current_class: str | None = None
        self._category: str = "UNKNOWN"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        name = node.name
        bases = [getattr(b, "id", None) or getattr(b, "attr", None) for b in node.bases]
        base_str = " ".join(str(b) for b in bases if b)
        category = "UNKNOWN"
        upper_b = base_str.upper()
        if "OPER" in upper_b:
            category = "OPER"
        elif "MACRO" in upper_b:
            category = "MACRO"
        elif "PROC" in upper_b:
            category = "PROC"
        self._current_class = name
        self._category = category
        self.generic_visit(node)
        self._current_class = None

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        func = node.func
        fname = ""
        if isinstance(func, ast.Name):
            fname = func.id
        elif isinstance(func, ast.Attribute):
            fname = func.attr

        if fname in ("SIMP", "FACT", "ASS", "EXCLUS", "PRESENT_ABSENT"):
            kw = self._keyword_from_call(fname, node)
            if kw and self._current_class:
                existing = next((c for c in self.commands if c.name == self._current_class), None)
                if existing is None:
                    spec = CommandSpec(
                        name=self._current_class,
                        category=self._category,
                        keywords=[kw],
                        source_file=str(self.source_path),
                    )
                    self.commands.append(spec)
                else:
                    existing.keywords.append(kw)
        self.generic_visit(node)

    def _keyword_from_call(self, fname: str, node: ast.Call) -> KeywordSpec | None:
        key_name = ""
        if node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                key_name = first.value
            elif isinstance(first, ast.Str):  # py<3.8 compat unused
                key_name = first.s
        if not key_name and node.keywords:
            for k in node.keywords:
                if k.arg == "nom" and isinstance(k.value, ast.Constant):
                    key_name = str(k.value.value)
        if not key_name:
            return None

        required = True
        default: Any | None = None
        typ = "string"
        validators: list[str] = []

        for kw in node.keywords:
            if kw.arg in ("optional", "optionnel"):
                val = _literal_eval_safe(kw.value) if kw.value else None
                if isinstance(val, bool):
                    required = not val
            elif kw.arg in ("defaut", "default", "vale"):
                default = _literal_eval_safe(kw.value) if kw.value else None
            elif kw.arg in ("typ", "val", "type"):
                if isinstance(kw.value, ast.Name):
                    typ = kw.value.id
                elif isinstance(kw.value, ast.Constant):
                    typ = str(kw.value.value)
                else:
                    typ = "expr"
            elif kw.arg in ("validators", "verif"):
                validators.append(ast.unparse(kw.value) if hasattr(ast, "unparse") else repr(kw.value))

        vt = typ
        if fname == "FACT":
            vt = "fact." + vt
        elif fname == "SIMP":
            vt = "simp." + vt

        return KeywordSpec(
            name=key_name,
            kind=fname,
            value_type=vt,
            required=required,
            default=default,
            validators=validators,
        )


def _parse_py_file(path: Path) -> list[CommandSpec]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.warning("Cannot read catalog file %s: %s", path, exc)
        return []
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        logger.debug("AST parse failed for %s: %s", path, exc)
        return []
    vis = _CommandAstVisitor(path)
    vis.visit(tree)
    for c in vis.commands:
        if c.source_file is None:
            c.source_file = str(path)
    return vis.commands


def _merge_commands(acc: dict[str, CommandSpec], specs: list[CommandSpec]) -> None:
    for s in specs:
        if s.name not in acc:
            acc[s.name] = s
        else:
            existing = acc[s.name]
            existing.keywords.extend(s.keywords)
            if s.raw_doc:
                existing.raw_doc = s.raw_doc


def _fallback_scan_regex(path: Path) -> list[CommandSpec]:
    """When AST parsing yields nothing, extract ``OPER_`` / ``MACRO_`` class names."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    names = re.findall(r"class\s+(OPER_\w+|MACRO_\w+|PROC_\w+)\s*\(", text)
    out: list[CommandSpec] = []
    for n in names:
        cat = "UNKNOWN"
        if n.startswith("OPER_"):
            cat = "OPER"
        elif n.startswith("MACRO_"):
            cat = "MACRO"
        elif n.startswith("PROC_"):
            cat = "PROC"
        out.append(CommandSpec(name=n, category=cat, source_file=str(path)))
    return out


def _catalog_root(explicit: Path | None) -> Path | None:
    if explicit is not None and explicit.is_dir():
        return explicit
    import os

    env = os.environ.get(_CATA_ENV_VAR)
    if env and Path(env).is_dir():
        return Path(env)
    return None


def _json_schema_for_command(spec: CommandSpec) -> dict[str, Any]:
    props: dict[str, Any] = {}
    required: list[str] = []
    for kw in spec.keywords:
        prop: dict[str, Any] = {
            "title": kw.name,
            "x-kind": kw.kind,
            "x-value-type": kw.value_type,
        }
        if kw.default is not None:
            prop["default"] = kw.default
        if "float" in kw.value_type.lower() or "float" in kw.name.lower():
            prop["type"] = "number"
        elif "int" in kw.value_type.lower():
            prop["type"] = "integer"
        elif "tuple" in kw.value_type.lower():
            prop["type"] = "array"
        else:
            prop["type"] = "string"
        props[kw.name] = prop
        if kw.required:
            required.append(kw.name)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": spec.name,
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": True,
        "x-category": spec.category,
    }


class CatalogParser:
    """Load and query Code_Aster command definitions from ``Cata/Commands``-style trees."""

    def __init__(self, catalog_dir: Path | None = None) -> None:
        self._dir = catalog_dir
        self._by_name: dict[str, CommandSpec] = {}
        self._schemas: dict[str, dict[str, Any]] = {}
        self._mtime_hash: str | None = None
        self._loaded: bool = False

    @property
    def catalog_dir(self) -> Path | None:
        return _catalog_root(self._dir)

    def _compute_fingerprint(self, root: Path) -> str:
        h = hashlib.sha256()
        for p in sorted(root.rglob("*.py")):
            try:
                st = p.stat()
                h.update(str(p).encode())
                h.update(str(st.st_mtime_ns).encode())
                h.update(str(st.st_size).encode())
            except OSError:
                continue
        return h.hexdigest()[:32]

    def parse_all(self, *, force: bool = False) -> dict[str, CommandSpec]:
        """Parse every ``*.py`` file under the catalog directory."""
        root = self.catalog_dir
        if root is None:
            logger.info("No Code_Aster catalog directory configured; export empty registry.")
            self._by_name = {}
            self._schemas = {}
            self._loaded = True
            return {}

        fp = self._compute_fingerprint(root)
        if not force and self._loaded and fp == self._mtime_hash:
            return dict(self._by_name)

        merged: dict[str, CommandSpec] = {}
        for py in sorted(root.rglob("*.py")):
            if py.name.startswith("__"):
                continue
            specs = _parse_py_file(py)
            if not specs:
                specs = _fallback_scan_regex(py)
            _merge_commands(merged, specs)

        self._by_name = merged
        self._schemas = {k: _json_schema_for_command(v) for k, v in merged.items()}
        self._mtime_hash = fp
        self._loaded = True
        logger.info("Catalog parsed: %s commands from %s", len(merged), root)
        return dict(self._by_name)

    def parse_command(self, name: str) -> CommandSpec | None:
        """Parse a single command by re-scanning files that plausibly define *name*."""
        root = self.catalog_dir
        if root is None:
            return None
        pat = re.compile(rf"class\s+{re.escape(name)}\b")
        for py in sorted(root.rglob("*.py")):
            try:
                text = py.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if pat.search(text):
                specs = _parse_py_file(py)
                for s in specs:
                    if s.name == name:
                        return s
                fb = _fallback_scan_regex(py)
                for s in fb:
                    if s.name == name:
                        return s
        return None

    def get_schema(self, command_name: str) -> dict[str, Any] | None:
        """Return cached JSON-schema-like dict for *command_name*."""
        if not self._loaded:
            self.parse_all()
        return self._schemas.get(command_name)

    def get_keywords(self, command_name: str) -> list[KeywordSpec]:
        spec = self._by_name.get(command_name)
        if spec is None and self.catalog_dir:
            self.parse_all()
            spec = self._by_name.get(command_name)
        if spec is None:
            alt = self.parse_command(command_name)
            if alt:
                self._by_name[command_name] = alt
                self._schemas[command_name] = _json_schema_for_command(alt)
                return list(alt.keywords)
        return list(spec.keywords) if spec else []

    def search(self, query: str, *, limit: int = 50) -> list[CommandSpec]:
        """Case-insensitive substring search on command names."""
        if not self._loaded:
            self.parse_all()
        q = query.strip().lower()
        if not q:
            return list(self._by_name.values())[:limit]
        hits: list[CommandSpec] = []
        for name, spec in sorted(self._by_name.items()):
            if q in name.lower():
                hits.append(spec)
            if len(hits) >= limit:
                break
        return hits

    def export_json_schema_bundle(self) -> str:
        """Serialize all command schemas to a single JSON string."""
        if not self._loaded:
            self.parse_all()
        bundle = {
            "version": 1,
            "command_count": len(self._schemas),
            "commands": self._schemas,
        }
        return json.dumps(bundle, indent=2, default=str)

    def write_cache(self, path: Path) -> Path:
        """Write :meth:`export_json_schema_bundle` to *path* for offline use."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.export_json_schema_bundle(), encoding="utf-8")
        return path

    @classmethod
    def from_env(cls) -> CatalogParser:
        """Factory using :envvar:`CODE_ASTER_CATA_COMMANDS` when set."""
        return cls(catalog_dir=None)


_GLOBAL_PARSER: CatalogParser | None = None


def get_global_catalog_parser() -> CatalogParser:
    """Process-wide singleton :class:`CatalogParser`."""
    global _GLOBAL_PARSER
    if _GLOBAL_PARSER is None:
        _GLOBAL_PARSER = CatalogParser()
    return _GLOBAL_PARSER


__all__ = [
    "CatalogParser",
    "CommandSpec",
    "KeywordSpec",
    "get_global_catalog_parser",
]
