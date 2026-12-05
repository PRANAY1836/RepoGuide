"""Tree-sitter parsing: symbol spans and import records.

Source is only ever parsed as text. Nothing from a repository is imported or executed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache

import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_go
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_rust
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from app.processing.models import Relationship, Symbol

_GRAMMARS: dict[str, Callable[[], object]] = {
    "python": tree_sitter_python.language,
    "javascript": tree_sitter_javascript.language,
    "jsx": tree_sitter_javascript.language,
    "typescript": tree_sitter_typescript.language_typescript,
    "tsx": tree_sitter_typescript.language_tsx,
    "java": tree_sitter_java.language,
    "go": tree_sitter_go.language,
    "rust": tree_sitter_rust.language,
    "c": tree_sitter_c.language,
    "cpp": tree_sitter_cpp.language,
}

_MAX_DEPTH = 50
_MAX_TARGET_CHARS = 500

_CLASS_NODES = frozenset(
    {
        "class_definition", "class_declaration", "abstract_class_declaration",
        "interface_declaration", "enum_declaration", "record_declaration",
        "annotation_type_declaration", "struct_item", "enum_item", "trait_item",
        "union_item", "class_specifier", "struct_specifier", "enum_specifier",
        "union_specifier",
    }
)
_FUNCTION_NODES = frozenset(
    {
        "function_definition", "function_declaration", "generator_function_declaration",
        "method_definition", "method_declaration", "constructor_declaration",
        "compact_constructor_declaration", "function_item",
    }
)
# Nodes that name a scope for their members without being a chunk of their own.
_SCOPE_NODES = frozenset({"namespace_definition", "internal_module", "module", "mod_item"})
# Wrappers whose full span belongs to the declaration inside them.
_WRAPPERS = frozenset(
    {
        "export_statement", "decorated_definition", "template_declaration",
        "ambient_declaration", "expression_statement",
    }
)
# Containers that are simply looked through.
_TRANSPARENT = frozenset(
    {
        "preproc_ifdef", "preproc_if", "preproc_else", "preproc_elif", "linkage_specification",
        "declaration_list", "enum_body_declarations",
    }
)
_FUNCTION_VALUES = frozenset(
    {"arrow_function", "function_expression", "function", "generator_function"}
)
_LEADING_TRIVIA = frozenset({"comment", "line_comment", "block_comment", "attribute_item"})


class ParseError(Exception):
    """The source could not be parsed cleanly; the caller should use the fallback chunker."""


@dataclass(frozen=True)
class ParseResult:
    symbols: list[Symbol]
    relationships: list[Relationship]


def supports(language: str) -> bool:
    return language in _GRAMMARS


@cache
def _language(name: str) -> Language:
    return Language(_GRAMMARS[name]())


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _end_line(node: Node) -> int:
    row, column = node.end_point
    # A node ending at column 0 (e.g. a preprocessor line) does not occupy that line.
    return row if column == 0 and row > node.start_point[0] else row + 1


def parse_source(path: str, language: str, source: str) -> ParseResult:
    """Parse one file. Raises ``ParseError`` when the tree contains syntax errors."""
    tree = Parser(_language(language)).parse(source.encode("utf-8"))
    root = tree.root_node
    if root.has_error and _has_blocking_error(root):
        raise ParseError("syntax errors")
    symbols: list[Symbol] = []
    _walk(root, "", False, symbols, source.encode("utf-8").split(b"\n"), 0)
    return ParseResult(symbols, _relationships(path, language, root))


def _has_blocking_error(root: Node) -> bool:
    """False only if every error is a one-line blemish inside JSX text.

    The grammar rejects a bare ``&`` there, which JSX compilers accept.
    """
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_error or node.is_missing:
            parent = node.parent
            if (
                node.is_missing
                or parent is None
                or parent.type != "jsx_element"
                or node.start_point[0] != node.end_point[0]
                or not _text(node).startswith("&")
            ):
                return True
        elif node.has_error:
            stack.extend(node.children)
    return False


# ------------------------------------------------------------------ symbols


def _walk(
    node: Node, scope: str, in_class: bool, out: list[Symbol], lines: list[bytes], depth: int
) -> None:
    if depth > _MAX_DEPTH:
        return
    trivia_start: int | None = None  # first line of comments/attributes directly above
    trivia_end = -1
    for child in node.named_children:
        if child.type in _LEADING_TRIVIA:
            row, column = child.start_point
            # Only whole-line comments: a trailing comment belongs to the code before it.
            if not lines[row][:column].strip():
                if trivia_start is None or row + 1 > trivia_end + 1:
                    trivia_start = row + 1
                trivia_end = _end_line(child)
            continue
        start = child.start_point[0] + 1
        if trivia_start is not None and start <= trivia_end + 1:
            start = min(start, trivia_start)
        trivia_start = None
        _visit(child, child, start, scope, in_class, out, lines, depth)


def _visit(
    node: Node,
    outer: Node,
    start: int,
    scope: str,
    in_class: bool,
    out: list[Symbol],
    lines: list[bytes],
    depth: int,
) -> None:
    """Classify ``node``; ``outer`` supplies the end of the span (it may wrap ``node``)."""
    if depth > _MAX_DEPTH:
        return
    kind = node.type
    end = _end_line(outer)

    def add(name: str, symbol_type: str, first: int = start, last: int = end) -> str:
        full = f"{scope}.{name}" if scope else name
        out.append(Symbol(full, symbol_type, first, last))
        return full

    def recurse(body: Node | None, new_scope: str, members_are_methods: bool) -> None:
        if body is not None:
            _walk(body, new_scope, members_are_methods, out, lines, depth + 1)

    if kind in _TRANSPARENT:
        recurse(node, scope, in_class)
    elif kind in _WRAPPERS:
        for child in node.named_children:
            if child.type not in _LEADING_TRIVIA:
                _visit(child, outer, start, scope, in_class, out, lines, depth + 1)
    elif kind in _CLASS_NODES:
        body = node.child_by_field_name("body")
        name = _text(node.child_by_field_name("name"))
        # C/C++ "struct X y;" is a use of a type, not its definition.
        if name and (body is not None or not kind.endswith("_specifier")):
            recurse(body, add(name, "class"), True)
    elif kind in _FUNCTION_NODES:
        name, owner = _function_name(node)
        if name:
            if owner:
                add(f"{owner}.{name}", "method")
            else:
                add(name, "method" if in_class else "function")
    elif kind == "impl_item":
        owner = _text(node.child_by_field_name("type")).split("<")[0].strip()
        if owner:
            recurse(node.child_by_field_name("body"), add(owner, "class"), True)
    elif kind in _SCOPE_NODES:
        name = _text(node.child_by_field_name("name"))
        new_scope = f"{scope}.{name}" if scope and name else name or scope
        recurse(node.child_by_field_name("body"), new_scope, False)
    elif kind == "type_declaration":  # Go
        specs = [c for c in node.named_children if c.type == "type_spec"]
        for spec in specs:
            value = spec.child_by_field_name("type")
            if value is not None and value.type in ("struct_type", "interface_type"):
                name = _text(spec.child_by_field_name("name"))
                if len(specs) > 1:
                    add(name, "class", spec.start_point[0] + 1, _end_line(spec))
                else:
                    add(name, "class")
    elif kind == "type_definition":  # C: typedef struct {...} Name;
        value = node.child_by_field_name("type")
        if value is not None and value.child_by_field_name("body") is not None:
            name = _text(node.child_by_field_name("declarator"))
            if name:
                add(name, "class")
    elif kind == "declaration":  # C++ "class X {...} x;"
        value = node.child_by_field_name("type")
        if value is not None and value.child_by_field_name("body") is not None:
            _visit(value, outer, start, scope, in_class, out, lines, depth + 1)
    elif kind in ("lexical_declaration", "variable_declaration"):
        for declarator in node.named_children:
            value = declarator.child_by_field_name("value")
            name = _text(declarator.child_by_field_name("name"))
            if value is None or not name:
                continue
            if value.type in _FUNCTION_VALUES:
                add(name, "function")
            elif value.type == "class":
                recurse(value.child_by_field_name("body"), add(name, "class"), True)
    elif kind in ("public_field_definition", "field_definition"):
        value = node.child_by_field_name("value")
        if value is not None and value.type in _FUNCTION_VALUES:
            field = node.child_by_field_name("name") or node.child_by_field_name("property")
            if field is not None:
                add(_text(field), "method")


def _function_name(node: Node) -> tuple[str, str]:
    """Return ``(name, explicit_owner)``; the owner covers Go receivers and C++ ``A::b``."""
    name = node.child_by_field_name("name")
    if name is not None:
        receiver = node.child_by_field_name("receiver")  # Go
        owner = ""
        if receiver is not None:
            found = (n for n in _iter_nodes(receiver) if n.type == "type_identifier")
            owner = _text(next(found, None))
        return _text(name), owner
    # C/C++: follow the declarator chain down to the identifier.
    current = node.child_by_field_name("declarator")
    while current is not None:
        inner = current.child_by_field_name("declarator")
        if inner is None and current.type in ("reference_declarator", "parenthesized_declarator"):
            inner = current.named_children[0] if current.named_children else None
        if inner is None:
            break
        current = inner
    full = _text(current)
    owner, separator, short = full.rpartition("::")
    return (short, owner.replace("::", ".")) if separator else (full, "")


def _iter_nodes(root: Node) -> Iterator[Node]:
    """Pre-order traversal without recursion, so deeply nested sources are safe."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.named_children))


# ------------------------------------------------------------------ imports


def _unquote(value: str) -> str:
    return value.strip().strip("\"'`<>")


def _imports(language: str, node: Node) -> Iterator[tuple[str, str]]:
    """Yield ``(target, relation_type)`` for one syntax node."""
    kind = node.type
    if language == "python":
        if kind == "import_statement":
            for child in node.children_by_field_name("name"):
                yield _text(child.child_by_field_name("name") or child), "import"
        elif kind == "import_from_statement":
            module = _text(node.child_by_field_name("module_name"))
            if module.strip("."):
                yield module, "import"
            else:  # "from . import a, b": the names are the modules
                for child in node.children_by_field_name("name"):
                    yield module + _text(child.child_by_field_name("name") or child), "import"
        elif kind == "future_import_statement":
            yield "__future__", "import"
    elif language in ("javascript", "jsx", "typescript", "tsx"):
        if kind in ("import_statement", "export_statement"):
            source = node.child_by_field_name("source")
            if source is not None:
                relation = "import" if kind == "import_statement" else "re_export"
                yield _unquote(_text(source)), relation
        elif kind == "call_expression":
            callee = _text(node.child_by_field_name("function"))
            arguments = node.child_by_field_name("arguments")
            if callee in ("require", "import") and arguments is not None:
                values = arguments.named_children
                if len(values) == 1 and values[0].type == "string":
                    relation = "require" if callee == "require" else "dynamic_import"
                    yield _unquote(_text(values[0])), relation
    elif language == "java" and kind == "import_declaration":
        text = _text(node).removeprefix("import").strip().rstrip(";").strip()
        yield text.removeprefix("static ").strip(), "import"
    elif language == "go" and kind == "import_spec":
        yield _unquote(_text(node.child_by_field_name("path"))), "import"
    elif language == "rust":
        if kind == "use_declaration":
            yield " ".join(_text(node.child_by_field_name("argument")).split()), "use"
        elif kind == "extern_crate_declaration":
            yield _text(node.child_by_field_name("name")), "import"
        elif kind == "mod_item" and node.child_by_field_name("body") is None:
            yield _text(node.child_by_field_name("name")), "mod"
    elif language in ("c", "cpp") and kind == "preproc_include":
        yield _unquote(_text(node.child_by_field_name("path"))), "include"


def _relationships(path: str, language: str, root: Node) -> list[Relationship]:
    found: dict[Relationship, None] = {}  # ordered de-duplication
    for node in _iter_nodes(root):
        for target, relation in _imports(language, node):
            if target:
                line = node.start_point[0] + 1
                found[Relationship(path, target[:_MAX_TARGET_CHARS], relation, line)] = None
    return list(found)
