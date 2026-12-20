"""Tree-sitter multi-language parser lowering Python, Java, and C++ ASTs into UnifiedIR."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from tree_sitter import Language, Node, Parser
import tree_sitter_python
import tree_sitter_java
import tree_sitter_cpp

from backend.parser.ir import (
    ASTSummary,
    CallIR,
    ConditionIR,
    DivisionOpIR,
    FunctionIR,
    LoopIR,
    MemoryOpIR,
    ParseErrorInfo,
    SupportedLanguage,
    UnifiedIR,
    UnreachableStatementIR,
    VariableIR,
)


INPUT_SOURCES = {
    "input",
    "raw_input",
    "sys.stdin.read",
    "sys.stdin.readline",
    "stdin.readline",
    "os.environ.get",
    "os.getenv",
    "getenv",
    "Scanner.next",
    "Scanner.nextLine",
    "Scanner.nextInt",
    "nextLine",
    "nextInt",
    "readLine",
    "BufferedReader.readLine",
    "scanf",
    "fscanf",
    "sscanf",
    "gets",
    "fgets",
    "getline",
    "cin",
    "request.args.get",
    "request.form.get",
    "request.get_json",
    "request.getParameter",
}

DANGEROUS_SINKS = {
    "eval",
    "exec",
    "os.system",
    "os.popen",
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "pickle.loads",
    "pickle.load",
    "yaml.load",
    "marshal.loads",
    "Runtime.getRuntime",
    "ProcessBuilder",
    "Statement.executeQuery",
    "Statement.execute",
    "executeQuery",
    "system",
    "popen",
    "gets",
    "strcpy",
    "strcat",
    "sprintf",
    "vsprintf",
    "scanf",
    "memcpy",
}

EXIT_CALLS = {"exit", "sys.exit", "os._exit", "abort", "System.exit"}

CONST_TRUE_TOKENS = {"true", "True", "1"}
CONST_FALSE_TOKENS = {"false", "False", "0"}

LANGUAGE_KEYWORDS = {
    "True", "False", "None", "and", "or", "not", "in", "is", "len", "range",
    "true", "false", "null", "nullptr", "NULL", "this", "super", "sizeof",
    "int", "float", "double", "char", "bool", "boolean", "String", "auto", "void",
}


@lru_cache(maxsize=3)
def _get_parser(language: SupportedLanguage) -> Parser:
    if language == "python":
        lang = Language(tree_sitter_python.language())
    elif language == "java":
        lang = Language(tree_sitter_java.language())
    elif language == "cpp":
        lang = Language(tree_sitter_cpp.language())
    else:
        raise ValueError(f"Unsupported language: {language}")
    return Parser(lang)


def _node_text(node: Node | None, source_bytes: bytes) -> str:
    if node is None:
        return ""
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _collect_ast_summary(root: Node, source_bytes: bytes, language: SupportedLanguage) -> ASTSummary:
    node_count = 0
    max_depth = 0
    syntax_error_count = 0
    missing_node_count = 0
    node_type_counts: dict[str, int] = {}
    parse_errors: list[ParseErrorInfo] = []
    unsupported: list[str] = []

    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if depth > max_depth:
            max_depth = depth
        ntype = node.type
        node_type_counts[ntype] = node_type_counts.get(ntype, 0) + 1

        if node.is_missing:
            missing_node_count += 1
            parse_errors.append(
                ParseErrorInfo(
                    line=node.start_point[0] + 1,
                    column=node.start_point[1] + 1,
                    end_line=node.end_point[0] + 1,
                    message=f"Missing expected syntax element: {ntype}",
                    snippet=_node_text(node.parent, source_bytes)[:120],
                )
            )
        elif ntype == "ERROR":
            syntax_error_count += 1
            parse_errors.append(
                ParseErrorInfo(
                    line=node.start_point[0] + 1,
                    column=node.start_point[1] + 1,
                    end_line=node.end_point[0] + 1,
                    message="Syntax error detected by Tree-sitter",
                    snippet=_node_text(node, source_bytes)[:120],
                )
            )

        if language == "python" and ntype == "exec_statement":
            unsupported.append(f"Python 2 exec_statement at line {node.start_point[0] + 1}")
        elif language == "cpp" and ntype == "preproc_function_def":
            unsupported.append(f"Preprocessor macro expansion at line {node.start_point[0] + 1}")

        for child in reversed(node.children):
            stack.append((child, depth + 1))

    return ASTSummary(
        node_count=node_count,
        max_depth=max_depth,
        syntax_error_count=syntax_error_count,
        missing_node_count=missing_node_count,
        node_type_counts=node_type_counts,
        unsupported_constructs=unsupported[:20],
        parse_errors=parse_errors[:25],
    )


def _count_lines(source_code: str, language: SupportedLanguage) -> tuple[int, int, int]:
    lines = source_code.splitlines()
    loc = len(lines)
    comment_lines = 0
    sloc = 0
    in_block_comment = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if language == "python":
            if stripped.startswith("#"):
                comment_lines += 1
                continue
        else:
            if in_block_comment:
                comment_lines += 1
                if "*/" in stripped:
                    in_block_comment = False
                continue
            if stripped.startswith("//"):
                comment_lines += 1
                continue
            if stripped.startswith("/*"):
                comment_lines += 1
                if "*/" not in stripped:
                    in_block_comment = True
                continue
        sloc += 1
    return loc, sloc, comment_lines


def _extract_identifiers(node: Node | None, source_bytes: bytes) -> list[str]:
    if node is None:
        return []
    seen: list[str] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.type == "identifier":
            # Exclude callee name when identifier is the function child of a call
            parent = cur.parent
            is_callee = parent is not None and (
                (parent.type == "call" and parent.child_by_field_name("function") == cur)
                or (parent.type == "call_expression" and parent.child_by_field_name("function") == cur)
                or (parent.type == "method_invocation" and parent.child_by_field_name("name") == cur)
            )
            name = _node_text(cur, source_bytes)
            if not is_callee and name not in LANGUAGE_KEYWORDS and name not in seen:
                seen.append(name)
        for ch in reversed(cur.children):
            stack.append(ch)
    return seen


def _is_const_true(text: str) -> bool:
    cleaned = text.strip().strip("()")
    return cleaned in CONST_TRUE_TOKENS


def _is_const_false(text: str) -> bool:
    cleaned = text.strip().strip("()")
    return cleaned in CONST_FALSE_TOKENS


def _has_float_equality(text: str) -> bool:
    if "==" not in text and "!=" not in text:
        return False
    return bool(re.search(r"(==|!=)\s*\d+\.\d+|\d+\.\d+\s*(==|!=)", text))


def _contains_external_input_call(node: Node | None, source_bytes: bytes, input_vars: set[str]) -> bool:
    if node is None:
        return False
    text = _node_text(node, source_bytes)
    for src in INPUT_SOURCES:
        if src in text:
            return True
    ids = _extract_identifiers(node, source_bytes)
    return any(i in input_vars for i in ids)


def _extract_assigned_vars_in_node(node: Node, source_bytes: bytes, language: SupportedLanguage) -> set[str]:
    """Collect variables modified directly inside a subtree."""
    modified: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        t = cur.type
        if t in ("assignment", "assignment_expression", "augmented_assignment"):
            left = cur.child_by_field_name("left")
            if left is None and cur.children:
                left = cur.children[0]
            if left is not None:
                for ident in _extract_identifiers(left, source_bytes):
                    modified.add(ident)
        elif t == "update_expression":
            for ident in _extract_identifiers(cur, source_bytes):
                modified.add(ident)
        elif t == "pointer_expression" and language == "cpp":
            op = _node_text(cur.children[0], source_bytes) if cur.children else ""
            if op == "&":
                for ident in _extract_identifiers(cur, source_bytes):
                    modified.add(ident)
        elif t in ("for_statement", "for_in_clause") and language == "python":
            left = cur.child_by_field_name("left")
            for ident in _extract_identifiers(left, source_bytes):
                modified.add(ident)
        for ch in cur.children:
            stack.append(ch)
    return modified


def _statement_children(block_node: Node | None) -> list[Node]:
    if block_node is None:
        return []
    if block_node.type in ("block", "compound_statement"):
        return [c for c in block_node.children if c.type not in ("{", "}", "comment")]
    return [c for c in block_node.children if c.type != "comment"]


def _is_terminator(node: Node, source_bytes: bytes) -> bool:
    if node.type in ("return_statement", "break_statement", "continue_statement", "raise_statement", "throw_statement"):
        return True
    txt = _node_text(node, source_bytes).strip()
    return any(txt.startswith(ec + "(") for ec in EXIT_CALLS)


def _analyze_loop_paths(
    body_node: Node | None,
    cond_vars: list[str],
    source_bytes: bytes,
    language: SupportedLanguage,
) -> tuple[set[str], set[str], bool, bool, bool, bool]:
    """Analyze whether condition variables are updated on all reachable paths vs conditionally.

    Returns:
      (all_modified, updated_all_paths, has_break, has_return, has_throw_or_exit, has_reachable_exit)
    """
    if body_node is None:
        return set(), set(), False, False, False, False

    all_modified = _extract_assigned_vars_in_node(body_node, source_bytes, language)

    has_break = False
    has_return = False
    has_throw_or_exit = False
    has_reachable_exit = False

    def walk_exit(node: Node, reachable: bool) -> None:
        nonlocal has_break, has_return, has_throw_or_exit, has_reachable_exit
        t = node.type
        # Do not descend into nested loops for break belonging to inner loop
        if node is not body_node and t in ("for_statement", "while_statement", "do_statement", "enhanced_for_statement", "for_range_loop"):
            return
        if t == "break_statement":
            has_break = True
            if reachable:
                has_reachable_exit = True
            return
        if t == "return_statement":
            has_return = True
            if reachable:
                has_reachable_exit = True
            return
        if t in ("raise_statement", "throw_statement"):
            has_throw_or_exit = True
            if reachable:
                has_reachable_exit = True
            return
        if t in ("call", "call_expression", "method_invocation"):
            txt = _node_text(node, source_bytes)
            if any(ec in txt for ec in EXIT_CALLS):
                has_throw_or_exit = True
                if reachable:
                    has_reachable_exit = True
                return
        if t == "if_statement":
            cond_n = node.child_by_field_name("condition")
            cond_txt = _node_text(cond_n, source_bytes)
            branch_reachable = reachable and not _is_const_false(cond_txt)
            for ch in node.children:
                if ch != cond_n:
                    walk_exit(ch, branch_reachable)
            return
        for ch in node.children:
            walk_exit(ch, reachable)

    walk_exit(body_node, True)

    def guaranteed_updates(block: Node | None) -> set[str]:
        """Compute variables guaranteed to be updated along every normal path of `block`."""
        stmts = _statement_children(block)
        updated: set[str] = set()
        for stmt in stmts:
            st = stmt.type
            if st in ("assignment", "assignment_expression", "augmented_assignment", "update_expression", "expression_statement"):
                # Unwrap expression_statement
                inner = stmt.children[0] if (st == "expression_statement" and stmt.children) else stmt
                if inner.type in ("assignment", "assignment_expression", "augmented_assignment", "update_expression"):
                    updated |= _extract_assigned_vars_in_node(inner, source_bytes, language)
            elif st == "if_statement":
                # Only guaranteed if ALL branches (including else) update the variable!
                branches: list[Node] = []
                consequence = stmt.child_by_field_name("consequence")
                if consequence is not None:
                    branches.append(consequence)
                alt = stmt.child_by_field_name("alternative")
                has_else = False
                if alt is not None:
                    has_else = True
                    branches.append(alt)
                else:
                    # Python elif/else children
                    for ch in stmt.children:
                        if ch.type == "else_clause":
                            has_else = True
                            branches.append(ch)
                        elif ch.type == "elif_clause":
                            branches.append(ch)
                if has_else and branches:
                    common: set[str] | None = None
                    for br in branches:
                        br_upd = guaranteed_updates(br)
                        common = br_upd if common is None else (common & br_upd)
                    if common:
                        updated |= common
        return updated

    updated_all_paths = guaranteed_updates(body_node)
    return all_modified, updated_all_paths, has_break, has_return, has_throw_or_exit, has_reachable_exit


def _detect_step_direction_mismatch(cond_text: str, body_text: str, update_text: str = "") -> bool:
    """Detect heuristic step direction mismatch like `i < n` with `i--` or `i -= 1`."""
    combined_upd = f"{update_text}\n{body_text}"
    m_lt = re.search(r"\b([a-zA-Z_]\w*)\s*(<|<=)\s*[\w.]+", cond_text)
    if m_lt:
        var = m_lt.group(1)
        if re.search(rf"\b{re.escape(var)}\s*(--|-=\s*\d+)", combined_upd) and not re.search(rf"\b{re.escape(var)}\s*(\+\+|\+=\s*\d+)", combined_upd):
            return True
    m_gt = re.search(r"\b([a-zA-Z_]\w*)\s*(>|>=)\s*[\w.]+", cond_text)
    if m_gt:
        var = m_gt.group(1)
        if re.search(rf"\b{re.escape(var)}\s*(\+\+|\+=\s*\d+)", combined_upd) and not re.search(rf"\b{re.escape(var)}\s*(--|-=\s*\d+)", combined_upd):
            return True
    return False


def parse_to_unified_ir(
    source_code: str,
    language: SupportedLanguage,
    filename: str = "snippet",
) -> UnifiedIR:
    """Parse source code with Tree-sitter and emit a language-agnostic UnifiedIR."""
    source_bytes = source_code.encode("utf-8", errors="replace")
    parser = _get_parser(language)
    tree = parser.parse(source_bytes)
    root = tree.root_node

    ast_summary = _collect_ast_summary(root, source_bytes, language)
    loc, sloc, comment_lines = _count_lines(source_code, language)

    imports: list[str] = []
    string_literals: list[tuple[int, str]] = []
    sql_like_concat_lines: list[tuple[int, str]] = []
    functions: list[FunctionIR] = []

    global_loops: list[LoopIR] = []
    global_conditionals: list[ConditionIR] = []
    global_calls: list[CallIR] = []
    global_variables: list[VariableIR] = []
    global_divisions: list[DivisionOpIR] = []
    global_memory_ops: list[MemoryOpIR] = []
    global_unreachable: list[UnreachableStatementIR] = []

    def is_function_node(n: Node) -> bool:
        if language == "python":
            return n.type == "function_definition"
        if language == "java":
            return n.type in ("method_declaration", "constructor_declaration")
        return n.type == "function_definition"

    def get_function_name(n: Node) -> str:
        if language == "python" or language == "java":
            name_node = n.child_by_field_name("name")
            return _node_text(name_node, source_bytes) or "<anonymous>"
        # C++ function_definition -> declarator
        decl = n.child_by_field_name("declarator")
        while decl is not None:
            if decl.type in ("identifier", "field_identifier", "destructor_name"):
                return _node_text(decl, source_bytes)
            inner = decl.child_by_field_name("declarator")
            if inner is not None:
                decl = inner
            elif decl.children:
                # fallback search
                found = None
                for ch in decl.children:
                    if ch.type in ("identifier", "field_identifier"):
                        found = ch
                        break
                if found:
                    return _node_text(found, source_bytes)
                break
            else:
                break
        return "<anonymous>"

    def get_function_params(n: Node) -> list[str]:
        params: list[str] = []
        if language == "python":
            pnode = n.child_by_field_name("parameters")
            if pnode:
                for ch in pnode.children:
                    if ch.type == "identifier":
                        params.append(_node_text(ch, source_bytes))
                    elif ch.type in ("typed_parameter", "default_parameter", "typed_default_parameter"):
                        for sub in ch.children:
                            if sub.type == "identifier":
                                params.append(_node_text(sub, source_bytes))
                                break
        elif language == "java":
            pnode = n.child_by_field_name("parameters")
            if pnode:
                for ch in pnode.children:
                    if ch.type in ("formal_parameter", "spread_parameter"):
                        nm = ch.child_by_field_name("name")
                        if nm:
                            params.append(_node_text(nm, source_bytes))
        elif language == "cpp":
            decl = n.child_by_field_name("declarator")
            if decl:
                for ch in decl.children:
                    if ch.type == "parameter_list":
                        for p in ch.children:
                            if p.type == "parameter_declaration":
                                ids = _extract_identifiers(p, source_bytes)
                                if ids:
                                    params.append(ids[-1])
        return params

    def analyze_scope(
        scope_node: Node,
        scope_name: str,
        params: list[str],
        skip_nested_functions: bool = True,
    ) -> dict[str, Any]:
        loops: list[LoopIR] = []
        conditionals: list[ConditionIR] = []
        calls: list[CallIR] = []
        divisions: list[DivisionOpIR] = []
        memory_ops: list[MemoryOpIR] = []
        unreachable: list[UnreachableStatementIR] = []
        var_map: dict[str, VariableIR] = {}
        input_vars: set[str] = set()

        for p in params:
            var_map[p] = VariableIR(
                name=p,
                line=scope_node.start_point[0] + 1,
                scope=scope_name,
                is_parameter=True,
                is_initialized=True,
                comes_from_external_input=True,
            )
            input_vars.add(p)

        cyclomatic = 1
        cognitive = 0
        max_loop_depth = 0
        max_nesting_depth = 0
        returns_count = 0
        has_base_case_return = False
        recursive_calls = 0

        def ensure_var(name: str, line: int, initialized: bool = True, decl_type: str | None = None) -> VariableIR:
            if name not in var_map:
                var_map[name] = VariableIR(
                    name=name,
                    line=line,
                    scope=scope_name,
                    is_initialized=initialized,
                    declared_type=decl_type,
                )
            return var_map[name]

        def walk(node: Node, loop_depth: int, nest_depth: int, inside_cond: bool) -> None:
            nonlocal cyclomatic, cognitive, max_loop_depth, max_nesting_depth, returns_count, has_base_case_return, recursive_calls

            if node is not scope_node and skip_nested_functions and is_function_node(node):
                return

            t = node.type
            line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1

            # Track imports
            if t in ("import_statement", "import_from_statement", "import_declaration", "preproc_include"):
                imports.append(_node_text(node, source_bytes).strip())

            # Track string literals & SQL concatenation patterns
            if t in ("string", "string_literal"):
                txt = _node_text(node, source_bytes)
                string_literals.append((line, txt[:160]))
                if re.search(r"\b(SELECT|INSERT|UPDATE|DELETE|DROP)\b", txt, re.IGNORECASE):
                    parent_txt = _node_text(node.parent, source_bytes) if node.parent else txt
                    if "+" in parent_txt or "f\"" in txt or "f'" in txt or ".format(" in parent_txt or "%" in parent_txt:
                        sql_like_concat_lines.append((line, parent_txt[:180]))

            # Detect unreachable statements within blocks
            if t in ("block", "compound_statement", "module", "program"):
                stmts = _statement_children(node)
                terminated_by: str | None = None
                for stmt in stmts:
                    if terminated_by is not None:
                        unreachable.append(
                            UnreachableStatementIR(
                                line=stmt.start_point[0] + 1,
                                end_line=stmt.end_point[0] + 1,
                                reason=f"Statement follows unconditional {terminated_by}",
                                snippet=_node_text(stmt, source_bytes)[:120],
                            )
                        )
                        continue
                    if _is_terminator(stmt, source_bytes):
                        terminated_by = stmt.type.replace("_statement", "")

            # Track return statements
            if t == "return_statement":
                returns_count += 1
                if inside_cond:
                    has_base_case_return = True

            # Track variable declarations (Java/C++)
            if language == "java" and t == "local_variable_declaration":
                type_node = node.child_by_field_name("type")
                dtype = _node_text(type_node, source_bytes) if type_node else None
                for ch in node.children:
                    if ch.type == "variable_declarator":
                        nm_node = ch.child_by_field_name("name")
                        val_node = ch.child_by_field_name("value")
                        if nm_node:
                            vname = _node_text(nm_node, source_bytes)
                            v = ensure_var(vname, line, initialized=(val_node is not None), decl_type=dtype)
                            if val_node is not None:
                                v.assigned_lines.append(line)
                                v.is_initialized = True
                                if _contains_external_input_call(val_node, source_bytes, input_vars):
                                    v.comes_from_external_input = True
                                    input_vars.add(vname)
                            else:
                                v.is_initialized = False

            elif language == "cpp" and t == "declaration":
                type_node = node.child_by_field_name("type")
                dtype = _node_text(type_node, source_bytes) if type_node else None
                for ch in node.children:
                    if ch.type == "init_declarator":
                        decl_n = ch.child_by_field_name("declarator")
                        val_n = ch.child_by_field_name("value")
                        ids = _extract_identifiers(decl_n, source_bytes)
                        if ids:
                            vname = ids[-1]
                            v = ensure_var(vname, line, initialized=(val_n is not None), decl_type=dtype)
                            if val_n is not None:
                                v.assigned_lines.append(line)
                                v.is_initialized = True
                                if _contains_external_input_call(val_n, source_bytes, input_vars):
                                    v.comes_from_external_input = True
                                    input_vars.add(vname)
                    elif ch.type in ("identifier", "pointer_declarator"):
                        ids = _extract_identifiers(ch, source_bytes)
                        if ids:
                            vname = ids[-1]
                            # Ignore array declarations like `char buf[64];` from uninitialized check? Wait - in C++ `int x;` is uninit
                            v = ensure_var(vname, line, initialized=False, decl_type=dtype)
                            v.is_initialized = False

            # Track assignments
            if t in ("assignment", "assignment_expression", "augmented_assignment"):
                left = node.child_by_field_name("left")
                right = node.child_by_field_name("right")
                if left is None and len(node.children) >= 3:
                    left, right = node.children[0], node.children[-1]
                for vname in _extract_identifiers(left, source_bytes):
                    v = ensure_var(vname, line, initialized=True)
                    v.assigned_lines.append(line)
                    v.is_initialized = True
                    if _contains_external_input_call(right, source_bytes, input_vars):
                        v.comes_from_external_input = True
                        input_vars.add(vname)

            # Track reads of uninitialized variables
            if t == "identifier":
                vname = _node_text(node, source_bytes)
                if vname in var_map:
                    v = var_map[vname]
                    parent = node.parent
                    is_lhs = parent is not None and (
                        (parent.type in ("assignment", "assignment_expression") and parent.child_by_field_name("left") == node)
                        or (parent.type in ("variable_declarator", "init_declarator") and parent.children and parent.children[0] == node)
                    )
                    if not is_lhs and line not in v.assigned_lines:
                        v.read_lines.append(line)
                        if not v.is_initialized and not v.assigned_lines:
                            v.used_before_init = True

            # Track divisions
            if t in ("binary_operator", "binary_expression"):
                op = ""
                for ch in node.children:
                    ch_txt = _node_text(ch, source_bytes)
                    if ch_txt in ("/", "//", "%"):
                        op = ch_txt
                        break
                if op:
                    right = node.child_by_field_name("right") or (node.children[-1] if node.children else None)
                    div_txt = _node_text(right, source_bytes).strip()
                    div_vars = _extract_identifiers(right, source_bytes)
                    is_lit_zero = div_txt in ("0", "0.0", "0L", "0.0f")
                    is_unguarded = any(dv in input_vars for dv in div_vars)
                    divisions.append(
                        DivisionOpIR(
                            line=line,
                            operator=op,
                            divisor_text=div_txt,
                            divisor_vars=div_vars,
                            is_literal_zero=is_lit_zero,
                            is_unguarded_variable=is_unguarded,
                            snippet=_node_text(node, source_bytes)[:120],
                        )
                    )

            # Track C++ memory operations
            if language == "cpp":
                if t == "new_expression":
                    txt = _node_text(node, source_bytes)
                    op_type = "new_array" if "[" in txt else "new"
                    parent_var = ""
                    if node.parent and node.parent.type in ("init_declarator", "assignment_expression"):
                        ids = _extract_identifiers(node.parent.children[0], source_bytes)
                        parent_var = ids[-1] if ids else ""
                    memory_ops.append(MemoryOpIR(op_type=op_type, line=line, variable=parent_var, snippet=txt[:120]))
                elif t == "delete_expression":
                    txt = _node_text(node, source_bytes)
                    op_type = "delete_array" if "delete[]" in txt.replace(" ", "") else "delete"
                    ids = _extract_identifiers(node, source_bytes)
                    memory_ops.append(MemoryOpIR(op_type=op_type, line=line, variable=ids[-1] if ids else "", snippet=txt[:120]))
                elif t == "return_statement":
                    # Check returning address of local stack variable `&local`
                    txt = _node_text(node, source_bytes)
                    m_addr = re.search(r"return\s*&\s*([a-zA-Z_]\w*)", txt)
                    if m_addr and m_addr.group(1) in var_map and not var_map[m_addr.group(1)].is_parameter:
                        memory_ops.append(
                            MemoryOpIR(op_type="raw_pointer_return", line=line, variable=m_addr.group(1), snippet=txt[:120])
                        )

            # Track calls
            if t in ("call", "call_expression", "method_invocation", "object_creation_expression"):
                if t == "method_invocation":
                    name_n = node.child_by_field_name("name")
                    obj_n = node.child_by_field_name("object")
                    callee = _node_text(name_n, source_bytes)
                    qname = f"{_node_text(obj_n, source_bytes)}.{callee}" if obj_n else callee
                    args_n = node.child_by_field_name("arguments")
                elif t == "object_creation_expression":
                    type_n = node.child_by_field_name("type")
                    callee = _node_text(type_n, source_bytes)
                    qname = callee
                    args_n = node.child_by_field_name("arguments")
                else:
                    fn_n = node.child_by_field_name("function")
                    qname = _node_text(fn_n, source_bytes)
                    callee = qname.split(".")[-1].split("::")[-1]
                    args_n = node.child_by_field_name("arguments")

                args_list: list[str] = []
                if args_n:
                    for ch in args_n.children:
                        if ch.type not in ("(", ")", ","):
                            args_list.append(_node_text(ch, source_bytes)[:80])

                is_rec = callee == scope_name and scope_name != "<module>"
                if is_rec:
                    recursive_calls += 1

                is_in = callee in INPUT_SOURCES or qname in INPUT_SOURCES
                is_sink = callee in DANGEROUS_SINKS or qname in DANGEROUS_SINKS

                calls.append(
                    CallIR(
                        callee=callee,
                        qualified_name=qname,
                        line=line,
                        end_line=end_line,
                        args_count=len(args_list),
                        args_text=args_list,
                        is_recursive=is_rec,
                        is_input_source=is_in,
                        is_dangerous_sink=is_sink,
                        in_loop=(loop_depth > 0),
                        snippet=_node_text(node, source_bytes)[:140],
                    )
                )

                if language == "cpp" and callee in ("malloc", "calloc", "realloc", "free"):
                    var_name = ""
                    if callee == "free" and args_list:
                        var_name = args_list[0].strip()
                    elif node.parent and node.parent.type in ("init_declarator", "assignment_expression"):
                        ids = _extract_identifiers(node.parent.children[0], source_bytes)
                        var_name = ids[-1] if ids else ""
                    memory_ops.append(
                        MemoryOpIR(op_type=callee, line=line, variable=var_name, snippet=_node_text(node, source_bytes)[:120])
                    )
                if language == "cpp" and callee in ("strcpy", "strcat", "sprintf", "gets", "memcpy"):
                    memory_ops.append(
                        MemoryOpIR(op_type="unsafe_buffer_copy", line=line, variable=callee, snippet=_node_text(node, source_bytes)[:120])
                    )
                if language == "cpp" and callee == "printf" and len(args_list) == 1:
                    # Non-literal single-arg printf(user_str) format string risk
                    arg0 = args_list[0].strip()
                    if not (arg0.startswith('"') and arg0.endswith('"')):
                        memory_ops.append(
                            MemoryOpIR(op_type="format_string", line=line, variable=arg0, snippet=_node_text(node, source_bytes)[:120])
                        )

            # Track conditionals
            if t in ("if_statement", "elif_clause", "conditional_expression", "ternary_expression", "switch_statement", "switch_expression"):
                cyclomatic += 1
                new_nest = nest_depth + 1
                if new_nest > max_nesting_depth:
                    max_nesting_depth = new_nest
                cognitive += 1 + nest_depth
                cond_node = node.child_by_field_name("condition")
                cond_txt = _node_text(cond_node, source_bytes) if cond_node else _node_text(node, source_bytes)[:80]
                cond_vars = _extract_identifiers(cond_node, source_bytes) if cond_node else []
                const_false = _is_const_false(cond_txt)
                if const_false:
                    conseq = node.child_by_field_name("consequence")
                    if conseq is not None:
                        unreachable.append(
                            UnreachableStatementIR(
                                line=conseq.start_point[0] + 1,
                                end_line=conseq.end_point[0] + 1,
                                reason="Branch condition evaluates to constant false",
                                snippet=_node_text(conseq, source_bytes)[:120],
                            )
                        )
                conditionals.append(
                    ConditionIR(
                        text=cond_txt[:120],
                        line=line,
                        kind=t.replace("_statement", "").replace("_clause", ""),
                        nesting_depth=new_nest,
                        variables_read=cond_vars,
                        has_external_input=_contains_external_input_call(cond_node, source_bytes, input_vars),
                        is_constant_true=_is_const_true(cond_txt),
                        is_constant_false=const_false,
                        has_float_equality=_has_float_equality(cond_txt),
                    )
                )

                for ch in node.children:
                    walk(ch, loop_depth, new_nest, True)
                return

            # Track loops
            if t in (
                "for_statement",
                "while_statement",
                "do_statement",
                "enhanced_for_statement",
                "for_range_loop",
                "list_comprehension",
                "dictionary_comprehension",
                "set_comprehension",
            ):
                cyclomatic += 1
                new_loop_depth = loop_depth + 1
                new_nest = nest_depth + 1
                if new_loop_depth > max_loop_depth:
                    max_loop_depth = new_loop_depth
                if new_nest > max_nesting_depth:
                    max_nesting_depth = new_nest
                cognitive += 1 + nest_depth

                loop_type = t.replace("_statement", "").replace("_loop", "")
                cond_node = node.child_by_field_name("condition")
                body_node = node.child_by_field_name("body")
                update_node = node.child_by_field_name("update")

                # Python `for x in ...` or Java/C++ range-for has bounded iterator unless custom generator
                if t in ("enhanced_for_statement", "for_range_loop") or (language == "python" and t == "for_statement"):
                    iter_node = node.child_by_field_name("right") or node.child_by_field_name("value")
                    cond_txt = _node_text(iter_node, source_bytes)
                    cond_vars = _extract_identifiers(node.child_by_field_name("left"), source_bytes)
                    has_update_expr = True
                elif t in ("list_comprehension", "dictionary_comprehension", "set_comprehension"):
                    cond_txt = _node_text(node, source_bytes)[:100]
                    cond_vars = []
                    has_update_expr = True
                else:
                    cond_txt = _node_text(cond_node, source_bytes)
                    cond_vars = _extract_identifiers(cond_node, source_bytes)
                    has_update_expr = update_node is not None and bool(_node_text(update_node, source_bytes).strip())

                # Empty condition in C++/Java `for (;;)` is constant true
                is_const_true = (
                    _is_const_true(cond_txt)
                    or (t == "for_statement" and language in ("java", "cpp") and cond_node is None)
                )
                is_const_false = _is_const_false(cond_txt)

                all_mod, upd_all_paths, has_brk, has_ret, has_throw_exit, has_reach_exit = _analyze_loop_paths(
                    body_node, cond_vars, source_bytes, language
                )
                if update_node is not None:
                    upd_vars = _extract_identifiers(update_node, source_bytes)
                    all_mod |= set(upd_vars)
                    upd_all_paths |= set(upd_vars)

                cond_only_vars = [v for v in cond_vars if v in all_mod and v not in upd_all_paths]
                upd_all_list = [v for v in cond_vars if v in upd_all_paths]

                body_text = _node_text(body_node, source_bytes)
                update_text = _node_text(update_node, source_bytes)
                step_mismatch = _detect_step_direction_mismatch(cond_txt, body_text, update_text)
                float_eq = _has_float_equality(cond_txt)
                input_dep = _contains_external_input_call(cond_node, source_bytes, input_vars) or any(
                    v in input_vars for v in cond_vars
                )

                # Collect calls inside loop body
                calls_in_body: list[str] = []
                if body_node is not None:
                    bstack = [body_node]
                    while bstack:
                        bn = bstack.pop()
                        if bn.type in ("call", "call_expression", "method_invocation"):
                            calls_in_body.append(_node_text(bn.child_by_field_name("function") or bn.child_by_field_name("name"), source_bytes))
                        for ch in bn.children:
                            bstack.append(ch)

                if is_const_false and body_node is not None:
                    unreachable.append(
                        UnreachableStatementIR(
                            line=body_node.start_point[0] + 1,
                            end_line=body_node.end_point[0] + 1,
                            reason="Loop condition evaluates to constant false",
                            snippet=body_text[:120],
                        )
                    )

                loops.append(
                    LoopIR(
                        loop_type=loop_type,
                        line=line,
                        end_line=end_line,
                        body_loc=max(1, end_line - line),
                        nesting_depth=new_loop_depth,
                        condition_text=cond_txt[:120],
                        condition_vars=cond_vars,
                        modified_vars_in_body=sorted(all_mod),
                        vars_updated_on_all_paths=upd_all_list,
                        vars_updated_only_conditionally=cond_only_vars,
                        has_break=has_brk,
                        has_return=has_ret,
                        has_throw_or_exit=has_throw_exit,
                        has_reachable_exit=has_reach_exit,
                        is_constant_true_condition=is_const_true,
                        is_constant_false_condition=is_const_false,
                        input_dependent=input_dep,
                        step_direction_mismatch=step_mismatch,
                        float_equality_condition=float_eq,
                        has_update_expression=has_update_expr,
                        calls_in_loop=calls_in_body[:20],
                        snippet=_node_text(node, source_bytes)[:180],
                    )
                )

                for ch in node.children:
                    walk(ch, new_loop_depth, new_nest, inside_cond)
                return

            for ch in node.children:
                walk(ch, loop_depth, nest_depth, inside_cond)

        walk(scope_node, 0, 0, False)

        return {
            "loops": loops,
            "conditionals": conditionals,
            "calls": calls,
            "variables": list(var_map.values()),
            "divisions": divisions,
            "memory_ops": memory_ops,
            "unreachable": unreachable,
            "cyclomatic": cyclomatic,
            "cognitive": cognitive,
            "max_loop_depth": max_loop_depth,
            "max_nesting_depth": max_nesting_depth,
            "returns_count": returns_count,
            "has_base_case_return": has_base_case_return,
            "recursive_calls": recursive_calls,
        }

    # Find all functions/methods across the file
    fn_nodes: list[Node] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        if is_function_node(cur):
            fn_nodes.append(cur)
        for ch in reversed(cur.children):
            stack.append(ch)

    for fn_node in fn_nodes:
        fname = get_function_name(fn_node)
        params = get_function_params(fn_node)
        sline = fn_node.start_point[0] + 1
        eline = fn_node.end_point[0] + 1
        data = analyze_scope(fn_node, fname, params, skip_nested_functions=True)
        functions.append(
            FunctionIR(
                name=fname,
                start_line=sline,
                end_line=eline,
                loc=max(1, eline - sline + 1),
                parameters=params,
                variables=data["variables"],
                loops=data["loops"],
                conditionals=data["conditionals"],
                calls=data["calls"],
                divisions=data["divisions"],
                memory_ops=data["memory_ops"],
                unreachable_statements=data["unreachable"],
                cyclomatic_complexity=data["cyclomatic"],
                cognitive_complexity=data["cognitive"],
                max_loop_depth=data["max_loop_depth"],
                max_nesting_depth=data["max_nesting_depth"],
                has_direct_recursion=(data["recursive_calls"] > 0),
                recursive_call_count=data["recursive_calls"],
                has_base_case_return=data["has_base_case_return"],
                returns_count=data["returns_count"],
            )
        )

    # Also analyze top-level / module-level statements outside functions
    gdata = analyze_scope(root, "<module>", [], skip_nested_functions=True)
    global_loops = gdata["loops"]
    global_conditionals = gdata["conditionals"]
    global_calls = gdata["calls"]
    global_variables = gdata["variables"]
    global_divisions = gdata["divisions"]
    global_memory_ops = gdata["memory_ops"]
    global_unreachable = gdata["unreachable"]

    return UnifiedIR(
        filename=filename,
        language=language,
        source_code=source_code,
        loc=loc,
        sloc=sloc,
        comment_lines=comment_lines,
        imports=imports[:30],
        functions=functions,
        global_loops=global_loops,
        global_conditionals=global_conditionals,
        global_calls=global_calls,
        global_variables=global_variables,
        global_divisions=global_divisions,
        global_memory_ops=global_memory_ops,
        global_unreachable=global_unreachable,
        ast_summary=ast_summary,
        string_literals=string_literals[:50],
        sql_like_concat_lines=sql_like_concat_lines[:20],
    )
