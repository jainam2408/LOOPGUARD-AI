"""Custom AST/CFG/Data-flow static analysis rules for Python, Java, and C++.

Every finding explicitly distinguishes:
  - 'confirmed_rule_violation': deterministic syntactic or single-path violation
  - 'suspicious_pattern': heuristic / path-sensitive warning (never claimed as mathematical proof)
"""

from __future__ import annotations

import re
from typing import Literal
from pydantic import BaseModel, Field

from backend.parser.ir import FunctionIR, LoopIR, MemoryOpIR, UnifiedIR


FindingCertainty = Literal["confirmed_rule_violation", "suspicious_pattern"]
SeverityLevel = Literal["critical", "high", "medium", "low", "info"]


class StaticFinding(BaseModel):
    rule_id: str
    title: str
    category: str
    severity: SeverityLevel
    certainty: FindingCertainty
    cwe_id: str | None = None
    line: int
    end_line: int
    function_name: str = "<module>"
    description: str
    evidence: str
    recommendation: str
    epistemic_note: str = ""


def _severity_rank(sev: SeverityLevel) -> int:
    return {"critical": 5, "high": 4, "medium": 3, "low": 2, "info": 1}[sev]


def _analyze_loops(loops: list[LoopIR], fn_name: str, source_lines: list[str]) -> list[StaticFinding]:
    findings: list[StaticFinding] = []

    for lp in loops:
        snippet = lp.snippet or (source_lines[lp.line - 1].strip() if 0 < lp.line <= len(source_lines) else "")

        # 1. Constant-true loop without reachable break/return/throw/exit
        if lp.is_constant_true_condition and not lp.has_reachable_exit:
            findings.append(
                StaticFinding(
                    rule_id="LOOP-001",
                    title="Potential Infinite Loop (Unconditional Loop Without Reachable Exit)",
                    category="infinite_loop",
                    severity="critical",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-835",
                    line=lp.line,
                    end_line=lp.end_line,
                    function_name=fn_name,
                    description=(
                        f"{lp.loop_type} loop at line {lp.line} has a constant-true condition "
                        f"('{lp.condition_text or 'empty condition'}') and no reachable break, return, or exception exit in the loop body."
                    ),
                    evidence=snippet,
                    recommendation="Add a deterministic termination condition or reachable break/return path with a bounded iteration guard.",
                    epistemic_note="Heuristic static check: loop could still exit via an uncaught exception in a called function or external signal.",
                )
            )
        # 2. Condition variables never modified inside loop body (for while/do-while)
        elif (
            lp.loop_type in ("while", "do")
            and lp.condition_vars
            and not any(v in lp.modified_vars_in_body for v in lp.condition_vars)
            and not lp.has_reachable_exit
        ):
            findings.append(
                StaticFinding(
                    rule_id="LOOP-002",
                    title="Loop Condition Variables Never Modified in Body",
                    category="infinite_loop",
                    severity="high",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-835",
                    line=lp.line,
                    end_line=lp.end_line,
                    function_name=fn_name,
                    description=(
                        f"Loop condition '{lp.condition_text}' depends on {lp.condition_vars}, "
                        "none of which appear to be modified inside the loop body, and no reachable break/return was found."
                    ),
                    evidence=snippet,
                    recommendation="Ensure loop control variables are updated inside the loop body or add an explicit exit condition.",
                    epistemic_note="Heuristic check: variables could be mutated indirectly via aliases, object methods, or global state.",
                )
            )
        # 3. Condition variables updated only conditionally (not along all reachable paths)
        elif (
            lp.loop_type in ("while", "do")
            and lp.vars_updated_only_conditionally
            and not lp.vars_updated_on_all_paths
            and not lp.has_reachable_exit
        ):
            findings.append(
                StaticFinding(
                    rule_id="LOOP-003",
                    title="Loop Control Variable Updated Only on Conditional Path",
                    category="infinite_loop",
                    severity="high",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-835",
                    line=lp.line,
                    end_line=lp.end_line,
                    function_name=fn_name,
                    description=(
                        f"Condition variable(s) {lp.vars_updated_only_conditionally} are updated inside a conditional branch "
                        "without a guaranteed update along all reachable loop paths, risking non-termination if the branch is skipped."
                    ),
                    evidence=snippet,
                    recommendation="Move the loop variable update outside the conditional branch or guarantee progress in every branch (including else).",
                    epistemic_note="Path-sensitive heuristic: actual reachability depends on runtime branch predicates.",
                )
            )

        # 4. Step direction mismatch
        if lp.step_direction_mismatch:
            findings.append(
                StaticFinding(
                    rule_id="LOOP-004",
                    title="Loop Step Direction Diverges From Termination Bound",
                    category="infinite_loop",
                    severity="high",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-835",
                    line=lp.line,
                    end_line=lp.end_line,
                    function_name=fn_name,
                    description=f"Loop condition '{lp.condition_text}' moves away from its bound (e.g. incrementing when testing '>' or decrementing when testing '<').",
                    evidence=snippet,
                    recommendation="Verify loop increment/decrement direction matches the termination inequality.",
                    epistemic_note="Heuristic pattern match on condition inequality and step operator.",
                )
            )

        # 5. Floating-point equality in loop condition
        if lp.float_equality_condition:
            findings.append(
                StaticFinding(
                    rule_id="LOOP-005",
                    title="Floating-Point Equality Used as Loop Termination Condition",
                    category="infinite_loop",
                    severity="medium",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-835",
                    line=lp.line,
                    end_line=lp.end_line,
                    function_name=fn_name,
                    description=f"Loop condition '{lp.condition_text}' uses exact floating-point equality/inequality, which may never match due to IEEE-754 rounding.",
                    evidence=snippet,
                    recommendation="Use an inequality (<, <=, >, >=) or an epsilon tolerance (abs(a - b) > eps).",
                )
            )

        # 6. External input-dependent loop condition
        if lp.input_dependent and lp.loop_type in ("while", "do", "for"):
            findings.append(
                StaticFinding(
                    rule_id="LOOP-006",
                    title="Loop Bound Controlled by Unvalidated External Input",
                    category="resource_exhaustion",
                    severity="medium",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-606",
                    line=lp.line,
                    end_line=lp.end_line,
                    function_name=fn_name,
                    description=f"Loop condition '{lp.condition_text}' depends on external input or unvalidated parameter, which can cause excessive iterations or DoS.",
                    evidence=snippet,
                    recommendation="Enforce explicit upper bounds / maximum iteration caps on input-controlled loops.",
                )
            )

        # 7. Excessive nested loops
        if lp.nesting_depth >= 3:
            findings.append(
                StaticFinding(
                    rule_id="PERF-001",
                    title=f"Excessive Loop Nesting Depth ({lp.nesting_depth})",
                    category="nested_loops",
                    severity="high" if lp.nesting_depth >= 4 else "medium",
                    certainty="confirmed_rule_violation",
                    cwe_id="CWE-407",
                    line=lp.line,
                    end_line=lp.end_line,
                    function_name=fn_name,
                    description=f"Loop at line {lp.line} is nested {lp.nesting_depth} levels deep, indicating O(n^{lp.nesting_depth}) or worse time scaling.",
                    evidence=snippet,
                    recommendation="Refactor inner lookups using hash maps/sets, precomputation, sorting+two-pointers, or early pruning.",
                )
            )

    return findings


def _analyze_cpp_memory(mem_ops: list[MemoryOpIR], fn_name: str) -> list[StaticFinding]:
    findings: list[StaticFinding] = []
    allocs: dict[str, list[MemoryOpIR]] = {}
    frees: dict[str, list[MemoryOpIR]] = {}

    for op in mem_ops:
        if op.op_type in ("new", "new_array", "malloc", "calloc", "realloc"):
            if op.variable:
                allocs.setdefault(op.variable, []).append(op)
        elif op.op_type in ("delete", "delete_array", "free"):
            if op.variable:
                frees.setdefault(op.variable, []).append(op)
        elif op.op_type == "raw_pointer_return":
            findings.append(
                StaticFinding(
                    rule_id="MEM-004",
                    title="Returning Pointer to Local Stack Variable",
                    category="memory_safety",
                    severity="critical",
                    certainty="confirmed_rule_violation",
                    cwe_id="CWE-562",
                    line=op.line,
                    end_line=op.line,
                    function_name=fn_name,
                    description=f"Function returns address of local variable '{op.variable}', creating a dangling pointer after stack frame unwind.",
                    evidence=op.snippet,
                    recommendation="Return by value, use std::unique_ptr/std::shared_ptr, or allocate output in caller scope.",
                )
            )
        elif op.op_type == "unsafe_buffer_copy":
            findings.append(
                StaticFinding(
                    rule_id="MEM-005",
                    title=f"Unsafe Unbounded Buffer Operation ({op.variable})",
                    category="buffer_overflow",
                    severity="critical",
                    certainty="confirmed_rule_violation",
                    cwe_id="CWE-120",
                    line=op.line,
                    end_line=op.line,
                    function_name=fn_name,
                    description=f"Call to '{op.variable}' performs unbounded memory/string writes without destination buffer length enforcement.",
                    evidence=op.snippet,
                    recommendation="Replace with bounded alternatives (std::string, snprintf, strncpy_s, fgets) and validate buffer lengths.",
                )
            )
        elif op.op_type == "format_string":
            findings.append(
                StaticFinding(
                    rule_id="SEC-FMT-001",
                    title="Potential Uncontrolled Format String in printf",
                    category="security_vulnerability",
                    severity="high",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-134",
                    line=op.line,
                    end_line=op.line,
                    function_name=fn_name,
                    description=f"printf() called with non-literal format argument '{op.variable}'.",
                    evidence=op.snippet,
                    recommendation='Use a constant format string such as printf("%s", str) or std::cout.',
                )
            )

    for var, alloc_list in allocs.items():
        free_list = frees.get(var, [])
        if not free_list:
            first = alloc_list[0]
            findings.append(
                StaticFinding(
                    rule_id="MEM-001",
                    title="Potential Memory Leak (Allocation Without Deallocation in Scope)",
                    category="memory_safety",
                    severity="high",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-401",
                    line=first.line,
                    end_line=first.line,
                    function_name=fn_name,
                    description=f"Pointer '{var}' allocated via '{first.op_type}' at line {first.line} has no matching free/delete in '{fn_name}'.",
                    evidence=first.snippet,
                    recommendation="Prefer RAII smart pointers (std::unique_ptr, std::vector) or ensure deterministic deallocation on all exit paths.",
                    epistemic_note="Intraprocedural check: ownership may intentionally transfer to caller.",
                )
            )
        else:
            # Check new[] vs delete mismatch or malloc vs delete
            a_op = alloc_list[0].op_type
            f_op = free_list[0].op_type
            if (a_op == "new_array" and f_op != "delete_array") or (a_op == "new" and f_op == "delete_array") or (a_op in ("malloc", "calloc", "realloc") and f_op != "free"):
                findings.append(
                    StaticFinding(
                        rule_id="MEM-002",
                        title="Mismatched Allocation / Deallocation Family",
                        category="memory_safety",
                        severity="high",
                        certainty="confirmed_rule_violation",
                        cwe_id="CWE-762",
                        line=free_list[0].line,
                        end_line=free_list[0].line,
                        function_name=fn_name,
                        description=f"Variable '{var}' allocated with '{a_op}' (line {alloc_list[0].line}) is freed with incompatible '{f_op}' (line {free_list[0].line}).",
                        evidence=free_list[0].snippet,
                        recommendation="Match malloc/free, new/delete, and new[]/delete[] strictly, or use std::vector / std::unique_ptr<T[]>.",
                    )
                )

    for var, free_list in frees.items():
        if len(free_list) > 1:
            findings.append(
                StaticFinding(
                    rule_id="MEM-003",
                    title="Potential Double Free / Double Delete",
                    category="memory_safety",
                    severity="critical",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-415",
                    line=free_list[1].line,
                    end_line=free_list[1].line,
                    function_name=fn_name,
                    description=f"Pointer '{var}' is deallocated multiple times in '{fn_name}' (lines {[f.line for f in free_list]}).",
                    evidence=free_list[1].snippet,
                    recommendation="Set pointer to nullptr after deallocation or use RAII smart pointers.",
                )
            )
    return findings


def _analyze_scope_items(
    ir: UnifiedIR,
    fn_name: str,
    loops: list[LoopIR],
    calls,
    divisions,
    variables,
    memory_ops,
    unreachable,
    cyclomatic: int,
    cognitive: int,
    max_nesting: int,
    fn: FunctionIR | None,
    source_lines: list[str],
) -> list[StaticFinding]:
    findings: list[StaticFinding] = []

    findings.extend(_analyze_loops(loops, fn_name, source_lines))
    if ir.language == "cpp":
        findings.extend(_analyze_cpp_memory(memory_ops, fn_name))

    # Unreachable statements
    for u in unreachable:
        findings.append(
            StaticFinding(
                rule_id="DEAD-001",
                title="Unreachable Code Detected",
                category="unreachable_code",
                severity="medium",
                certainty="confirmed_rule_violation",
                cwe_id="CWE-561",
                line=u.line,
                end_line=u.end_line,
                function_name=fn_name,
                description=f"{u.reason} at line {u.line}.",
                evidence=u.snippet,
                recommendation="Remove dead statements or fix control-flow ordering so intended logic executes.",
            )
        )

    # Complexity warnings
    if fn is not None and (cyclomatic > 10 or cognitive > 15 or max_nesting >= 4):
        findings.append(
            StaticFinding(
                rule_id="QUAL-001",
                title="High Cyclomatic / Cognitive Complexity",
                category="high_complexity",
                severity="medium" if cyclomatic <= 15 else "high",
                certainty="confirmed_rule_violation",
                cwe_id="CWE-1121",
                line=fn.start_line,
                end_line=fn.end_line,
                function_name=fn_name,
                description=(
                    f"Function '{fn_name}' has cyclomatic complexity {cyclomatic}, "
                    f"cognitive complexity {cognitive}, and max nesting depth {max_nesting}."
                ),
                evidence=f"def/method {fn_name} (lines {fn.start_line}-{fn.end_line})",
                recommendation="Decompose into smaller single-purpose functions and use guard clauses (early returns) to flatten nesting.",
            )
        )

    # Division by zero
    for d in divisions:
        if d.is_literal_zero:
            findings.append(
                StaticFinding(
                    rule_id="ARITH-001",
                    title="Confirmed Division by Literal Zero",
                    category="division_by_zero",
                    severity="critical",
                    certainty="confirmed_rule_violation",
                    cwe_id="CWE-369",
                    line=d.line,
                    end_line=d.line,
                    function_name=fn_name,
                    description=f"Expression divides by literal zero ('{d.operator} {d.divisor_text}').",
                    evidence=d.snippet,
                    recommendation="Replace zero divisor or guard denominator before division.",
                )
            )
        elif d.is_unguarded_variable:
            # Check if source lines right above have a zero check
            ctx_window = "\n".join(source_lines[max(0, d.line - 5):d.line])
            has_guard = any(
                re.search(rf"\b{re.escape(v)}\s*(==|!=|>|<)\s*0", ctx_window)
                for v in d.divisor_vars
            )
            if not has_guard:
                findings.append(
                    StaticFinding(
                        rule_id="ARITH-002",
                        title="Potential Division by Zero (Unguarded Divisor)",
                        category="division_by_zero",
                        severity="high",
                        certainty="suspicious_pattern",
                        cwe_id="CWE-369",
                        line=d.line,
                        end_line=d.line,
                        function_name=fn_name,
                        description=f"Divisor {d.divisor_vars} originates from parameter or external input without a nearby zero guard.",
                        evidence=d.snippet,
                        recommendation="Validate that divisor != 0 before performing division/modulo.",
                    )
                )

    # Uninitialized variables
    for v in variables:
        if v.used_before_init and v.read_lines:
            first_read = min(v.read_lines)
            findings.append(
                StaticFinding(
                    rule_id="DATA-001",
                    title=f"Potentially Uninitialized Variable '{v.name}'",
                    category="uninitialized_variable",
                    severity="high",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-457",
                    line=first_read,
                    end_line=first_read,
                    function_name=fn_name,
                    description=f"Variable '{v.name}' declared at line {v.line} appears to be read at line {first_read} before guaranteed initialization.",
                    evidence=source_lines[first_read - 1].strip() if 0 < first_read <= len(source_lines) else v.name,
                    recommendation=f"Initialize '{v.name}' with a safe default value at declaration.",
                )
            )

    # Suspicious recursion
    if fn is not None and fn.has_direct_recursion:
        if not fn.has_base_case_return:
            findings.append(
                StaticFinding(
                    rule_id="REC-001",
                    title=f"Unbounded Recursion Without Conditional Base-Case Return in '{fn_name}'",
                    category="unbounded_recursion",
                    severity="critical",
                    certainty="confirmed_rule_violation",
                    cwe_id="CWE-674",
                    line=fn.start_line,
                    end_line=fn.end_line,
                    function_name=fn_name,
                    description=f"Function '{fn_name}' calls itself recursively ({fn.recursive_call_count} call site(s)) without a conditional base-case return.",
                    evidence=f"{fn_name}() recursive self-call",
                    recommendation="Add an explicit conditional base case that returns without recursing, or convert to an iterative loop.",
                )
            )
        elif fn.recursive_call_count >= 2:
            body_txt = "\n".join(source_lines[fn.start_line - 1:fn.end_line])
            has_memo = any(tok in body_txt for tok in ("lru_cache", "cache", "memo", "dp[", "HashMap", "unordered_map"))
            if not has_memo:
                findings.append(
                    StaticFinding(
                        rule_id="REC-002",
                        title=f"Branching Recursion Without Memoization in '{fn_name}'",
                        category="exponential_recursion",
                        severity="medium",
                        certainty="suspicious_pattern",
                        cwe_id="CWE-407",
                        line=fn.start_line,
                        end_line=fn.end_line,
                        function_name=fn_name,
                        description=f"Function '{fn_name}' makes {fn.recursive_call_count} recursive calls per invocation without visible memoization, risking O(2^n) runtime.",
                        evidence=f"{fn_name}() has {fn.recursive_call_count} recursive calls",
                        recommendation="Add memoization (@functools.lru_cache / DP table) or rewrite iteratively.",
                    )
                )

    # Unsafe input & dangerous security sinks
    for c in calls:
        if c.callee in ("eval", "exec", "marshal.loads") or c.qualified_name in ("eval", "exec"):
            findings.append(
                StaticFinding(
                    rule_id="SEC-INJ-001",
                    title=f"Dangerous Dynamic Code Execution via '{c.qualified_name}'",
                    category="security_vulnerability",
                    severity="critical",
                    certainty="confirmed_rule_violation",
                    cwe_id="CWE-94",
                    line=c.line,
                    end_line=c.end_line,
                    function_name=fn_name,
                    description=f"Use of '{c.qualified_name}' allows arbitrary code execution if any input reaches it.",
                    evidence=c.snippet,
                    recommendation="Replace eval/exec with ast.literal_eval() for data parsing or explicit dispatch tables.",
                )
            )
        elif c.callee in ("pickle.loads", "pickle.load", "loads", "load") and ("pickle" in c.qualified_name or "yaml.load" in c.qualified_name):
            if "yaml.load" in c.qualified_name and "SafeLoader" in c.snippet:
                continue
            findings.append(
                StaticFinding(
                    rule_id="SEC-DESER-001",
                    title=f"Unsafe Deserialization via '{c.qualified_name}'",
                    category="security_vulnerability",
                    severity="critical",
                    certainty="confirmed_rule_violation",
                    cwe_id="CWE-502",
                    line=c.line,
                    end_line=c.end_line,
                    function_name=fn_name,
                    description=f"Deserializing untrusted data with '{c.qualified_name}' can trigger arbitrary code execution.",
                    evidence=c.snippet,
                    recommendation="Use JSON (json.loads) or yaml.safe_load() instead of pickle/unsafe YAML loading.",
                )
            )
        elif c.qualified_name in ("os.system", "os.popen", "system", "popen", "Runtime.getRuntime") or (
            "subprocess" in c.qualified_name and "shell=True" in c.snippet
        ) or ("ProcessBuilder" in c.qualified_name):
            findings.append(
                StaticFinding(
                    rule_id="SEC-CMD-001",
                    title=f"OS Command Execution Risk via '{c.qualified_name}'",
                    category="security_vulnerability",
                    severity="high",
                    certainty="suspicious_pattern" if "ProcessBuilder" in c.qualified_name else "confirmed_rule_violation",
                    cwe_id="CWE-78",
                    line=c.line,
                    end_line=c.end_line,
                    function_name=fn_name,
                    description=f"Shell/process invocation '{c.qualified_name}' can lead to OS command injection (CWE-78) if arguments are user-controlled.",
                    evidence=c.snippet,
                    recommendation="Use argument-list subprocess APIs with shell=False and strict allowlist validation.",
                )
            )
        elif c.callee in ("executeQuery", "execute", "executeUpdate") and ("Statement" in c.qualified_name or "+" in c.snippet):
            findings.append(
                StaticFinding(
                    rule_id="SEC-SQL-001",
                    title="Potential SQL Injection via Dynamic Query Execution",
                    category="security_vulnerability",
                    severity="critical",
                    certainty="suspicious_pattern",
                    cwe_id="CWE-89",
                    line=c.line,
                    end_line=c.end_line,
                    function_name=fn_name,
                    description=f"Database query method '{c.qualified_name}' appears to receive concatenated or dynamic SQL text.",
                    evidence=c.snippet,
                    recommendation="Use parameterized PreparedStatement / bound query parameters.",
                )
            )

    return findings


def run_static_analysis(ir: UnifiedIR) -> list[StaticFinding]:
    """Run all AST, CFG, data-flow, loop, memory, and security rules on a UnifiedIR."""
    source_lines = ir.source_code.splitlines()
    findings: list[StaticFinding] = []

    # Syntax errors / unsupported constructs
    for err in ir.ast_summary.parse_errors[:10]:
        findings.append(
            StaticFinding(
                rule_id="PARSE-001",
                title="Syntax / Parse Error",
                category="syntax_error",
                severity="high",
                certainty="confirmed_rule_violation",
                cwe_id=None,
                line=err.line,
                end_line=err.end_line,
                function_name="<module>",
                description=err.message,
                evidence=err.snippet,
                recommendation="Fix syntax error so full static and control-flow analysis can succeed.",
            )
        )

    # Function scopes
    for fn in ir.functions:
        findings.extend(
            _analyze_scope_items(
                ir=ir,
                fn_name=fn.name,
                loops=fn.loops,
                calls=fn.calls,
                divisions=fn.divisions,
                variables=fn.variables,
                memory_ops=fn.memory_ops,
                unreachable=fn.unreachable_statements,
                cyclomatic=fn.cyclomatic_complexity,
                cognitive=fn.cognitive_complexity,
                max_nesting=fn.max_nesting_depth,
                fn=fn,
                source_lines=source_lines,
            )
        )

    # Global / module scope
    findings.extend(
        _analyze_scope_items(
            ir=ir,
            fn_name="<module>",
            loops=ir.global_loops,
            calls=ir.global_calls,
            divisions=ir.global_divisions,
            variables=ir.global_variables,
            memory_ops=ir.global_memory_ops,
            unreachable=ir.global_unreachable,
            cyclomatic=1,
            cognitive=0,
            max_nesting=0,
            fn=None,
            source_lines=source_lines,
        )
    )

    # SQL concatenation strings across file
    for line, snippet in ir.sql_like_concat_lines:
        findings.append(
            StaticFinding(
                rule_id="SEC-SQL-002",
                title="SQL Query Constructed via String Concatenation or Interpolation",
                category="security_vulnerability",
                severity="critical",
                certainty="suspicious_pattern",
                cwe_id="CWE-89",
                line=line,
                end_line=line,
                function_name="<file>",
                description="SQL statement appears built with string concatenation/f-string/format, risking SQL Injection.",
                evidence=snippet,
                recommendation="Use parameterized SQL placeholders (?, %s, :param) instead of string formatting.",
            )
        )

    # Hardcoded credential check (file-level)
    for idx, line_txt in enumerate(source_lines, start=1):
        if re.search(r"""\b(password|passwd|secret_key|api_key|token|auth_secret)\s*=\s*["'][^"']{6,}["']""", line_txt, re.IGNORECASE):
            if "example" not in line_txt.lower() and "changeme" not in line_txt.lower() and "os.getenv" not in line_txt:
                findings.append(
                    StaticFinding(
                        rule_id="SEC-SECRET-001",
                        title="Hardcoded Credential or Secret Detected",
                        category="security_vulnerability",
                        severity="high",
                        certainty="suspicious_pattern",
                        cwe_id="CWE-798",
                        line=idx,
                        end_line=idx,
                        function_name="<file>",
                        description="Potential hardcoded secret/password literal assigned directly in source code.",
                        evidence=re.sub(r'(["\'])[^"\']{4,}(["\'])', r"\1***REDACTED***\2", line_txt.strip())[:120],
                        recommendation="Load secrets from environment variables or a dedicated secret manager.",
                    )
                )

    # Deduplicate by (rule_id, line, function_name) and sort by severity then line
    dedup: dict[tuple[str, int, str], StaticFinding] = {}
    for f in findings:
        key = (f.rule_id, f.line, f.function_name)
        if key not in dedup:
            dedup[key] = f

    return sorted(dedup.values(), key=lambda x: (-_severity_rank(x.severity), x.line))
