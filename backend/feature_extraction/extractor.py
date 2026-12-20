"""Unified feature extractor converting UnifiedIR into fixed ML feature vectors."""

from __future__ import annotations

from typing import Any
from backend.parser.ir import LoopIR, UnifiedIR


LANGUAGE_ENCODING = {"python": 0, "java": 1, "cpp": 2}

# Fixed canonical feature order used across training and inference
FEATURE_NAMES: list[str] = [
    "loc",
    "sloc",
    "comment_ratio",
    "num_functions",
    "avg_function_loc",
    "max_function_loc",
    "cyclomatic_complexity",
    "max_cyclomatic_complexity",
    "cognitive_complexity",
    "num_loops",
    "max_loop_depth",
    "num_nested_loops",
    "while_loop_count",
    "for_loop_count",
    "loops_without_reachable_exit",
    "loops_unchanged_cond_var",
    "loops_conditional_update_only",
    "loops_step_mismatch",
    "loops_float_eq",
    "input_dependent_loops",
    "num_conditionals",
    "max_nesting_depth",
    "num_unreachable_stmts",
    "num_function_calls",
    "dangerous_sink_count",
    "input_source_count",
    "has_recursion",
    "recursive_call_count",
    "unbounded_recursion_signals",
    "ast_node_count",
    "ast_max_depth",
    "syntax_error_count",
    "uninitialized_var_count",
    "div_zero_risk_count",
    "cpp_memory_risk_count",
    "sql_concat_count",
    "language_id",
]

# Language-agnostic subset (excludes language_id for cross-language generalization tests H2)
AGNOSTIC_FEATURE_NAMES: list[str] = [f for f in FEATURE_NAMES if f != "language_id"]


def extract_features(ir: UnifiedIR) -> dict[str, float]:
    """Extract all 37 unified static, AST, CFG, and data-flow features from UnifiedIR."""
    all_loops: list[LoopIR] = list(ir.global_loops)
    all_conds = list(ir.global_conditionals)
    all_calls = list(ir.global_calls)
    all_vars = list(ir.global_variables)
    all_divs = list(ir.global_divisions)
    all_mem = list(ir.global_memory_ops)
    all_unreach = list(ir.global_unreachable)

    for fn in ir.functions:
        all_loops.extend(fn.loops)
        all_conds.extend(fn.conditionals)
        all_calls.extend(fn.calls)
        all_vars.extend(fn.variables)
        all_divs.extend(fn.divisions)
        all_mem.extend(fn.memory_ops)
        all_unreach.extend(fn.unreachable_statements)

    num_functions = len(ir.functions)
    fn_locs = [f.loc for f in ir.functions] or [ir.sloc]
    fn_cycs = [f.cyclomatic_complexity for f in ir.functions] or [1 + len(all_loops) + len(all_conds)]
    fn_cogs = [f.cognitive_complexity for f in ir.functions] or [len(all_loops) + len(all_conds)]

    max_loop_depth = max([lp.nesting_depth for lp in all_loops], default=0)
    num_nested_loops = sum(1 for lp in all_loops if lp.nesting_depth >= 2)
    while_count = sum(1 for lp in all_loops if lp.loop_type in ("while", "do"))
    for_count = sum(1 for lp in all_loops if lp.loop_type not in ("while", "do"))

    loops_no_exit = sum(
        1 for lp in all_loops if lp.is_constant_true_condition and not lp.has_reachable_exit
    )
    loops_unchanged = sum(
        1
        for lp in all_loops
        if lp.loop_type in ("while", "do")
        and lp.condition_vars
        and not any(v in lp.modified_vars_in_body for v in lp.condition_vars)
        and not lp.has_reachable_exit
    )
    loops_cond_only = sum(
        1
        for lp in all_loops
        if lp.loop_type in ("while", "do")
        and lp.vars_updated_only_conditionally
        and not lp.vars_updated_on_all_paths
        and not lp.has_reachable_exit
    )
    loops_step_mismatch = sum(1 for lp in all_loops if lp.step_direction_mismatch)
    loops_float_eq = sum(1 for lp in all_loops if lp.float_equality_condition)
    input_dep_loops = sum(1 for lp in all_loops if lp.input_dependent)

    max_nest = max(
        [f.max_nesting_depth for f in ir.functions]
        + [lp.nesting_depth for lp in all_loops]
        + [c.nesting_depth for c in all_conds],
        default=0,
    )

    dangerous_sinks = sum(1 for c in all_calls if c.is_dangerous_sink)
    input_sources = sum(1 for c in all_calls if c.is_input_source)
    has_rec = 1.0 if any(f.has_direct_recursion for f in ir.functions) else 0.0
    rec_calls = sum(f.recursive_call_count for f in ir.functions)
    unbounded_rec = sum(
        1 for f in ir.functions if f.has_direct_recursion and not f.has_base_case_return
    )

    uninit_vars = sum(1 for v in all_vars if v.used_before_init)
    div_zero_risks = sum(
        1 for d in all_divs if d.is_literal_zero or d.is_unguarded_variable
    )

    # C++ memory risks: unmatched allocs or unsafe ops
    alloc_count = sum(1 for m in all_mem if m.op_type in ("new", "new_array", "malloc", "calloc", "realloc"))
    free_count = sum(1 for m in all_mem if m.op_type in ("delete", "delete_array", "free"))
    unsafe_mem = sum(
        1 for m in all_mem if m.op_type in ("raw_pointer_return", "unsafe_buffer_copy", "format_string")
    )
    cpp_mem_risk = abs(alloc_count - free_count) + unsafe_mem

    total_lines = max(1, ir.loc)
    comment_ratio = round(ir.comment_lines / total_lines, 4)

    return {
        "loc": float(ir.loc),
        "sloc": float(ir.sloc),
        "comment_ratio": float(comment_ratio),
        "num_functions": float(num_functions),
        "avg_function_loc": float(sum(fn_locs) / len(fn_locs)),
        "max_function_loc": float(max(fn_locs)),
        "cyclomatic_complexity": float(sum(fn_cycs)),
        "max_cyclomatic_complexity": float(max(fn_cycs)),
        "cognitive_complexity": float(sum(fn_cogs)),
        "num_loops": float(len(all_loops)),
        "max_loop_depth": float(max_loop_depth),
        "num_nested_loops": float(num_nested_loops),
        "while_loop_count": float(while_count),
        "for_loop_count": float(for_count),
        "loops_without_reachable_exit": float(loops_no_exit),
        "loops_unchanged_cond_var": float(loops_unchanged),
        "loops_conditional_update_only": float(loops_cond_only),
        "loops_step_mismatch": float(loops_step_mismatch),
        "loops_float_eq": float(loops_float_eq),
        "input_dependent_loops": float(input_dep_loops),
        "num_conditionals": float(len(all_conds)),
        "max_nesting_depth": float(max_nest),
        "num_unreachable_stmts": float(len(all_unreach)),
        "num_function_calls": float(len(all_calls)),
        "dangerous_sink_count": float(dangerous_sinks),
        "input_source_count": float(input_sources),
        "has_recursion": has_rec,
        "recursive_call_count": float(rec_calls),
        "unbounded_recursion_signals": float(unbounded_rec),
        "ast_node_count": float(ir.ast_summary.node_count),
        "ast_max_depth": float(ir.ast_summary.max_depth),
        "syntax_error_count": float(ir.ast_summary.syntax_error_count + ir.ast_summary.missing_node_count),
        "uninitialized_var_count": float(uninit_vars),
        "div_zero_risk_count": float(div_zero_risks),
        "cpp_memory_risk_count": float(cpp_mem_risk),
        "sql_concat_count": float(len(ir.sql_like_concat_lines)),
        "language_id": float(LANGUAGE_ENCODING[ir.language]),
    }


def vectorize_features(features: dict[str, float], names: list[str] = FEATURE_NAMES) -> list[float]:
    return [float(features.get(name, 0.0)) for name in names]
