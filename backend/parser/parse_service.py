"""Phase 1 parse service: ingest + Tree-sitter + compact UnifiedIR summaries.

This module is the testable surface for language detection and AST lowering
without running static analysis, ML, RAG, or sandbox execution.
"""

from __future__ import annotations

from typing import Any

from backend.ingestion.ingestor import IngestedSource, ingest_code, ingest_multiple_files
from backend.parser.ir import UnifiedIR
from backend.parser.treesitter_parser import parse_to_unified_ir


def parse_ingested(source: IngestedSource) -> UnifiedIR:
    return parse_to_unified_ir(source.source_code, source.language, source.filename)


def parse_snippet(
    source_code: str,
    filename: str | None = None,
    language: str | None = None,
) -> tuple[IngestedSource, UnifiedIR]:
    ingested = ingest_code(source_code, filename=filename, language=language)
    return ingested, parse_ingested(ingested)


def parse_uploaded_files(files: list[tuple[str, bytes]]) -> list[tuple[IngestedSource, UnifiedIR]]:
    ingested_list = ingest_multiple_files(files)
    return [(item, parse_ingested(item)) for item in ingested_list]


def ir_to_parse_report(ingested: IngestedSource, ir: UnifiedIR) -> dict[str, Any]:
    """Serialize a parse-only report suitable for the API and UI."""
    functions = []
    all_loops: list[dict[str, Any]] = []
    for fn in ir.functions:
        functions.append(
            {
                "name": fn.name,
                "start_line": fn.start_line,
                "end_line": fn.end_line,
                "loc": fn.loc,
                "parameters": fn.parameters,
                "cyclomatic_complexity": fn.cyclomatic_complexity,
                "cognitive_complexity": fn.cognitive_complexity,
                "max_loop_depth": fn.max_loop_depth,
                "max_nesting_depth": fn.max_nesting_depth,
                "loop_count": len(fn.loops),
                "condition_count": len(fn.conditionals),
                "call_count": len(fn.calls),
                "variable_count": len(fn.variables),
                "has_direct_recursion": fn.has_direct_recursion,
                "recursive_call_count": fn.recursive_call_count,
            }
        )
        for loop in fn.loops:
            all_loops.append(_loop_summary(loop, scope=fn.name))

    for loop in ir.global_loops:
        all_loops.append(_loop_summary(loop, scope="<module>"))

    ast = ir.ast_summary
    return {
        "filename": ingested.filename,
        "language": ingested.language,
        "language_confidence": ingested.language_confidence,
        "detection_method": ingested.detection_method,
        "size_bytes": ingested.size_bytes,
        "loc": ir.loc,
        "sloc": ir.sloc,
        "comment_lines": ir.comment_lines,
        "imports": ir.imports,
        "functions": functions,
        "loops": all_loops,
        "global_conditionals": len(ir.global_conditionals),
        "global_calls": [
            {
                "callee": c.callee,
                "qualified_name": c.qualified_name,
                "line": c.line,
                "is_recursive": c.is_recursive,
                "is_input_source": c.is_input_source,
                "is_dangerous_sink": c.is_dangerous_sink,
            }
            for c in ir.global_calls[:40]
        ],
        "variables": [
            {
                "name": v.name,
                "line": v.line,
                "scope": v.scope,
                "is_parameter": v.is_parameter,
                "is_initialized": v.is_initialized,
                "used_before_init": v.used_before_init,
                "comes_from_external_input": v.comes_from_external_input,
            }
            for v in (ir.functions[0].variables if ir.functions else ir.global_variables)[:80]
        ],
        "ast_summary": {
            "node_count": ast.node_count,
            "max_depth": ast.max_depth,
            "syntax_error_count": ast.syntax_error_count,
            "missing_node_count": ast.missing_node_count,
            "unsupported_constructs": ast.unsupported_constructs,
            "parse_errors": [e.model_dump() for e in ast.parse_errors],
            "top_node_types": sorted(ast.node_type_counts.items(), key=lambda kv: kv[1], reverse=True)[:12],
        },
        "has_syntax_errors": ast.syntax_error_count > 0 or ast.missing_node_count > 0,
    }


def _loop_summary(loop, scope: str) -> dict[str, Any]:
    return {
        "scope": scope,
        "loop_type": loop.loop_type,
        "line": loop.line,
        "end_line": loop.end_line,
        "nesting_depth": loop.nesting_depth,
        "condition_text": loop.condition_text,
        "condition_vars": loop.condition_vars,
        "modified_vars_in_body": loop.modified_vars_in_body,
        "vars_updated_on_all_paths": loop.vars_updated_on_all_paths,
        "vars_updated_only_conditionally": loop.vars_updated_only_conditionally,
        "has_break": loop.has_break,
        "has_return": loop.has_return,
        "has_reachable_exit": loop.has_reachable_exit,
        "is_constant_true_condition": loop.is_constant_true_condition,
        "input_dependent": loop.input_dependent,
        "step_direction_mismatch": loop.step_direction_mismatch,
    }
