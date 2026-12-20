"""Unit tests for multi-language ingestion, Tree-sitter UnifiedIR, and static analysis rules."""

from __future__ import annotations

from backend.feature_extraction.extractor import FEATURE_NAMES, extract_features
from backend.ingestion.ingestor import detect_language, ingest_code
from backend.parser.treesitter_parser import parse_to_unified_ir
from backend.static_analysis.rules import run_static_analysis


def test_language_autodetection():
    assert detect_language("def foo(x):\n    return x + 1\n")[0] == "python"
    assert detect_language("public class Main {\n  public static void main(String[] args) {}\n}")[0] == "java"
    assert detect_language("#include <iostream>\nint main() { std::cout << 1; return 0; }")[0] == "cpp"


def test_python_conditional_loop_update_and_sqli():
    code = '''def scan(cursor, items, flag):
    i = 0
    while i < len(items):
        if flag:
            q = f"SELECT * FROM users WHERE id = '{items[i]}'"
            cursor.execute(q)
            i += 1
    return i
'''
    ir = parse_to_unified_ir(code, "python", "scan.py")
    findings = run_static_analysis(ir)
    rule_ids = {f.rule_id for f in findings}
    assert "LOOP-003" in rule_ids
    assert any(f.cwe_id == "CWE-89" for f in findings)
    loop_finding = next(f for f in findings if f.rule_id == "LOOP-003")
    assert loop_finding.certainty == "suspicious_pattern"


def test_safe_while_true_with_break_not_flagged_as_infinite():
    code = '''def search(arr, target):
    i = 0
    while True:
        if i >= len(arr):
            break
        if arr[i] == target:
            return i
        i += 1
    return -1
'''
    ir = parse_to_unified_ir(code, "python", "search.py")
    findings = run_static_analysis(ir)
    assert not any(f.rule_id.startswith("LOOP-00") for f in findings)


def test_cpp_memory_and_buffer_rules():
    code = '''#include <cstring>
void bad_cpp(const char* src, int n) {
    char buf[16];
    strcpy(buf, src);
    int* arr = new int[n];
    delete arr;
}
'''
    ir = parse_to_unified_ir(code, "cpp", "bad.cpp")
    findings = run_static_analysis(ir)
    cwes = {f.cwe_id for f in findings}
    assert "CWE-120" in cwes
    assert "CWE-762" in cwes


def test_java_nested_loops_div_zero_and_dead_code():
    code = '''public class Calc {
    public int run(int n) {
        int c = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    c++;
                }
            }
        }
        return c / 0;
        int dead = 1;
    }
}
'''
    ir = parse_to_unified_ir(code, "java", "Calc.java")
    findings = run_static_analysis(ir)
    rule_ids = {f.rule_id for f in findings}
    assert "PERF-001" in rule_ids
    assert "ARITH-001" in rule_ids
    assert "DEAD-001" in rule_ids


def test_unified_feature_extractor_schema():
    ingested = ingest_code("def f(x):\n    return x * 2\n", filename="a.py")
    ir = parse_to_unified_ir(ingested.source_code, ingested.language, ingested.filename)
    feats = extract_features(ir)
    assert set(feats.keys()) == set(FEATURE_NAMES)
    assert feats["num_functions"] == 1.0
