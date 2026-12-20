"""Ingestion engine for pasted snippets, single files, and multi-file uploads."""

from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path
from typing import Iterable
from pydantic import BaseModel, Field

from backend.parser.ir import SupportedLanguage


EXTENSION_MAP: dict[str, SupportedLanguage] = {
    ".py": "python",
    ".pyw": "python",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c++": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".h": "cpp",
    ".c": "cpp",
}

MAX_FILE_BYTES = 512 * 1024  # 512 KB per file
MAX_ARCHIVE_FILES = 50


class IngestedSource(BaseModel):
    filename: str
    language: SupportedLanguage
    language_confidence: float = Field(ge=0.0, le=1.0)
    detection_method: str
    source_code: str
    size_bytes: int


def detect_language(code: str, filename: str | None = None, explicit_language: str | None = None) -> tuple[SupportedLanguage, float, str]:
    """Detect whether code is Python, Java, or C++ using extension + syntax signals."""
    if explicit_language and explicit_language.lower() in ("python", "java", "cpp", "c++"):
        norm = "cpp" if explicit_language.lower() == "c++" else explicit_language.lower()
        return norm, 1.0, "explicit"  # type: ignore[return-value]

    if filename:
        ext = Path(filename).suffix.lower()
        if ext in EXTENSION_MAP:
            return EXTENSION_MAP[ext], 0.99, f"extension:{ext}"

    scores: dict[SupportedLanguage, float] = {"python": 0.0, "java": 0.0, "cpp": 0.0}

    # Strong syntactic markers
    python_patterns = [
        (r"^\s*def\s+\w+\s*\(", 3.0),
        (r"^\s*import\s+[\w.]+", 1.5),
        (r"^\s*from\s+[\w.]+\s+import\s+", 3.0),
        (r"^\s*elif\s+", 3.5),
        (r"if\s+__name__\s*==\s*['\"]__main__['\"]\s*:", 4.0),
        (r":\s*(#.*)?$", 1.0),
        (r"\bself\.\w+", 2.0),
        (r"\bprint\s*\(", 1.2),
        (r"\brange\s*\(", 1.5),
    ]
    java_patterns = [
        (r"\bpublic\s+class\s+\w+", 4.0),
        (r"\bpublic\s+static\s+void\s+main\s*\(", 5.0),
        (r"\bSystem\.out\.print", 4.5),
        (r"\bimport\s+java\.", 4.5),
        (r"\bpackage\s+[\w.]+;", 3.5),
        (r"\b(ArrayList|HashMap|Scanner|String)\b", 2.0),
        (r"\b(private|protected|public)\s+[\w<>\[\]]+\s+\w+\s*[\(;]", 2.2),
        (r"\bthrows\s+\w+", 2.5),
    ]
    cpp_patterns = [
        (r"^\s*#include\s*<[^>]+>", 5.0),
        (r"^\s*#include\s*\"[^\"]+\"", 4.0),
        (r"\busing\s+namespace\s+std\s*;", 5.0),
        (r"\bstd::\w+", 4.0),
        (r"\b(cout|cin|cerr)\s*(<<|>>)", 4.5),
        (r"\b(int|void|char|double|float|auto)\s+\w+\s*\([^)]*\)\s*\{", 2.0),
        (r"\b(malloc|calloc|realloc|free|printf|scanf|strcpy|gets)\s*\(", 3.5),
        (r"\bdelete\s*(\[\s*\])?\s*\w+", 3.5),
        (r"\bnew\s+\w+(\[|\()", 2.0),
        (r"->\w+", 2.0),
    ]

    for pat, w in python_patterns:
        if re.search(pat, code, re.MULTILINE):
            scores["python"] += w
    for pat, w in java_patterns:
        if re.search(pat, code, re.MULTILINE):
            scores["java"] += w
    for pat, w in cpp_patterns:
        if re.search(pat, code, re.MULTILINE):
            scores["cpp"] += w

    # Semicolon & brace penalty/boost
    semicolons = code.count(";")
    braces = code.count("{") + code.count("}")
    if semicolons == 0 and braces == 0 and len(code.strip()) > 10:
        scores["python"] += 2.0
    elif semicolons >= 2 and braces >= 2:
        scores["java"] += 1.0
        scores["cpp"] += 1.0

    # Disambiguate ties with Tree-sitter error rate if available
    best_lang = max(scores, key=lambda k: scores[k])
    total = sum(scores.values())
    confidence = round(min(0.98, max(0.45, scores[best_lang] / total)) if total > 0 else 0.5, 3)

    if scores[best_lang] < 3.0:
        ts_lang = _treesitter_disambiguate(code)
        if ts_lang is not None:
            return ts_lang, 0.80, "treesitter_fallback"

    return best_lang, confidence, "lexical_heuristics"


def _treesitter_disambiguate(code: str) -> SupportedLanguage | None:
    """Use Tree-sitter grammars to pick whichever language yields fewest syntax errors."""
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_python
        import tree_sitter_java
        import tree_sitter_cpp
    except Exception:
        return None

    grammars: dict[SupportedLanguage, Language] = {
        "python": Language(tree_sitter_python.language()),
        "java": Language(tree_sitter_java.language()),
        "cpp": Language(tree_sitter_cpp.language()),
    }
    encoded = code.encode("utf-8", errors="replace")
    best_lang: SupportedLanguage | None = None
    best_errors = float("inf")

    for lang, grammar in grammars.items():
        parser = Parser(grammar)
        tree = parser.parse(encoded)
        err_count = _count_errors(tree.root_node)
        if err_count < best_errors:
            best_errors = err_count
            best_lang = lang
    return best_lang


def _count_errors(node) -> int:
    count = 1 if (node.type == "ERROR" or node.is_missing) else 0
    for child in node.children:
        count += _count_errors(child)
    return count


def ingest_code(
    source_code: str,
    filename: str | None = None,
    language: str | None = None,
) -> IngestedSource:
    """Validate and normalize a single code snippet or file."""
    if not source_code or not source_code.strip():
        raise ValueError("Source code cannot be empty.")

    raw_bytes = source_code.encode("utf-8", errors="replace")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds maximum allowed size of {MAX_FILE_BYTES // 1024} KB.")

    detected_lang, conf, method = detect_language(source_code, filename=filename, explicit_language=language)
    default_ext = {"python": ".py", "java": ".java", "cpp": ".cpp"}[detected_lang]
    resolved_name = Path(filename).name if filename else f"snippet{default_ext}"

    return IngestedSource(
        filename=resolved_name,
        language=detected_lang,
        language_confidence=conf,
        detection_method=method,
        source_code=source_code.replace("\r\n", "\n"),
        size_bytes=len(raw_bytes),
    )


def ingest_multiple_files(files: Iterable[tuple[str, bytes]]) -> list[IngestedSource]:
    """Ingest uploaded files (supporting .py, .java, .cpp/.h, and .zip archives)."""
    results: list[IngestedSource] = []
    for raw_name, payload in files:
        safe_name = Path(raw_name).name
        ext = Path(safe_name).suffix.lower()

        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                members = [m for m in zf.infolist() if not m.is_dir()]
                if len(members) > MAX_ARCHIVE_FILES:
                    raise ValueError(f"Archive contains too many files (max {MAX_ARCHIVE_FILES}).")
                for member in members:
                    # Zip-slip protection
                    member_path = Path(member.filename)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        continue
                    if member_path.suffix.lower() not in EXTENSION_MAP:
                        continue
                    if member.file_size > MAX_FILE_BYTES:
                        continue
                    content = zf.read(member).decode("utf-8", errors="replace")
                    if content.strip():
                        results.append(ingest_code(content, filename=member_path.name))
        else:
            content = payload.decode("utf-8", errors="replace")
            if content.strip():
                results.append(ingest_code(content, filename=safe_name))

    if not results:
        raise ValueError("No valid Python, Java, or C++ source files found in upload.")
    return results
