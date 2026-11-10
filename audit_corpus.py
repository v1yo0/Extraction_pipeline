"""Inventory PDF structure without running OCR or changing source files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import pymupdf
from .chunker import parse_document


QUESTION = re.compile(r"(?im)(?:^|\n)\s*(?:câu|cau)\s+\d+\s*[.:)]")
PART = re.compile(r"(?im)(?:^|\n)\s*(?:phần|phan)\s+(?:i{1,3}|[123]|thứ\s+(?:nhất|hai|ba))\b")
SOLUTION = re.compile(r"(?im)(?:^|\n)\s*(?:lời\s+giải|hướng\s+dẫn\s+giải|đáp\s+án|bảng\s+đáp\s+án)\b")


def inspect_pdf(path, root):
    with pymupdf.open(path) as doc:
        page_texts = [page.get_text(sort=True) for page in doc]
        page_count = len(doc)
    text = "\n".join(page_texts)
    counts = {
        "questions": len(QUESTION.findall(text)),
        "parts": len(PART.findall(text)),
        "solutions": len(SOLUTION.findall(text)),
    }
    questions, issues = parse_document(text)
    parsed_parts = Counter(q["part"] for q in questions)
    return {
        "path": path.relative_to(root).as_posix(),
        "pages": page_count,
        "text_chars": len(text.strip()),
        "text_pages": sum(bool(t.strip()) for t in page_texts),
        **counts,
        "parsed_questions": len(questions),
        "parsed_parts": dict(parsed_parts),
        "structure_issues": issues,
        "first_text": " ".join(text[:500].split()),
        "last_text": " ".join(text[-500:].split()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    records = []
    for path in sorted(root.rglob("*.pdf")):
        try:
            records.append(inspect_pdf(path, root))
        except Exception as exc:
            records.append({"path": path.relative_to(root).as_posix(), "error": str(exc)})
    summary = {
        "total": len(records),
        "errors": sum("error" in r for r in records),
        "by_year_and_kind": dict(Counter("/".join(r["path"].split("/")[:2]) for r in records)),
        "textless": sum(r.get("text_chars", 0) == 0 for r in records),
        "no_question_marker": sum(r.get("questions", 0) == 0 for r in records),
        "no_part_marker": sum(r.get("parts", 0) == 0 for r in records),
        "no_solution_marker": sum(r.get("solutions", 0) == 0 for r in records),
        "parsed_question_counts": dict(Counter(str(r.get("parsed_questions")) for r in records)),
        "parsed_part_shapes": dict(Counter(
            "/".join(str(count) for _, count in sorted(r.get("parsed_parts", {}).items()))
            for r in records
        )),
    }
    report = {"summary": summary, "files": records}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
