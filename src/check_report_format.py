"""Check the report source files against the style rules that a script can test.

    python src/check_report_format.py
    python src/check_report_format.py docs/CONCLUSION_ABSTRACT.md

Errors (exit code 1): a semicolon or an em dash in prose or in a table cell, or a missing file.
Warnings: a prose paragraph of 40 words or more outside 150 to 180 words (the JICT rule),
and every PENDING marker in square brackets.

Skipped: fenced and indented code, inline code, headings, list items, quotes and image lines.
The semicolon and em dash checks are the group's house style. They are not JICT rules.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILES = ["docs/METHODOLOGY.md", "docs/REPORT_INTRO_LITREVIEW.md", "docs/CONCLUSION_ABSTRACT.md"]
MIN_WORDS, MAX_WORDS, SHORT = 150, 180, 40
SKIP = re.compile(r"(\s*([#!>$]|[*-]\s|\d+\.\s))|(    )|\t")
INLINE_CODE = re.compile(r"`[^`]*`")
MARKS = ((";", "semicolon"), ("—", "em dash"))


def blocks(text: str):
    """Yield (line number, text, is_table_row) for each prose paragraph and each table row."""
    in_code, block, start = False, [], 0
    for number, line in enumerate(text.splitlines() + [""], 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        is_table = not in_code and line.lstrip().startswith("|")
        prose = not in_code and not is_table and line.strip() and not SKIP.match(line)
        if prose:
            if not block:
                start = number
            block.append(line)
            continue
        if block:
            yield start, " ".join(block), False
            block = []
        if is_table:
            yield number, line, True


def check(path: Path) -> tuple[int, int]:
    if not path.is_file():
        print(f"ERROR {path} not found")
        return 1, 0
    errors = warnings = 0
    text = path.read_text(encoding="utf-8")
    for start, para, is_table in blocks(text):
        para = INLINE_CODE.sub("", para)
        for mark, name in MARKS:
            if mark in para:
                print(f"ERROR {path.name}:{start} {name} in {'a table row' if is_table else 'prose'}")
                errors += 1
        words = len(para.split())
        if not is_table and words >= SHORT and not MIN_WORDS <= words <= MAX_WORDS:
            print(f"WARN  {path.name}:{start} paragraph has {words} words (JICT: {MIN_WORDS} to {MAX_WORDS})")
            warnings += 1
    for number, line in enumerate(text.splitlines(), 1):
        for match in re.finditer(r"\[PENDING:[^\]]*\]", INLINE_CODE.sub("", line)):
            print(f"WARN  {path.name}:{number} {match.group()[:70]}")
            warnings += 1
    return errors, warnings


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", default=DEFAULT_FILES)
    args = ap.parse_args()
    errors = warnings = 0
    for name in args.files:
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        e, w = check(path)
        errors, warnings = errors + e, warnings + w
    print(f"{errors} errors, {warnings} warnings")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
