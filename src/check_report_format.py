"""Check the report source files against the JICT rules that a script can test.

    python src/check_report_format.py
    python src/check_report_format.py docs/CONCLUSION_ABSTRACT.md

Errors (exit code 1): a semicolon or an em dash in prose.
Warnings: a prose paragraph of 40 words or more outside 150 to 180 words, and every
[PENDING ...] marker. Code blocks, tables, headings, lists and image lines are skipped.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILES = ["docs/METHODOLOGY.md", "docs/REPORT_INTRO_LITREVIEW.md", "docs/CONCLUSION_ABSTRACT.md"]
MIN_WORDS, MAX_WORDS, SHORT = 150, 180, 40


def paragraphs(text: str):
    """Yield (first line number, text) for each prose paragraph."""
    in_code, block, start = False, [], 0
    for number, line in enumerate(text.splitlines() + [""], 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        prose = not in_code and line.strip() and not re.match(r"\s*([|#!>$*-]|\d+\.)", line)
        if prose:
            if not block:
                start = number
            block.append(line)
        elif block:
            yield start, " ".join(block)
            block = []


def check(path: Path) -> tuple[int, int]:
    errors = warnings = 0
    text = path.read_text(encoding="utf-8")
    for start, para in paragraphs(text):
        for mark, name in ((";", "semicolon"), ("—", "em dash")):
            if mark in para:
                print(f"ERROR {path.name}:{start} {name} in prose")
                errors += 1
        words = len(para.split())
        if words >= SHORT and not MIN_WORDS <= words <= MAX_WORDS:
            print(f"WARN  {path.name}:{start} paragraph has {words} words (JICT: {MIN_WORDS} to {MAX_WORDS})")
            warnings += 1
    for number, line in enumerate(text.splitlines(), 1):
        for match in re.finditer(r"\[PENDING[^\]]*\]?", line):
            print(f"WARN  {path.name}:{number} {match.group()[:70]}")
            warnings += 1
    return errors, warnings


def main() -> None:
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
