#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import sys
import argparse
import unicodedata
import re
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_OUTDIR = Path("/raid/ltnghia02/working/project")

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def check_file(data: Any) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    total_questions = 0
    total_options = 0

    if not isinstance(data, list):
        return {
            "summary": {"total_questions": 0, "total_options": 0, "errors": 1},
            "errors": [{
                "question_index": None,
                "option_index": None,
                "question": None,
                "option_text": None,
                "claim": None,
                "reason": "Top-level JSON is not a list."
            }]
        }

    for qi, q in enumerate(data):
        total_questions += 1
        qtext = q.get("question", "")
        options = q.get("options", [])
        if not isinstance(options, list):
            errors.append({
                "question_index": qi,
                "option_index": None,
                "question": qtext,
                "option_text": None,
                "claim": None,
                "reason": "`options` is not a list."
            })
            continue

        for oi, opt in enumerate(options):
            total_options += 1
            text = (opt or {}).get("text", "")
            claim = (opt or {}).get("claim", "")

            text_n = norm(text)
            claim_n = norm(claim)

            if text_n and claim_n and text_n in claim_n:
                continue  # OK

            errors.append({
                "question_index": qi,
                "option_index": oi,
                "question": qtext,
                "option_text": text,
                "claim": claim,
                "reason": "option text not found in claim (case-insensitive match after normalization)"
            })

    return {
        "summary": {
            "total_questions": total_questions,
            "total_options": total_options,
            "errors": len(errors)
        },
        "errors": errors
    }

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate that each option.text appears in its claim (case-insensitive, normalized)."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="/raid/ltnghia02/working/project/qa_claims_qwen25_3b_gd4.json",
        help="Path to input JSON file."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/raid/ltnghia02/working/project",
        help=f"Directory to write JSON report (default: {DEFAULT_OUTDIR})."
    )
    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Output filename (default: <input_stem>_errors.json)."
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print report to stdout (still writes file unless you also set --no-file)."
    )
    parser.add_argument(
        "--no_file",
        action="store_true",
        help="Do not write any file; only print to stdout if --stdout is set."
    )
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"ERROR: File not found: {in_path}", file=sys.stderr)
        sys.exit(2)

    try:
        data = load_json(in_path)
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in {in_path}: {e}", file=sys.stderr)
        sys.exit(2)

    report = check_file(data)
    out_str = json.dumps(report, ensure_ascii=False, indent=2)

    # Compute output path
    out_dir = Path(args.output_dir)
    out_name = args.filename or f"{in_path.stem}_errors.json"
    out_path = out_dir / out_name

    # Print if requested
    if args.stdout:
        print(out_str)

    # Write file unless disabled
    if not args.no_file:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_str, encoding="utf-8")
        print(f"Wrote report to: {out_path}")

if __name__ == "__main__":
    main()
