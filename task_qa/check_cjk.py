#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, re, sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# --- CJK detection (Chinese Han + common CJK punctuation) ---
CJK_HAN_RE = re.compile(
    r"["
    r"\u3400-\u4DBF"   # CJK Unified Ideographs Extension A
    r"\u4E00-\u9FFF"   # CJK Unified Ideographs
    r"\uF900-\uFAFF"   # CJK Compatibility Ideographs
    r"\u2E80-\u2EFF"   # CJK Radicals Supplement
    r"\u3000-\u303F"   # CJK Symbols and Punctuation (incl. 。、，）
    r"\U00020000-\U0002A6DF"  # Ext B
    r"\U0002A700-\U0002B73F"  # Ext C
    r"\U0002B740-\U0002B81F"  # Ext D
    r"\U0002B820-\U0002CEAF"  # Ext E
    r"\U0002CEB0-\U0002EBEF"  # Ext F
    r"]",
    flags=re.UNICODE
)

def find_cjk_chars(s: str) -> List[Tuple[int, str]]:
    """Return list of (index, char) for CJK matches in s."""
    if not isinstance(s, str) or not s:
        return []
    return [(m.start(), m.group(0)) for m in CJK_HAN_RE.finditer(s)]

def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"ERROR: invalid JSON: {e}", file=sys.stderr)
        sys.exit(2)

def check_item(item: Dict[str, Any], idx: int) -> List[Dict[str, Any]]:
    """
    Check one QA item:
    {
      "question": "...",
      "premise": "...",
      "options": [{"text": "...", "claim": "..."}, ...]
    }
    """
    findings: List[Dict[str, Any]] = []

    def record(field_path: str, value: str, matches: List[Tuple[int, str]]):
        # Build a short preview with the matched chars highlighted (optional)
        sample = value
        if isinstance(sample, str) and len(sample) > 160:
            sample = sample[:160] + "…"
        findings.append({
            "item_index": idx,
            "field": field_path,
            "preview": sample,
            "matches": [{"pos": pos, "char": ch} for pos, ch in matches],
        })

    # question
    q = item.get("question")
    if isinstance(q, str):
        m = find_cjk_chars(q)
        if m: record("question", q, m)

    # premise
    p = item.get("premise")
    if isinstance(p, str):
        m = find_cjk_chars(p)
        if m: record("premise", p, m)

    # options
    options = item.get("options", [])
    if isinstance(options, list):
        for oi, opt in enumerate(options):
            if not isinstance(opt, dict):
                continue
            t = opt.get("text")
            if isinstance(t, str):
                m = find_cjk_chars(t)
                if m: record(f"options[{oi}].text", t, m)
            c = opt.get("claim")
            if isinstance(c, str):
                m = find_cjk_chars(c)
                if m: record(f"options[{oi}].claim", c, m)

    return findings

def check_data(data: Any) -> Dict[str, Any]:
    """
    Accepts either a list of items or a single item dict.
    Returns a report dict.
    """
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return {
            "summary": {"total_items": 0, "findings": 1},
            "errors": ["Top-level must be a list of items or a single item object."],
            "findings": []
        }

    all_findings: List[Dict[str, Any]] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        all_findings.extend(check_item(item, i))

    report = {
        "summary": {
            "total_items": len(data),
            "findings": len(all_findings)
        },
        "findings": all_findings
    }
    return report

def main():
    ap = argparse.ArgumentParser(description="Detect Chinese (CJK Han) characters in QA JSON.")
    ap.add_argument("--input", "-i", default="/raid/ltnghia02/working/project/qa_claims_qwen25_3b_gd4_en_prompt.json_updated.json", help="Path to input JSON file.")
    ap.add_argument("--output", "-o", default="/raid/ltnghia02/working/project/qa_claims_qwen25_3b_gd4_en_prompt_cjk_report.json.json",
                    help="Path to write JSON report (default: <input>_cjk_report.json).")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"ERROR: file not found: {in_path}", file=sys.stderr)
        sys.exit(2)

    data = load_json(in_path)
    report = check_data(data)

    out_path = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}_cjk_report.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote report to: {out_path}")

if __name__ == "__main__":
    main()
