#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Detect CJK in options and re-translate affected claims to Vietnamese using Qwen.

Flow:
1) Load input JSON (list of items: {question, premise, options:[{text, claim}, ...]})
2) Detect CJK characters in each option's text/claim
3) For options with CJK (text or claim), re-translate ONLY the option.claim to Vietnamese
   using Qwen/Qwen2.5-3B-Instruct (batched)
4) Save updated dataset and a report JSON

Usage:
  python fix_options_cjk_translate_vi.py \
    --input /path/in.json \
    --output /path/out.updated.json \
    --report /path/out.cjk_report.json \
    --batch 16 --max-new 160 --model Qwen/Qwen2.5-3B-Instruct
"""

import argparse, json, re, sys, unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ----------------- CLI defaults -----------------
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# ----------------- CJK detection (Han + common CJK punct) -----------------
CJK_HAN_RE = re.compile(
    r"["
    r"\u3400-\u4DBF"         # Ext A
    r"\u4E00-\u9FFF"         # Unified Ideographs
    r"\uF900-\uFAFF"         # Compatibility
    r"\u2E80-\u2EFF"         # Radicals Supplement
    r"\u3000-\u303F"         # CJK Symbols & Punct (。 、 ， ）
    r"\U00020000-\U0002A6DF" # Ext B
    r"\U0002A700-\U0002B73F" # Ext C
    r"\U0002B740-\U0002B81F" # Ext D
    r"\U0002B820-\U0002CEAF" # Ext E
    r"\U0002CEB0-\U0002EBEF" # Ext F
    r"]",
    flags=re.UNICODE
)

IM_TOKEN_RE = re.compile(r"<\|im_(?:start|end)\|>", flags=re.IGNORECASE)
ASSISTANT_SPLIT_RE = re.compile(
    r"(?:<\|im_start\|>\s*assistant\s*|<\|assistant\|>\s*|^|\n)\s*assistant\s*:?",
    flags=re.IGNORECASE
)

def take_after_assistant(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text or ""
    s = text.strip()

    # Find the LAST assistant marker and keep what's after it
    parts = ASSISTANT_SPLIT_RE.split(s)
    if len(parts) >= 2:
        s = parts[-1].strip()  # take tail after last marker

    # Optional: remove any leading role words like "Answer:" / "Translation:"
    s = re.sub(r"^(?:answer|translation)\s*:\s*", "", s, flags=re.IGNORECASE).strip()

    # Optional: collapse whitespace and ensure final period
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[-1] not in ".!?":  # keep as you prefer
        s += "."
    return s

def contains_cjk(s: str) -> bool:
    return bool(s) and bool(CJK_HAN_RE.search(s))

# ----------------- utils -----------------
def ensure_period(s: str) -> str:
    s = (s or "").rstrip()
    return s if (not s or s[-1] in ".!?") else (s + ".")

def norm_ws(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj: Any, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

# ----------------- Qwen translator (EN/VI prompt, but we just ask for VI) -----------------
class QwenVITranslator:
    """
    Minimal 'translate to Vietnamese' wrapper over Qwen chat interface.
    """
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # IMPORTANT for decoder-only models to avoid right-padding warning
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        ).eval()

    @torch.no_grad()
    def translate_batch(self, texts: List[str], max_new_tokens: int = 160, batch_size: int = 16) -> List[str]:
        """
        Translate arbitrary strings (may include CJK) to Vietnamese.
        """
        out: List[str] = []
        # Build all prompts once
        prompts: List[str] = []
        for s in texts:
            messages = [
                {"role": "system", "content": "You are a translation assistant. Reply in Vietnamese only."},
                {"role": "user", "content": f"Translate the following sentence into Vietnamese, keeping technical terms as-is if needed:\n\n{s}"}
            ]
            prompts.append(self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        # Batched generation
        for i in tqdm(range(0, len(prompts), batch_size), desc="Translating CJK claims with Qwen", unit="batch"):
            batch_prompts = prompts[i:i+batch_size]
            enc = self.tok(batch_prompts, return_tensors="pt", padding=True, truncation=False).to(self.model.device)

            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                eos_token_id=self.tok.eos_token_id,
                pad_token_id=self.tok.pad_token_id,
            )

            # decode only the generated continuations
            for row in range(len(batch_prompts)):
                in_len = (enc.input_ids[row] != self.tok.pad_token_id).sum().item()
                gen_ids = gen[row][in_len:]
                vi = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
                vi = take_after_assistant(vi)
                vi = ensure_period(norm_ws(vi))
                out.append(vi)

        return out

# ----------------- Main pipeline -----------------
def main():
    ap = argparse.ArgumentParser(description="Detect CJK in options and re-translate affected claims to Vietnamese (Qwen).")
    ap.add_argument("--input",  "-i", default="/raid/ltnghia02/working/project/qa_claims_qwen25_3b_gd4_en_prompt.json", help="Path to input JSON file.")
    ap.add_argument("--output", "-o", default="/raid/ltnghia02/working/project/qa_claims_qwen25_3b_gd4_en_prompt.json_updated.json", help="Path to write UPDATED JSON file.")
    ap.add_argument("--report", "-r", default="/raid/ltnghia02/working/project/qa_claims_qwen25_3b_gd4_en_prompt_cjk_report.json.json", help="Path to write CJK report JSON.")
    ap.add_argument("--model",  default=DEFAULT_MODEL, help="Qwen model name.")
    ap.add_argument("--batch",  type=int, default=16, help="Batch size for Qwen generation.")
    ap.add_argument("--max-new", type=int, default=160, help="max_new_tokens for Qwen generation.")
    args = ap.parse_args()

    in_path  = Path(args.input)
    out_path = Path(args.output)
    rep_path = Path(args.report)

    if not in_path.exists():
        print(f"ERROR: file not found: {in_path}", file=sys.stderr)
        sys.exit(2)

    data = load_json(in_path)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        print("ERROR: top-level JSON must be a list (or a single item).", file=sys.stderr)
        sys.exit(2)

    # 1) Detect which option claims to fix (CJK in claim OR text)
    to_fix: List[Tuple[int, int]] = []  # (item_idx, option_idx)
    report_details: List[Dict[str, Any]] = []

    print("Scanning for CJK in options (text/claim)...")
    for i in tqdm(range(len(data)), desc="Scanning items"):
        item = data[i]
        opts = item.get("options", [])
        if not isinstance(opts, list):
            continue

        item_hits = []
        for oi, opt in enumerate(opts):
            if not isinstance(opt, dict):
                continue
            text = opt.get("text", "")
            claim = opt.get("claim", "")
            hit = False
            if contains_cjk(text):
                item_hits.append({"option_index": oi, "field": "text", "preview": text[:160]})
                hit = True
            if contains_cjk(claim):
                item_hits.append({"option_index": oi, "field": "claim", "preview": claim[:160]})
                hit = True
            if hit:
                # We will re-translate the claim for this option
                to_fix.append((i, oi))

        if item_hits:
            report_details.append({
                "item_index": i,
                "question_preview": (item.get("question") or "")[:160],
                "hits": item_hits
            })

    if not to_fix:
        print("No CJK found in options. Writing original data and empty report.")
        save_json(data, out_path)
        save_json({"summary": {"total_items": len(data), "fixed_options": 0}, "details": []}, rep_path)
        print(f"Wrote dataset: {out_path}")
        print(f"Wrote report : {rep_path}")
        return

    # 2) Prepare the texts to translate (ONLY the claims of affected options)
    claims_src: List[str] = []
    for (i, oi) in to_fix:
        claim_src = data[i]["options"][oi].get("claim", "")
        # If claim is empty but text has CJK, fall back to translating text (rare)
        if not claim_src:
            claim_src = data[i]["options"][oi].get("text", "")
        claims_src.append(claim_src)

    # 3) Translate in batches with Qwen (to VI)
    translator = QwenVITranslator(args.model)
    claims_vi = translator.translate_batch(claims_src, max_new_tokens=args["max_new"] if isinstance(args, dict) and "max_new" in args else args.max_new, batch_size=args.batch)

    # 4) Write back
    for (i, oi), new_vi in tqdm(zip(to_fix, claims_vi), total=len(to_fix), desc="Applying fixes"):
        data[i]["options"][oi]["claim"] = new_vi

    # 5) Save outputs
    save_json(data, out_path)
    report = {
        "summary": {
            "total_items": len(data),
            "fixed_options": len(to_fix)
        },
        "details": report_details
    }
    save_json(report, rep_path)

    print(f"Wrote UPDATED dataset: {out_path}")
    print(f"Wrote CJK report    : {rep_path}")
    print(f"Options fixed       : {len(to_fix)}")

if __name__ == "__main__":
    main()
