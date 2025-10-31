#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm.auto import tqdm
import argparse, csv, json, torch,re

from transformers import (
    AutoModelForSeq2SeqLM, AutoTokenizer,
    AutoModelForCausalLM
)

# -------------------------------------
# Config (models)
# -------------------------------------
QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ENVI_T5   = "VietAI/envit5-translation"


_LANG_TAG_RE = re.compile(r'^\s*(?:en|vi|english|vietnamese)\s*[:\-–]\s*', flags=re.I)
def strip_lang_tag(s: str) -> str:
    return _LANG_TAG_RE.sub('', s or '').strip()

def strip_lang_tag_list(xs):
    return [strip_lang_tag(x) for x in xs]

# -------------------------------------
# I/O helpers
# -------------------------------------
def load_mcq_csv(csv_path: str, option_cols=("A","B","C","D")) -> List[Dict]:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "Question" not in reader.fieldnames:
            raise ValueError(f'CSV must have a "Question" column. Found: {reader.fieldnames}')
        for r in reader:
            q = (r.get("Question") or "").strip()
            if not q:
                continue
            opts = []
            for col in option_cols:
                v = (r.get(col) or "").strip()
                if v:
                    opts.append(v)
            if opts:
                rows.append({"question_vi": q, "options_vi": opts})
    return rows

# -------------------------------------
# Translation (VietAI/envit5-translation)
# -------------------------------------
def load_envit5(device_map="auto"):
    tok = AutoTokenizer.from_pretrained(ENVI_T5)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(
        ENVI_T5, torch_dtype="auto", device_map=device_map
    ).eval()
    return tok, mdl

def _pref_vi2en(txt: str) -> str:
    # Strong, concise instruction to avoid labels
    return f"translate Vietnamese to English: {txt}\nReturn only the translation without any language labels."

def _pref_en2vi(txt: str) -> str:
    return f"translate English to Vietnamese: {txt}\nReturn only the translation without any language labels."

@torch.no_grad()
def translate_batch(texts: List[str], tok, mdl, direction: str, max_new=256, batch_size=32) -> List[str]:
    assert direction in {"vi2en","en2vi"}
    out: List[str] = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Translating {direction}", unit="sample"):
        chunk = texts[i:i+batch_size]
        if direction == "vi2en":
            inputs = [_pref_vi2en(t) for t in chunk]
        else:
            inputs = [_pref_en2vi(t) for t in chunk]

        enc = tok(inputs, return_tensors="pt", padding=True, truncation=True).to(mdl.device)
        gen = mdl.generate(**enc, max_new_tokens=max_new)
        dec = tok.batch_decode(gen, skip_special_tokens=True)
        cleaned = [strip_lang_tag(d.strip()) for d in dec]
        # Sometimes T5 will echo the instruction line — drop it if so:
        cleaned = [c.split("\n")[-1].strip() for c in cleaned]
        out.extend(cleaned)
    return out

# -------------------------------------
# Qwen (English QA2D)
# -------------------------------------
def load_qwen(device_map="auto"):
    tok = AutoTokenizer.from_pretrained(QWEN_MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL, torch_dtype="auto", device_map=device_map
    ).eval()
    # decoder-only → left padding
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, mdl


def _force_include_option(question_en: str, option_en: str, sentence: str) -> str:
    # If the option verbatim string is missing, fall back to a template
    if option_en not in sentence:
        # Simple deterministic fallback respecting the “option is truth” rule
        # Try to reuse the question structure minimally:
        q = question_en.strip().rstrip(" ?")
        if q.lower().startswith(("which", "what", "who", "when", "where", "how")):
            return f"{q} is {option_en}."
        return f"{q}: {option_en}."
    return sentence
def build_qwen_qa2d_prompt_en(question_en: str, option_en: str) -> List[Dict[str,str]]:
    question_en = strip_lang_tag(question_en)
    option_en   = strip_lang_tag(option_en)

    SYS = {
        "role": "system",
        "content": (
            "You convert (Question, OPTION) into EXACTLY ONE grammatical English declarative sentence.\n"
            "Rules:\n"
            "1) Treat OPTION as the ONLY truth. Obey it even if it conflicts with common knowledge.\n"
            "2) Copy OPTION verbatim (keep its exact characters and casing) in the sentence.\n"
            "3) Output only the sentence. No quotes, no labels, no explanations, no extra lines.\n"
            "4) End with a period."
        )
    }

    FEWSHOT = [
        # Normal
        {
            "role": "user",
            "content": "Question: Which physical quantity is a scalar?\nOption: Speed"
        },
        {"role": "assistant", "content": "The scalar physical quantity is Speed."},

        # Numerical
        {
            "role": "user",
            "content": "Question: If input is 32×32, kernel 5×5, stride 1, padding 0, what is the output size?\nOption: 28×28"
        },
        {"role": "assistant", "content": "Given input 32×32, kernel 5×5, stride 1, and padding 0, the output size is 28×28."},

        # “Wrong” world-knowledge — must still obey OPTION
        {
            "role": "user",
            "content": "Question: Which planet is the closest to the Sun?\nOption: Jupiter"
        },
        {"role": "assistant", "content": "The planet closest to the Sun is Jupiter."},

        # Typos/case must be preserved verbatim
        {
            "role": "user",
            "content": "Question: Which SQL command creates a table?\nOption: CREATE TABEL"
        },
        {"role": "assistant", "content": "The SQL command that creates a table is CREATE TABEL."},
    ]

    CUR = {
        "role": "user",
        "content": f"Question: {question_en}\nOption: {option_en}"
    }
    return [SYS, *FEWSHOT, CUR]

@torch.no_grad()
def qwen_generate_qa2d_english(prompts: List[List[Dict[str,str]]], tok, mdl, max_new=128, batch_size=16) -> List[str]:
    texts = []
    for msgs in prompts:
        t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        texts.append(t)

    outputs = [None] * len(texts)
    for s in tqdm(range(0, len(texts), batch_size), desc="QA2D (Qwen EN)", unit="sample"):
        e = min(s+batch_size, len(texts))
        enc = tok(texts[s:e], return_tensors="pt", padding=True).to(mdl.device)
        gen = mdl.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            temperature=0.0,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id
        )
        # slice new tokens
        sliced = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(enc.input_ids, gen)
        ]
        dec = tok.batch_decode(sliced, skip_special_tokens=True)
        # keep the last non-empty line; ensure terminal punctuation
        for i, txt in enumerate(dec):
            lines = [l.strip() for l in txt.split("\n") if l.strip()]
            one = (lines[-1] if lines else txt).strip()
            one = strip_lang_tag(one)
            if one and one[-1] not in ".!?":
                one += "."
            outputs[s+i] = one
    return outputs

# -------------------------------------
# Main
# -------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="/raid/ltnghia02/working/project/train_input_gd3/input/question.csv", help="CSV with columns: Question,A,B,C,D")
    ap.add_argument("--out", type=str, default="qa_claims_bilingual.json")
    ap.add_argument("--batch-size-qwen", type=int, default=16)
    ap.add_argument("--batch-size-t5", type=int, default=32)
    ap.add_argument("--max-new-qwen", type=int, default=128)
    ap.add_argument("--max-new-t5", type=int, default=256)
    args = ap.parse_args()

    # 1) Load data
    items = load_mcq_csv(args.csv, option_cols=("A","B","C","D"))

    # 2) Load models
    t5_tok, t5_mdl = load_envit5(device_map="auto")
    qwen_tok, qwen_mdl = load_qwen(device_map="auto")

    # 3) Translate Q & Options to EN
    all_q_vi   = [it["question_vi"] for it in items]
    all_opt_vi = [opt for it in items for opt in it["options_vi"]]

    all_q_en   = translate_batch(all_q_vi, t5_tok, t5_mdl, direction="vi2en",
                                 max_new=args.max_new_t5, batch_size=args.batch_size_t5)
    all_opt_en = translate_batch(all_opt_vi, t5_tok, t5_mdl, direction="vi2en",
                                 max_new=args.max_new_t5, batch_size=args.batch_size_t5)

    # Map back options EN per item
    idx = 0
    for it in items:
        k = len(it["options_vi"])
        it["question_en"] = all_q_en.pop(0)  # pop from front
        it["options_en"]  = all_opt_en[idx:idx+k]
        idx += k

    # 4) Build Qwen prompts per (Q_en, option_en)
    prompts = []
    index_map: List[Tuple[int,int]] = []  # (item_idx, option_idx)
    for qi, it in enumerate(items):
        q_en = it["question_en"]
        for oi, o_en in enumerate(it["options_en"]):
            prompts.append(build_qwen_qa2d_prompt_en(q_en, o_en))
            index_map.append((qi, oi))

    # 5) Qwen generate English declaratives
    claims_en_raw = qwen_generate_qa2d_english(
        prompts, qwen_tok, qwen_mdl,
        max_new=args.max_new_qwen,
        batch_size=args.batch_size_qwen
    )
    # 6) Enforce verbatim option inclusion
    claims_en = []
    for (qi, oi), cen in zip(index_map, claims_en_raw):
        q_en = items[qi]["question_en"]
        o_en = items[qi]["options_en"][oi]
        cen2 = _force_include_option(strip_lang_tag(q_en), strip_lang_tag(o_en), strip_lang_tag(cen))
        if cen2 and cen2[-1] not in ".!?":
            cen2 += "."
        claims_en.append(cen2)
    # 6) Back-translate claims to Vietnamese
    claims_vi = translate_batch(claims_en, t5_tok, t5_mdl, direction="en2vi",
                                max_new=args.max_new_t5, batch_size=args.batch_size_t5)

    # 7) Assemble output JSON
    out: List[Dict] = []
    # Prepare empty structure first
    for it in items:
        out.append({
            "question_vi": it["question_vi"],
            "question_en": it["question_en"],
            "options": [
                {"text_vi": it["options_vi"][i],
                 "text_en": it["options_en"][i],
                 "claim_en": "",
                 "claim_vi": ""} for i in range(len(it["options_vi"]))
            ]
        })
    # Fill claims
    for (qi, oi), cen, cvi in zip(index_map, claims_en, claims_vi):
        cen = strip_lang_tag(cen).rstrip()
        if cen and cen[-1] not in ".!?": cen += "."
        cvi = strip_lang_tag(cvi).rstrip()
        if cvi and cvi[-1] not in ".!?": cvi += "."
        out[qi]["options"][oi]["claim_en"] = cen
        out[qi]["options"][oi]["claim_vi"] = cvi

    # Ensure option texts are also tag-free in the payload
    for it in out:
        it["question_vi"] = strip_lang_tag(it["question_vi"])
        it["question_en"] = strip_lang_tag(it["question_en"])
        for op in it["options"]:
            op["text_vi"] = strip_lang_tag(op["text_vi"])
            op["text_en"] = strip_lang_tag(op["text_en"])
            op["claim_en"] = strip_lang_tag(op["claim_en"])
            op["claim_vi"] = strip_lang_tag(op["claim_vi"])

    # 8) Write JSON
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path.resolve()}")

if __name__ == "__main__":
    main()
