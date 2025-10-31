#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-sample pipeline with English outputs:
VI --(envit5)--> EN --(LLM verbatim MERGE)--> EN --(envit5)--> VI

Output JSON includes:
- question_en
- per-option: text_en, claim_en (merged EN), claim_vi (final VI)
- NO [OPT] placeholder; we use strict instructions + post-checks instead.

IMPORTANT: We explicitly tell the LLM:
- "Verbatim concatenate/merge" the QUESTION frame and OPTION.
- Do NOT evaluate truth; the sentence may be incorrect.
- Copy OPTION verbatim; no paraphrase/additions.
"""

import argparse, json, re, unicodedata
from pathlib import Path
import torch
from transformers import (
    AutoModelForSeq2SeqLM, AutoTokenizer,                # envit5
    AutoModelForCausalLM, AutoTokenizer as CausalTok     # Qwen (English merge)
)

ENVI_T5 = "VietAI/envit5-translation"
LLM_NAME = "Qwen/Qwen2.5-3B-Instruct"

# ----------------- utils -----------------
LANG_TAG_RE = re.compile(r'^\s*(en|vi)\s*:\s*', flags=re.IGNORECASE)

def strip_lang_tag(s: str) -> str:
    return LANG_TAG_RE.sub("", s).strip()

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def ensure_period(s: str) -> str:
    s = s.rstrip()
    return s if (not s or s[-1] in ".!?") else (s + ".")

def includes(a: str, b: str) -> bool:
    return norm(a).casefold() in norm(b).casefold()

def vi_quick_fix(s: str) -> str:
    # Add more replacements if you see other leaks
    return s.replace("atau", "hoặc")

def dedup_option_once(sent: str, option: str) -> str:
    """If option appears twice back-to-back (with optional punctuation), keep one."""
    s = norm(sent)
    opt = norm(option)
    pattern = re.compile(re.escape(opt) + r'(?:\s*[,\.;:]\s*|\s+)' + re.escape(opt), flags=re.IGNORECASE)
    s = pattern.sub(opt, s)
    return s

def analyze_question(q: str):
    # Keep simple for this sample
    return q, ""

def readd_prefix(prefix: str, claim: str) -> str:
    c = claim.strip()
    c = re.sub(r"^\s*[,\-\–—:;\.]\s*", "", c)
    c = ensure_period(c)
    if not prefix:
        return c
    p_norm = prefix.rstrip(" ,.;:-").lower()
    c_norm_start = re.sub(r"^\s+", "", c).lower()
    if c_norm_start.startswith(p_norm):
        return c
    return f"{prefix}, {c}"

# ----------------- translation (VI <-> EN) -----------------
class ViEnTranslator:
    def __init__(self, model_name=ENVI_T5, device=None):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).eval()
        self.model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @torch.no_grad()
    def vi2en(self, text: str) -> str:
        enc = self.tok([text], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=128, do_sample=False)
        return strip_lang_tag(self.tok.decode(out[0], skip_special_tokens=True).strip())

    @torch.no_grad()
    def en2vi(self, text: str) -> str:
        enc = self.tok([text], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=128, do_sample=False)
        return strip_lang_tag(self.tok.decode(out[0], skip_special_tokens=True).strip())

# ----------------- English "verbatim merge" (NO placeholder) -----------------
def build_en_prompt(question_en: str, option_en: str) -> str:
    return f"""TASK: Combine the QUESTION frame and the OPTION into exactly ONE English declarative sentence.

    RULES (strict):
    - This is a mechanical combine for data generation, NOT a factual task. Do not judge correctness.
    - The OPTION is the ONLY source of answer content and MUST be copied EXACTLY AS WRITTEN
    (preserve casing/punctuation; the ONLY allowed change is converting newlines to '; ').
    - Use ONLY words from the QUESTION frame and the OPTION. Do NOT add, infer, or paraphrase anything.
    - The final sentence must be natural, follow the QUESTION's framing, and END with a period.
    - Output EXACTLY ONE declarative sentence (no prefix/suffix, no bullets, no explanations, no questions).
    - Do NOT produce patterns like “The correct order is …” unless the QUESTION explicitly lists steps 1., 2., 3., 4.
    - The OPTION must appear exactly once in the final sentence.

    EXAMPLES:
    1) Q: "Which TLS version is most widely used?" | OPTION: "1.2"
    → "The TLS version that is most widely used is 1.2."
    2) Q: "Which model replaces RNN with self-attention in sequential recommendation?" | OPTION: "SASRec"
    → "The model that replaces RNN with self-attention in sequential recommendation is SASRec."
    3) Q: "Name one component of the Query Processor in a Database Engine." | OPTION: "Parser"
    → "One component of the Query Processor in a Database Engine is Parser."
    4) Q: "How many records are there?" | OPTION: "500,000"
    → "The number of records is 500,000."

    QUESTION: {question_en}
    OPTION (copy exactly): {option_en}

    Return exactly one declarative sentence (no prefix/suffix)."""

@torch.no_grad()
def merge_in_english(llm, llm_tok, question_en: str, option_en: str, max_new_tokens=96) -> str:
    sys_msg = {
    "role": "system",
    "content": (
        "You are a careful assistant. You will be asked to COMBINE a QUESTION and an OPTION "
        "into exactly one English declarative sentence for an NLI dataset. "
        "Do NOT judge correctness; the sentence may be factually wrong. "
        "Do NOT use any language other than English."
    )
}
    user_msg = {"role": "user", "content": build_en_prompt(question_en, option_en)}
    text = llm_tok.apply_chat_template([sys_msg, user_msg], tokenize=False, add_generation_prompt=True)

    inputs = llm_tok([text], return_tensors="pt").to(llm.device)
    if llm_tok.pad_token_id is None:
        llm_tok.pad_token = llm_tok.eos_token

    out = llm.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        eos_token_id=llm_tok.eos_token_id,
        pad_token_id=llm_tok.pad_token_id,
    )
    gen = llm_tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    # take first non-empty line
    sent = next((l.strip() for l in gen.split("\n") if l.strip()), gen.strip())

    # Post-guards:
    # 1) Ensure OPTION is present; if not, append it verbatim to end.
    # if not includes(option_en, sent):
    #     sent = sent.rstrip()
    #     if sent and sent[-1] not in ".!?":
    #         sent += "."
    #     sent = f"{sent[:-1]} {option_en}."

    # 2) Strip accidental lang tags and deduplicate option if repeated
    sent = strip_lang_tag(sent)
    # sent = dedup_option_once(sent, option_en)
    # 3) Normalize spacing + final period
    sent = ensure_period(norm(sent))
    return sent  # claim_en

def replace_vi_option_span(claim_vi: str, option_vi: str, option_en: str, translator: ViEnTranslator) -> str:
    claim_vi = norm(claim_vi)
    option_vi = norm(option_vi)
    if includes(option_vi, claim_vi):
        return ensure_period(claim_vi)
    # Translate EN option back to VI and swap that span for the original VI option
    opt_vi_bt = norm(translator.en2vi(option_en))
    if includes(opt_vi_bt, claim_vi):
        pattern = re.compile(re.escape(opt_vi_bt), flags=re.IGNORECASE)
        claim_vi = pattern.sub(option_vi, claim_vi)
    return ensure_period(claim_vi)

def process_one_pair(question_vi: str, option_vi: str, t: ViEnTranslator, llm, llm_tok):
    """
    Returns:
      dict with option_en, claim_en, claim_vi
    """
    # VI -> EN (strip any 'en:' / 'vi:' tags)
    q_en   = t.vi2en(question_vi)
    opt_en = t.vi2en(option_vi)

    # VERBATIM MERGE in English (no placeholder)
    claim_en = merge_in_english(llm, llm_tok, q_en, opt_en)

    # EN -> VI
    claim_vi = t.en2vi(claim_en)
    claim_vi = vi_quick_fix(claim_vi)
    # claim_vi = replace_vi_option_span(claim_vi, option_vi, opt_en, t)

    # Last resort: guarantee inclusion in VI
    if not includes(option_vi, claim_vi):
        claim_vi = ensure_period(f"{claim_vi} {option_vi}")

    return {
        "option_en": opt_en,
        "claim_en": claim_en,
        "claim_vi": ensure_period(claim_vi)
    }, q_en  # return q_en so caller stores it once

# ----------------- main (your single sample) -----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="single_sample_out_verbatim_merge.json")
    args = parser.parse_args()

    sample = {
      "question": "Tại sao cần bật đèn xin đường bên phải khi bắt đầu ghép xe dọc hoặc ngang vào nơi đỗ?",
      "premise":  "Tại sao cần bật đèn xin đường bên phải khi bắt đầu ghép xe dọc hoặc ngang vào nơi đỗ?",
      "options": [
        { "text": "Để tăng độ sáng khi quan sát gương chiếu hậu.", "claim": "" },
        { "text": "Để báo hiệu cho các phương tiện khác biết ý định đỗ xe.", "claim": "" },
        { "text": "Để kiểm tra an toàn hông xe bên trái.", "claim": "" },
        { "text": "Để điều chỉnh vô lăng dễ dàng hơn.", "claim": "" }
      ]
    }

    # Load models
    t = ViEnTranslator(ENVI_T5)
    llm_tok = CausalTok.from_pretrained(LLM_NAME)
    llm     = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype="auto", device_map="auto").eval()
    if llm_tok.pad_token_id is None:
        llm_tok.pad_token = llm_tok.eos_token

    q_vi = sample["question"]
    q_prompt, prefix = analyze_question(q_vi)

    out_opts = []
    question_en_once = None
    for opt in sample["options"]:
        vi_text = opt["text"]
        info, q_en = process_one_pair(q_prompt, vi_text, t, llm, llm_tok)
        if question_en_once is None:
            question_en_once = q_en  # same for all options
        claim_vi = readd_prefix(prefix, info["claim_vi"])
        out_opts.append({
            "text_vi": vi_text,
            "text_en": info["option_en"],
            "claim_en": info["claim_en"],
            "claim_vi": claim_vi
        })

    result = {
        "question_vi": sample["question"],
        "question_en": question_en_once,
        "premise_vi":  sample["premise"],
        "premise_en":  question_en_once,  # same as question here
        "options":  out_opts
    }

    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {Path(args.out).resolve()}")

if __name__ == "__main__":
    main()
