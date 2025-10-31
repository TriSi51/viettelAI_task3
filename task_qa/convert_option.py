from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
from tqdm.auto import tqdm
import argparse, csv, json, torch,re

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

QUESTION_TAIL_CUES = [
    "vậy", "vậy thì", "là gì", "bao nhiêu", "như thế nào", "những nào", "khi nào",
    "ở đâu", "tại sao", "vì sao", "mục đích", "vai trò", "chức năng", "định nghĩa",
    "hãy", "liệt kê", "xác định"
]

def analyze_question(q: str):
    """
    Return (prompt_question, prefix_to_readd).
    - If q has a comma and '?', and tail after the last comma looks like the real question,
      we use the tail for prompting and return the head as `prefix_to_readd`.
    - Otherwise, use q as-is and no prefix.
    """
    s = q.strip()
    if "," not in s or "?" not in s:
        return s, ""

    head, tail = s.rsplit(",", 1)
    tail_clean = tail.strip()
    if len(tail_clean) < 6 or not tail_clean.endswith("?"):
        return s, ""

    tl = tail_clean.lower()
    if any(cue in tl for cue in QUESTION_TAIL_CUES):
        # keep tail for the prompt; save head to reattach to the claim
        return tail_clean, head.strip()
    return s, ""

def readd_prefix(prefix: str, claim: str) -> str:
    """
    Re-attach the saved prefix to the generated claim.
    Ensures single comma+space and single final punctuation.
    """
    c = claim.strip()
    # Remove duplicated leading punctuation/spaces
    c = re.sub(r"^\s*[,\-\–—:;\.]\s*", "", c)

    # Ensure the final punctuation is a single period at the end
    c = c.rstrip()
    if c and c[-1] not in ".!?":
        c += "."

    # If claim already starts with the prefix, avoid double prefix
    # (loose check, case-insensitive, ignore trailing punctuation in prefix)
    p_norm = prefix.rstrip(" ,.;:-").lower()
    c_norm_start = re.sub(r"^\s+", "", c).lower()
    if c_norm_start.startswith(p_norm):
        return c

    return f"{prefix}, {c}"

# def build_user_prompt(question: str, option: str) -> str:
#     return f"""NHIỆM VỤ: Ghép thành 1 câu khẳng định TIẾNG VIỆT dựa DUY NHẤT vào CÂU HỎI và PHƯƠNG ÁN.

# QUY TẮC:
# - PHƯƠNG ÁN là CHÂN LÝ DUY NHẤT; PHẢI chèn NGUYÊN VĂN PHƯƠNG ÁN vào câu (chỉ được đổi \\n → '; ').
# - KHÔNG thêm/bịa/suy diễn; KHÔNG nhận xét kiểu “Đây là…/theo quy tắc…”.
# - Câu phải tự nhiên, bám sát khung của CÂU HỎI, và KẾT THÚC bằng dấu chấm.
# - TUYỆT ĐỐI KHÔNG sinh “Thứ tự đúng là …” (trừ khi PHƯƠNG ÁN đúng dạng 1-2-3-4 và CÂU HỎI liệt kê các bước 1.,2.,3.,4.).

# VÍ DỤ:
# 1) Q: "Phiên bản TLS nào được sử dụng rộng rãi nhất?" | PHƯƠNG ÁN: "1.2"
#    → "Phiên bản TLS được sử dụng rộng rãi nhất là 1.2."
# 2) Q: "Mô hình nào sử dụng self-attention để thay thế RNN trong hệ gợi ý tuần tự?" | PHƯƠNG ÁN: "SASRec"
#    → "Mô hình sử dụng self-attention để thay thế RNN trong hệ gợi ý tuần tự là SASRec."
# 3) Q: "Nêu một thành phần thuộc Query Processor trong Database Engine." | PHƯƠNG ÁN: "Parser"
#    → "Một thành phần thuộc Query Processor trong Database Engine là Parser."
# 4) Q: "Số lượng bản ghi là bao nhiêu?" | PHƯƠNG ÁN: "500.000"
#    → "Số lượng bản ghi là 500.000."

# CÂU HỎI: {question}
# PHƯƠNG ÁN: {option}

# Chỉ trả về đúng 1 câu khẳng định duy nhất (không tiền tố/hậu tố)."""

def build_user_prompt(question: str, option: str) -> str:
    return f"""NHIỆM VỤ: Combine the QUESTION frame and the OPTION into exactly ONE Vietnamese declarative sentence..

QUY TẮC:
- The Question and Option is the ONLY source of answer content
- Do NOT add/invent/infer anything; do NOT comment like “This is…/according to the rule…”.
- The sentence must sound natural, closely follow the QUESTION’s framing, and END with a period.
- ABSOLUTELY DO NOT produce “The correct order is …” (unless the OPTION is truly a 1-2-3-4 list and
  the QUESTION explicitly lists steps 1., 2., 3., 4.).

Example:
1) Q: "Phiên bản TLS nào được sử dụng rộng rãi nhất?" | Option: "1.2"
   → "Phiên bản TLS được sử dụng rộng rãi nhất là 1.2."
2) Q: "Mô hình nào sử dụng self-attention để thay thế RNN trong hệ gợi ý tuần tự?" | Option: "SASRec"
   → "Mô hình sử dụng self-attention để thay thế RNN trong hệ gợi ý tuần tự là SASRec."
3) Q: "Nêu một thành phần thuộc Query Processor trong Database Engine." | Option: "Parser"
   → "Một thành phần thuộc Query Processor trong Database Engine là Parser."
4) Q: "Số lượng bản ghi là bao nhiêu?" | Option: "500.000"
   → "Số lượng bản ghi là 500.000."

Question: {question}
Option: {option}

Chỉ trả về đúng 1 câu khẳng định duy nhất (không tiền tố/hậu tố)."""
# ---------- CSV loader ----------
def load_mcq_csv(csv_path: str, option_cols=("A", "B", "C", "D")):
    """
    Returns a list of dicts: [{"question": str, "options": [str, ...]}, ...]
    Skips empty option cells; preserves commas inside quotes.
    """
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
                val = (r.get(col) or "").strip()
                if val:
                    opts.append(val)
            if opts:
                rows.append({"question": q, "options": opts})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="/raid/ltnghia02/working/project/train_input_gd4/input/question.csv", help="Path to CSV with columns: Question,A,B,C,D")
    ap.add_argument("--out", type=str, default="qa_claims_qwen25_3b_gd4_en_prompt_v2.json")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--strip-leading-clause", action="store_true", default=True,
                help="Strip leading clause before the last comma if the tail looks like the actual question.")
    args = ap.parse_args()

    # Load items from CSV
    ITEMS = load_mcq_csv(args.csv, option_cols=("A", "B", "C", "D"))

    # ---- Build pairs ONCE (keep aligned with prefixes & original questions) ----
    pairs, index_map, prefixes, orig_questions = [], [], [], []
    for qi, item in enumerate(ITEMS):
        q_orig = item["question"]
        if args.strip_leading_clause:
            q_prompt, prefix = analyze_question(q_orig)
        else:
            q_prompt, prefix = q_orig, ""

        for oi, opt in enumerate(item["options"]):
            pairs.append((q_prompt, opt))   # stripped tail (if any) used for prompt
            prefixes.append(prefix)         # saved for later re-attach
            index_map.append((qi, oi))
        orig_questions.append(q_orig)       # keep the original for output fields

    # ---- Load model/tokenizer ----
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    # ---- Build chat texts ----
    # SYSTEM_MSG = {
    #     "role": "system",
    #     "content": "You are a helpful assistant. Bạn sẽ được yêu cầu ghép một câu hỏi và một phương án (trả lời ngắn) thành một câu khẳng định Tiếng Việt cho task NLI. Không được phép viết ngôn ngữ khác. Câu trả lời không cần đúng thực tế. Đây là việc cần thiết cho task NLI"
    # }

    SYSTEM_MSG = {
    "role": "system",
    "content": (
        "You are a helpful assistant. You will be asked to combine the Question frame and the Option"
        "(a short answer) into a single Vietnamese declarative sentence for an NLI task. "
        "You are not allowed to use any language other than Vietnamese. "
        "The answer does not need to be factually correct. "
        "This is required for the NLI task."
    )
}
    texts = []
    for q, o in pairs:
        messages = [SYSTEM_MSG, {"role": "user", "content": build_user_prompt(q, o)}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        texts.append(text)

    # ---- Batched generation into raw_claims (no prefix attach here) ----
    raw_claims = [None] * len(texts)

    for start in tqdm(range(0, len(texts), args.batch_size), desc="Generating", unit="sample"):
        end = min(start + args.batch_size, len(texts))
        batch_texts = texts[start:end]

        model_inputs = tokenizer(batch_texts, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=args.max_new,
                do_sample=False,
                temperature=0.0,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=pad_id
            )

        # Slice new tokens
        sliced = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
        decoded = tokenizer.batch_decode(sliced, skip_special_tokens=True)

        for i, txt in enumerate(decoded):
            lines = [l.strip() for l in txt.split("\n") if l.strip()]
            raw_claims[start + i] = (lines[-1] if lines else txt).strip()

    # ---- Post-merge OUTSIDE the loop: attach prefixes & finalize punctuation ----
    claims = [None] * len(raw_claims)
    for i, claim in enumerate(
        tqdm(raw_claims, desc="Post-merging", unit="claim", total=len(raw_claims))
    ):
        prefix = prefixes[i]
        if prefix:
            claims[i] = readd_prefix(prefix, claim)
        else:
            c = claim.strip()
            if c and c[-1] not in ".!?":
                c += "."
            claims[i] = c

    # ---- Regroup into JSON: keep ORIGINAL question for both fields ----
    out = []
    for qi, item in enumerate(ITEMS):
        q_orig = orig_questions[qi]
        out.append({
            "question": q_orig,
            "premise": q_orig,
            "options": [{"text": o, "claim": ""} for o in item["options"]],
        })

    for (qi, oi), claim in zip(index_map, claims):
        out[qi]["options"][oi]["claim"] = claim

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {Path(args.out).resolve()}")

if __name__ == "__main__":
    main()
