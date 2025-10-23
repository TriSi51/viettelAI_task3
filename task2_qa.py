import os, re, sys, argparse, json
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict

import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

from rank_bm25 import BM25Okapi
import faiss
import numpy as np

import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

# ---------------------------
# Helpers
# ---------------------------

def read_main_md_files(extracted_dir: Path) -> Dict[str, str]:
    out = {}
    for p in sorted(extracted_dir.iterdir()):
        if p.is_dir():
            md = p / "main.md"
            if md.exists():
                out[p.name] = md.read_text(encoding="utf-8", errors="ignore")
    return out

def linearize_tables_from_markdown(md_text: str) -> str:
    soup = BeautifulSoup(md_text, "lxml")
    linear = []
    for table in soup.find_all("table"):
        headers = []
        thead = table.find("thead")
        if thead:
            tr = thead.find("tr")
            if tr:
                for th in tr.find_all(["th", "td"]):
                    headers.append(th.get_text(" ", strip=True))

        body = table.find("tbody") or table
        for tr in body.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if headers and len(headers) == len(cells):
                pairs = [f"{h}: {c}" for h, c in zip(headers, cells)]
                linear.append(" | ".join(pairs))
            else:
                linear.append(" | ".join(cells))

    if linear:
        return md_text + "\n\n" + "\n".join(f"[TABLE] {ln}" for ln in linear)
    return md_text

def chunk_text(text: str, max_chars: int = 1200, stride: int = 200) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i+max_chars]
        chunks.append(chunk)
        i += max_chars - stride
        if i <= 0:
            break
    return chunks

def build_bm25(corpus_tokens: List[List[str]]) -> BM25Okapi:
    return BM25Okapi(corpus_tokens)

def tokenize_for_bm25(s: str) -> List[str]:
    # Token hoá đơn giản phù hợp văn bản vi/en trộn; có thể thay bằng vncorenlp nếu cần
    return re.findall(r"\w+|[^\w\s]", s.lower(), re.UNICODE)

def embed_texts(model, tokenizer, texts: List[str], device: str, batch_size: int = 64) -> np.ndarray:
    embs = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = model(**inputs)
            x = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            attn = inputs["attention_mask"].unsqueeze(-1)
            x = (x * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1)
            x = torch.nn.functional.normalize(x, p=2, dim=1)
            embs.append(x.detach().cpu().numpy())
    return np.vstack(embs) if embs else np.zeros((0, 768), dtype="float32")

def build_faiss(embs: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs.astype("float32"))
    return index

def rank_fuse(hits_bm25: List[int], hits_dense: List[int], w_bm25=1.0, w_dense=1.0) -> List[int]:
    scores = defaultdict(float)
    for r, idx in enumerate(hits_bm25):
        scores[idx] += w_bm25 / (60 + r)
    for r, idx in enumerate(hits_dense):
        scores[idx] += w_dense / (60 + r)
    return [idx for idx, _ in sorted(scores.items(), key=lambda x: -x[1])]

def softmax_np(x):
    x = np.array(x, dtype=np.float32)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

def nli_prob(model, tokenizer, premise: str, hypothesis: str, device: str, max_len=512) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        inputs = tokenizer(premise, hypothesis, truncation=True, max_length=max_len,
                           padding=True, return_tensors="pt").to(device)
        logits = model(**inputs).logits[0].detach().cpu().numpy()
        labels = [model.config.id2label[i] for i in range(len(logits))]
        probs = softmax_np(logits)
        return dict(zip(labels, probs))

# ---------------------------
# Main
# ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted_dir", required=True, help="Thư mục chứa <pdf_name>/main.md (đầu ra Task 1)")
    ap.add_argument("--question_csv", required=True, help="Đường dẫn question.csv (câu hỏi + 4 lựa chọn)")
    ap.add_argument("--answer_md", required=True, help="File answer.md xuất ra")
    ap.add_argument("--emit_extract_section", action="store_true", help="Ghi kèm ### TASK EXTRACT")
    ap.add_argument("--bm25_topk", type=int, default=8)
    ap.add_argument("--dense_topk", type=int, default=8)
    ap.add_argument("--emb_model", default="BAAI/bge-m3", help="Mặc định: BGE-M3 (đa ngữ, tốt cho tiếng Việt)")
    ap.add_argument("--nli_model", default="MoritzLaurer/xlm-v-base-mnli-xnli", help="Cross-encoder NLI đa ngữ")
    ap.add_argument("--tau_ent", type=float, default=0.50, help="Ngưỡng P(entailment) tối thiểu")
    ap.add_argument("--tau_contra", type=float, default=0.40, help="Ngưỡng P(contradiction) tối đa")
    ap.add_argument("--device", default="auto", choices=["auto","cpu","cuda"], help="auto/cpu/cuda")
    args = ap.parse_args()

    # GPU auto
    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    torch.set_num_threads(max(1, int(os.getenv("OMP_NUM_THREADS", "1"))))
    print(f"[INFO] device={device}")

    extracted_dir = Path(args.extracted_dir)
    pdf2md = read_main_md_files(extracted_dir)
    if not pdf2md:
        print(f"[ERROR] Không tìm thấy <pdf>/main.md trong {extracted_dir}", file=sys.stderr)
        sys.exit(1)

    # ---- Build corpus (chunk) ----
    docs, doc_meta = [], []
    for pdf_name, md in pdf2md.items():
        merged = linearize_tables_from_markdown(md)
        chunks = chunk_text(merged, max_chars=1200, stride=200)
        for j, ch in enumerate(chunks):
            docs.append(ch)
            doc_meta.append((pdf_name, j))
    print(f"[INFO] Corpus chunks: {len(docs)} từ {len(pdf2md)} PDF")

    # ---- BM25 ----
    tokenized = [tokenize_for_bm25(d) for d in docs]
    bm25 = build_bm25(tokenized)

    # ---- Dense embeddings ----
    print("[INFO] Tải model embedding:", args.emb_model)
    tok_emb = AutoTokenizer.from_pretrained(args.emb_model)
    enc_emb = AutoModel.from_pretrained(args.emb_model).to(device)
    dim = enc_emb.config.hidden_size if hasattr(enc_emb.config, "hidden_size") else 768
    doc_embs = embed_texts(enc_emb, tok_emb, docs, device=device, batch_size=64)
    if doc_embs.shape[1] != dim:
        doc_embs = doc_embs.astype("float32")
    index_dense = build_faiss(doc_embs.astype("float32"))

    # ---- NLI model ----
    print("[INFO] Tải NLI model:", args.nli_model)
    tok_nli = AutoTokenizer.from_pretrained(args.nli_model)
    mdl_nli = AutoModelForSequenceClassification.from_pretrained(args.nli_model).to(device)

    # ---- Load questions ----
    df = pd.read_csv(args.question_csv)
    if df.shape[1] < 5:
        print(f"[ERROR] question.csv cần 5 cột (question, A, B, C, D). Thấy {df.shape[1]}", file=sys.stderr)
        sys.exit(1)

    answers_rows = []   # list of (num_correct, list_of_letters)
    for _, row in tqdm(df.iterrows(), total=len(df), desc="QA"):
        q = str(row.iloc[0])
        options = {"A": str(row.iloc[1]), "B": str(row.iloc[2]),
                   "C": str(row.iloc[3]), "D": str(row.iloc[4])}

        # Truy hồi: dùng mỗi question làm query
        tok_q = tokenize_for_bm25(q)
        bm25_scores = bm25.get_scores(tok_q)
        top_bm25 = np.argsort(bm25_scores)[::-1][:args.bm25_topk].tolist()

        q_emb = embed_texts(enc_emb, tok_emb, [q], device=device, batch_size=1)
        sim, idxs = index_dense.search(q_emb.astype("float32"), args.dense_topk)
        top_dense = idxs[0].tolist()

        cand_ids = rank_fuse(top_bm25, top_dense)[: max(args.bm25_topk, args.dense_topk)]
        context = "\n\n".join(docs[i] for i in cand_ids)

        selected = []
        for lab, opt in options.items():
            hyp = f"Khẳng định sau là đúng: {opt}"
            prob = nli_prob(mdl_nli, tok_nli, premise=context, hypothesis=hyp, device=device, max_len=512)
            pl = {k.lower(): v for k, v in prob.items()}
            p_ent = pl.get("entailment", 0.0)
            p_con = pl.get("contradiction", 0.0)
            if p_ent >= args.tau_ent and p_con < args.tau_contra:
                selected.append(lab)

        # Fallback nếu rỗng: lấy lựa chọn có entailment cao nhất
        if not selected:
            best_lab, best_ent = None, -1.0
            for lab, opt in options.items():
                hyp = f"Khẳng định sau là đúng: {opt}"
                prob = nli_prob(mdl_nli, tok_nli, premise=context, hypothesis=hyp, device=device, max_len=512)
                p_ent = {k.lower(): v for k, v in prob.items()}.get("entailment", 0.0)
                if p_ent > best_ent:
                    best_ent, best_lab = p_ent, lab
            if best_lab is not None:
                selected = [best_lab]

        answers_rows.append((len(selected), selected))

    # ---- Write answer.md ----
    out_path = Path(args.answer_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        if args.emit_extract_section:
            f.write("### TASK EXTRACT\n")
            for pdf_name in sorted(pdf2md.keys()):
                f.write(f"# {pdf_name}\n")
                f.write(pdf2md[pdf_name].rstrip() + "\n")

        f.write("\n### TASK QA\n")
        f.write("num_correct,answers\n")
        for num_ok, labs in answers_rows:
            if not labs:
                f.write("0,\n")
                continue
            if len(labs) == 1:
                # ví dụ: 1,A
                f.write(f"{num_ok},{labs[0]}\n")
            else:
                # ví dụ: 2,"A,C"
                joined = ",".join(labs)
                f.write(f'{num_ok},"{joined}"\n')

    print(f"[OK] Wrote {out_path}")

if __name__ == "__main__":
    main()

