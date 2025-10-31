#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Retrieval-only (restricted sentences):
1) Retrieve top blocks for the question
2) Split ONLY those blocks into sentences
3) For each option/claim, select top-5 sentences from that restricted pool

Outputs per question in JSONL. No NLI, pure retrieval.
(Optimized) Sentence subset is encoded & BM25-indexed ONCE per question and reused for all options.
"""

from __future__ import annotations
import argparse, json, math, re, sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter
from html import unescape
import numpy as np

# tqdm
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **kwargs): return x  # fallback

# Optional ML deps
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

# --------- BGE-m3 prompts (used only when dense_model == BAAI/bge-m3) ----------
BGE_QUERY_PROMPT   = "Represent this sentence for searching relevant passages: "
BGE_PASSAGE_PROMPT = "Represent this sentence for retrieval: "

def maybe_apply_bge_prompt(texts: List[str], is_query: bool, using_bge: bool) -> List[str]:
    if not using_bge:
        return texts
    pref = BGE_QUERY_PROMPT if is_query else BGE_PASSAGE_PROMPT
    return [pref + t for t in texts]

# ---------------------------------
# Tokenization (Vietnamese-friendly)
# ---------------------------------
_DIAC_RE = r"àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ"

def vi_tokens(s: str) -> List[str]:
    s = unescape(str(s)).lower()
    s = re.sub(fr"[^a-z0-9{_DIAC_RE}\.\-/_:%]", " ", s)
    toks = [t for t in s.split() if len(t) >= 2]
    return toks

# -------------------------
# Simple BM25 (no external dep)
# -------------------------
@dataclass
class BM25Doc:
    doc_id: int
    text: str
    tokens: List[str]

class BM25Index:
    def __init__(self, docs: List[str], desc: str = "Indexing (BM25)"):
        self.docs: List[BM25Doc] = []
        self.df: Counter = Counter()
        self.inv: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for i, t in enumerate(tqdm(docs, desc=desc, unit="doc")):
            toks = vi_tokens(t)
            self.docs.append(BM25Doc(i, t, toks))
            freq = Counter(toks)
            for term, c in freq.items():
                self.df[term] += 1
                self.inv[term].append((i, c))
        self.N = len(self.docs)
        self.avgdl = sum(len(d.tokens) for d in self.docs) / max(1, self.N)
        self.k1, self.b = 1.5, 0.75

    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        if n == 0:
            return 0.0
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query: str, topk: int = 20) -> List[Tuple[int, float]]:
        q_toks = vi_tokens(query)
        scores = defaultdict(float)
        for term in set(q_toks):
            postings = self.inv.get(term, [])
            idf = self._idf(term)
            for doc_id, f in postings:
                dl = len(self.docs[doc_id].tokens)
                K = self.k1 * (1 - self.b + self.b * dl / max(1, self.avgdl))
                scores[doc_id] += idf * (f * (self.k1 + 1)) / (f + K)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:topk]

# -------------------------
# Markdown ingestion
# -------------------------
@dataclass
class Block:
    uid: str
    pdf: str
    kind: str      # 'para' | 'table' | 'tabrow'
    text: str
    meta: dict

@dataclass
class Sent:
    sid: str        # e.g., "<block_uid>#s<idx>"
    pdf: str
    kind: str
    block_uid: str
    text: str
    meta: dict

PDF_HINT_RE = re.compile(r'\b(public[_ ]?\d{3,})\b', flags=re.I)

def extract_pdf_hint(text: str) -> Optional[str]:
    m = PDF_HINT_RE.search(text or "")
    if not m:
        return None
    name = m.group(1)
    return name.replace(" ", "").replace("_", "").lower()

def _iter_pdf_dirs(md_root: Path):
    pdf_dirs = sorted(md_root.glob("*/"))
    for d in tqdm(pdf_dirs, desc="Scanning Markdown folders", unit="dir"):
        yield d

def read_all_markdown(md_root: Path) -> List[Block]:
    import bs4
    blocks: List[Block] = []
    uid_counter = 0
    found_files = 0
    for pdf_dir in _iter_pdf_dirs(md_root):
        pdf_name = pdf_dir.name
        main_md = pdf_dir / "main.md"
        if not main_md.exists():
            alts = list(pdf_dir.glob("[Mm][Aa][Ii][Nn].[Mm][Dd]")) + list(pdf_dir.glob("[Mm][Aa][Ii][Nn].[Mm][Aa][Rr][Kk][Dd][Oo][Ww][Nn]"))
            if alts:
                main_md = alts[0]
            else:
                continue
        try:
            raw = main_md.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"[scanner] Failed to read {main_md}: {e}", file=sys.stderr)
            continue
        found_files += 1

        # Remove tables from paragraph-only view
        soup = bs4.BeautifulSoup(raw, "lxml")
        for t in soup.find_all("table"):
            t.replace_with(" ")
        text_no_tables = soup.get_text("\n", strip=False)

        paragraph_chunks = [p.strip() for p in re.split(r"\n{2,}", text_no_tables) if p.strip()]
        for p in tqdm(paragraph_chunks, desc=f"Paragraphs in {pdf_name}", leave=False, unit="para"):
            uid_counter += 1
            blocks.append(Block(
                uid=f"{pdf_name}::b{uid_counter}",
                pdf=pdf_name,
                kind="para",
                text=p,
                meta={"source": str(main_md)}
            ))

        # Extract tables (whole + rows)
        soup2 = bs4.BeautifulSoup(raw, "lxml")
        tables = soup2.find_all("table")
        for tbl in tqdm(tables, desc=f"Tables in {pdf_name}", leave=False, unit="tbl"):
            tbl_text = tbl.get_text(" ", strip=True)
            uid_counter += 1
            base_uid = f"{pdf_name}::b{uid_counter}"
            blocks.append(Block(
                uid=base_uid,
                pdf=pdf_name,
                kind="table",
                text=tbl_text,
                meta={"html": str(tbl)[:2000], "source": str(main_md)}
            ))
            rows = tbl.find_all("tr")
            for r_idx, tr in enumerate(tqdm(rows, desc=f"Rows in {pdf_name}", leave=False, unit="row")):
                row_text = " ".join(td.get_text(" ", strip=True) for td in tr.find_all(["td","th"]))
                if not row_text.strip():
                    continue
                uid_counter += 1
                blocks.append(Block(
                    uid=f"{base_uid}-r{r_idx}",
                    pdf=pdf_name,
                    kind="tabrow",
                    text=row_text,
                    meta={"row": r_idx, "source": str(main_md)}
                ))

    if found_files == 0:
        print(f"[scanner] No 'main.md' found under {md_root}.", file=sys.stderr)
        print(f"[scanner] Example: {md_root}/Public_001/main.md", file=sys.stderr)
    return blocks

# -------------------------
# Sentence splitting
# -------------------------
_SENT_SPLIT_RE = re.compile(r'(?<=[\.\?\!\…]|[。！？])\s+|\n+')

def split_into_sentences(text: str) -> List[str]:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s and s.strip()]
    return sents

def split_blocks_into_sentences(blocks: List[Block]) -> List[Sent]:
    sentences: List[Sent] = []
    for b in tqdm(blocks, desc="Splitting selected blocks → sentences", unit="block", leave=False):
        sents = split_into_sentences(b.text)
        for i, st in enumerate(sents):
            sid = f"{b.uid}#s{i}"
            sentences.append(Sent(
                sid=sid, pdf=b.pdf, kind=b.kind, block_uid=b.uid, text=st, meta={"sent_index": i}
            ))
    return sentences

# -------------------------
# Dense + Reranker utils
# -------------------------
def load_dense(model_name: str | None, device: str):
    if not model_name or SentenceTransformer is None:
        return None
    model = SentenceTransformer(model_name, device=device, trust_remote_code=True)
    # small speed boost if texts are short
    if hasattr(model, "max_seq_length"):
        try:
            model.max_seq_length = min(256, getattr(model, "max_seq_length", 512))
        except Exception:
            pass
    return model

def dense_search(embedder, matrix, query: str, topk: int = 20, using_bge: bool = False):
    if embedder is None or matrix is None:
        return []
    q_text = maybe_apply_bge_prompt([query], is_query=True, using_bge=using_bge)
    q = embedder.encode(q_text, normalize_embeddings=True, convert_to_tensor=True)
    scores = (q @ matrix.T).detach().float().cpu().numpy().ravel()
    idxs = scores.argsort()[::-1][:topk]
    return list(zip(idxs.tolist(), scores[idxs].tolist()))

def load_reranker(model_name: str | None, device: str):
    if not model_name or CrossEncoder is None:
        return None
    return CrossEncoder(model_name, device=device)

def rerank_pairs(reranker, query: str, candidates: List[str]) -> List[Tuple[int, float]]:
    if reranker is None or not candidates:
        return [(i, float(len(candidates)-i)) for i in range(len(candidates))]
    pairs = [(query, c) for c in candidates]
    scores = reranker.predict(pairs)
    return sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)

# -------------------------
# Block retrieval
# -------------------------
def hybrid_retrieve_blocks(query: str,
                           bm25_blocks: BM25Index,
                           corpus_blocks: List[Block],
                           corpus_texts: List[str],
                           topk_bm25: int,
                           topk_dense: int,
                           topN_final: int,
                           pdf_hint: Optional[str],
                           dense_embedder,
                           reranker,
                           using_bge: bool,
                           dense_block_emb):
    bm = bm25_blocks.search(query, topk=topk_bm25)
    de = []
    if dense_embedder is not None and dense_block_emb is not None:
        de = dense_search(dense_embedder, dense_block_emb, query, topk=topk_dense, using_bge=using_bge)

    scores_b = {i: s for i, s in bm}
    scores_d = {i: s for i, s in de}
    all_ids = set(scores_b) | set(scores_d)

    def norm(d: Dict[int, float]) -> Dict[int, float]:
        if not d: return {}
        mx = max(d.values())
        if mx <= 1e-9: return {k: 0.0 for k in d}
        return {k: v/mx for k, v in d.items()}

    nb, nd = norm(scores_b), norm(scores_d)
    combined = [(i, 0.6*nb.get(i, 0.0) + 0.4*nd.get(i, 0.0)) for i in all_ids]

    # Honor pdf hint
    if pdf_hint:
        def norm_pdf(s): return (s or "").lower().replace("_", "")
        hint_norm = pdf_hint
        in_pdf = [(i, sc) for i, sc in combined if norm_pdf(corpus_blocks[i].pdf) == hint_norm]
        if in_pdf:
            combined = in_pdf
        else:
            boosted = []
            for i, sc in combined:
                bonus = 0.25 if norm_pdf(corpus_blocks[i].pdf) == hint_norm else 0.0
                boosted.append((i, sc + bonus))
            combined = boosted

    combined = sorted(combined, key=lambda x: x[1], reverse=True)[:max(topN_final*3, 20)]
    cand_texts = [corpus_texts[i] for i, _ in combined]
    order = rerank_pairs(reranker, query, cand_texts)

    ranked = []
    # order items are (cand_idx, fused_score)
    for cand_idx, fused_score in order[:topN_final]:
        corpus_idx = combined[cand_idx][0]
        b = corpus_blocks[corpus_idx]
        ranked.append({
            "uid": b.uid,
            "pdf": b.pdf,
            "kind": b.kind,
            "fused": float(fused_score),
            "bm25": float(scores_b.get(corpus_idx, 0.0)),
            "dense": float(scores_d.get(corpus_idx, 0.0)),
            "text": b.text
        })
    return ranked

# -------------------------
# Faster sentence retrieval: reuse pre-encoded subset & BM25
# -------------------------
def retrieve_top_sentences_from_preencoded(
    query: str,
    dense_embedder,
    using_bge: bool,
    bm25_sents_subset: BM25Index,
    sent_subset_texts: List[str],
    sent_subset: List[Sent],
    subset_matrix,                 # torch.Tensor [num_sents, dim]
    reranker,
    topk_bm25_sents: int,
    topk_dense_sents: int,
    topN_final_sents: int
) -> List[Dict]:
    # BM25 over prebuilt index
    bm = bm25_sents_subset.search(query, topk=min(topk_bm25_sents, len(sent_subset_texts)))

    # Dense search with pre-encoded matrix (only encode query)
    scores_b = {i: s for i, s in bm}
    de = []
    if dense_embedder is not None and subset_matrix is not None and subset_matrix.shape[0] > 0:
        q_text = maybe_apply_bge_prompt([query], is_query=True, using_bge=using_bge)
        q = dense_embedder.encode(q_text, normalize_embeddings=True, convert_to_tensor=True)
        dense_scores = (q @ subset_matrix.T).detach().float().cpu().numpy().ravel()
        topk = min(topk_dense_sents, dense_scores.shape[0])
        idxs = np.argsort(dense_scores)[::-1][:topk]
        de = list(zip(idxs.tolist(), dense_scores[idxs].tolist()))
    scores_d = {i: s for i, s in de}

    # Merge + normalize + rerank
    all_ids = set(scores_b) | set(scores_d)
    def norm(d: Dict[int, float]) -> Dict[int, float]:
        if not d: return {}
        mx = max(d.values())
        return {k: (v / mx if mx > 1e-9 else 0.0) for k, v in d.items()}
    nb, nd = norm(scores_b), norm(scores_d)
    combined = [(i, 0.6*nb.get(i,0.0) + 0.4*nd.get(i,0.0)) for i in all_ids]
    combined = sorted(combined, key=lambda x: x[1], reverse=True)[:max(topN_final_sents*3, 30)]

    cand_texts = [sent_subset_texts[i] for i, _ in combined]
    order = rerank_pairs(reranker, query, cand_texts)

    ranked = []
    for cand_idx, fused_score in order[:topN_final_sents]:
        subset_idx = combined[cand_idx][0]
        s = sent_subset[subset_idx]
        ranked.append({
            "sid": s.sid,
            "pdf": s.pdf,
            "block_uid": s.block_uid,
            "kind": s.kind,
            "fused": float(fused_score),
            "bm25": float(scores_b.get(subset_idx, 0.0)),
            "dense": float(scores_d.get(subset_idx, 0.0)),
            "text": s.text
        })
    return ranked

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md_root", type=str, default="/raid/ltnghia02/working/project/result_train_input_gd4", help="Root: <pdf_name>/main.md")
    ap.add_argument("--questions_json", type=str, default="/raid/ltnghia02/working/project/qa_claims_qwen25_3b_gd4_en_prompt.json_updated.json", help="Path to questions JSON (list)")
    ap.add_argument("--output_jsonl", type=str, default="/raid/ltnghia02/working/project/output_data_nli.jsonl", help="Where to write JSONL")
    # Models
    ap.add_argument("--dense_model", type=str, default="BAAI/bge-m3", help='e.g., "BAAI/bge-m3" or "" to disable dense')
    ap.add_argument("--reranker_model", type=str, default="BAAI/bge-reranker-v2-m3", help='e.g., "BAAI/bge-reranker-v2-m3" or ""')
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    # Retrieval sizes
    ap.add_argument("--topk_bm25_blocks", type=int, default=20)
    ap.add_argument("--topk_dense_blocks", type=int, default=20)
    ap.add_argument("--topN_final_blocks", type=int, default=10)
    ap.add_argument("--restrict_blocks_for_sents", type=int, default=8)
    ap.add_argument("--topk_bm25_sents", type=int, default=30)
    ap.add_argument("--topk_dense_sents", type=int, default=30)
    ap.add_argument("--topN_final_sents", type=int, default=5)
    # Encoding batch size for dense models
    ap.add_argument("--subset_batch", type=int, default=1024, help="Batch size for encoding sentence subset")
    args = ap.parse_args()

    md_root = Path(args.md_root)
    assert md_root.exists(), f"Missing md_root: {md_root}"

    # Load questions JSON
    qpath = Path(args.questions_json)
    assert qpath.exists(), f"Missing questions JSON: {qpath}"
    with qpath.open("r", encoding="utf-8") as f:
        questions = json.load(f)
    assert isinstance(questions, list) and questions, "questions_json must be a non-empty list"

    # Ingest full corpus (blocks only; sentences are created later per question)
    corpus_blocks = read_all_markdown(md_root)
    if not corpus_blocks:
        raise SystemExit("No blocks found. Check --md_root and that each subfolder has main.md")

    block_texts = [b.text for b in corpus_blocks]

    # BM25 over blocks
    bm25_blocks = BM25Index(block_texts, desc="Indexing BM25 (blocks)")

    # Dense & reranker
    dense_embedder = load_dense(args.dense_model, args.device) if args.dense_model else None
    using_bge = (args.dense_model.strip().lower() == "baai/bge-m3")
    reranker = load_reranker(args.reranker_model, args.device) if args.reranker_model else None

    dense_block_emb = None
    if dense_embedder is not None:
        block_inputs = maybe_apply_bge_prompt(block_texts, is_query=False, using_bge=using_bge)
        dense_block_emb = dense_embedder.encode(
            block_inputs, batch_size=256, convert_to_tensor=True,
            normalize_embeddings=True, show_progress_bar=True
        )

    # Iterate questions
    with open(args.output_jsonl, "w", encoding="utf-8") as out_fp:
        for qidx, item in enumerate(tqdm(questions, desc="Retrieving", unit="q"), 1):
            qtxt = (item.get("question", "") or item.get("premise", "")).strip()
            opts = item.get("options", [])

            labeled_opts = []
            for j, opt in enumerate(opts):
                label = chr(ord('A') + j)
                labeled_opts.append({"label": label, "text": opt.get("text","").strip(), "claim": opt.get("claim","").strip()})

            # PDF hint
            pdf_hint = extract_pdf_hint(qtxt)

            # 1) Retrieve blocks for the question
            retrieved_blocks = hybrid_retrieve_blocks(
                query=qtxt,
                bm25_blocks=bm25_blocks,
                corpus_blocks=corpus_blocks,
                corpus_texts=block_texts,
                topk_bm25=args.topk_bm25_blocks,
                topk_dense=args.topk_dense_blocks,
                topN_final=args.topN_final_blocks,
                pdf_hint=pdf_hint,
                dense_embedder=dense_embedder,
                reranker=reranker,
                using_bge=using_bge,
                dense_block_emb=dense_block_emb
            )

            # 2) Restrict to at most N blocks for sentences
            N = min(args.restrict_blocks_for_sents, len(retrieved_blocks))
            selected_blocks = retrieved_blocks[:N]
            selected_block_uids = [b["uid"] for b in selected_blocks]

            # ---- NEW: build sentence subset ONCE per question ----
            block_objs = [Block(uid=b["uid"], pdf=b["pdf"], kind=b["kind"], text=b["text"], meta={}) for b in selected_blocks]
            sent_subset = split_blocks_into_sentences(block_objs)
            sent_subset_texts = [s.text for s in sent_subset]

            # Pre-encode the sentence subset once
            subset_matrix = None
            if dense_embedder is not None and sent_subset_texts:
                subset_inputs = maybe_apply_bge_prompt(sent_subset_texts, is_query=False, using_bge=using_bge)
                subset_matrix = dense_embedder.encode(
                    subset_inputs, batch_size=args.subset_batch, convert_to_tensor=True,
                    normalize_embeddings=True, show_progress_bar=False
                )

            # Build BM25 index over the sentence subset once
            bm25_sents_subset = BM25Index(sent_subset_texts, desc="Indexing BM25 (sentences subset)") if sent_subset_texts else None
            # ------------------------------------------------------

            # 3) For each option/claim, pick top-5 sentences ONLY from the selected blocks
            option_top5 = []
            for opt in tqdm(labeled_opts, desc=f"Options @Q{qidx}", leave=False, unit="opt"):
                claim_query = f'{qtxt}\n{opt["claim"] or opt["text"]}'
                if not sent_subset_texts:
                    top5 = []
                else:
                    top5 = retrieve_top_sentences_from_preencoded(
                        query=claim_query,
                        dense_embedder=dense_embedder,
                        using_bge=using_bge,
                        bm25_sents_subset=bm25_sents_subset,
                        sent_subset_texts=sent_subset_texts,
                        sent_subset=sent_subset,
                        subset_matrix=subset_matrix,
                        reranker=reranker,
                        topk_bm25_sents=args.topk_bm25_sents,
                        topk_dense_sents=args.topk_dense_sents,
                        topN_final_sents=args.topN_final_sents
                    )
                option_top5.append({
                    "label": opt["label"],
                    "text": opt["text"],
                    "claim": opt["claim"],
                    "top_sentences": top5
                })

            # Emit
            qlog = {
                "q_index": qidx,
                "question": qtxt,
                "options": [{"label": o["label"], "text": o["text"]} for o in labeled_opts],
                # Old list (kept for compatibility)
                "restricted_blocks_used_for_sents": selected_block_uids,
                # Detailed block payload with full content and scores
                "restricted_blocks": [
                    {
                        "uid": b["uid"],
                        "pdf": b["pdf"],
                        "kind": b["kind"],
                        "fused": b.get("fused", 0.0),
                        "bm25": b.get("bm25", 0.0),
                        "dense": b.get("dense", 0.0),
                        "text": b.get("text", "")
                    }
                    for b in selected_blocks
                ],
                "option_top5": option_top5
            }
            out_fp.write(json.dumps(qlog, ensure_ascii=False) + "\n")

    print(f"[retrieval] wrote: {args.output_jsonl}")

if __name__ == "__main__":
    main()
