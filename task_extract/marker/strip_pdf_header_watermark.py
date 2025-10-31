#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strip page-top headers / watermarks from a PDF using PDF structure.

Pipeline:
  1) Find & remove repeated banner-like image XObjects (header logos).
  2) Detect repeated header drawings (rules / boxes) and repeated header text.
  3) Per page, compute an adaptive cut height from detected header items (+padding).
  4) Redact only that band; fallback to a small ratio if nothing is detected.

This produces a cleaned PDF that you can feed to Marker.

Usage:
  pip install pymupdf
  python strip_pdf_header_watermark.py --in input.pdf --out cleaned.pdf
"""

from __future__ import annotations
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import fitz  # PyMuPDF

# ---------- Tunables (adjust as needed) ----------
MIN_REPEATS_IMG = 3          # image must appear on >= this many pages
SCAN_BAND_FRAC  = 0.28       # scan top 28% of page to find header items
MIN_WIDTH_FRAC  = 0.45       # drawings covering >= this fraction of page width
MAX_HEIGHT_FRAC = 0.22       # drawings no taller than this fraction of page height
MIN_ASPECT_IMG  = 2.0        # image width/height >= this (banner-like)
FALLBACK_RATIO  = 0.10       # if nothing detected on a page, cut this small top ratio
CUT_PAD_PX      = 6          # a few extra pixels below detected header elements
MAX_CUT_FRAC    = 0.35       # never cut more than 35% of the page height (safety cap)

# ---------- Helpers ----------
def apply_redactions_compat(doc: fitz.Document):
    """Apply redactions on all versions of PyMuPDF without rasterizing."""
    try:
        if hasattr(doc, "apply_redactions"):
            # Newer PyMuPDF (document-level)
            doc.apply_redactions(getattr(fitz, "PDF_REDACT_IMAGE_NONE", 0))
            return
    except Exception:
        pass
    # Fallback: page-level
    for page in doc:
        try:
            page.apply_redactions(getattr(fitz, "PDF_REDACT_IMAGE_NONE", 0))
        except Exception:
            pass

def _top_band(page: fitz.Page, frac: float) -> fitz.Rect:
    r = page.rect
    return fitz.Rect(r.x0, r.y0, r.x1, r.y0 + r.height * max(0.0, min(1.0, frac)))

# ---------- Step 1: banner-like header images (XObjects) ----------
def _image_is_banner_like(rect: fitz.Rect, page_rect: fitz.Rect) -> bool:
    w, h = rect.width, rect.height
    pw, ph = page_rect.width, page_rect.height
    near_top = rect.y1 <= page_rect.y0 + ph * SCAN_BAND_FRAC + 1
    wide_enough = (pw > 0) and (w / pw) >= MIN_WIDTH_FRAC
    not_too_tall = (ph > 0) and (h / ph) <= MAX_HEIGHT_FRAC
    aspect_ok = (h > 0) and ((w / h) >= MIN_ASPECT_IMG)
    return near_top and wide_enough and not_too_tall and aspect_ok

def detect_header_images(doc: fitz.Document) -> set[int]:
    """Return xrefs of images that look like top banners and repeat across pages."""
    locs: Dict[int, List[Tuple[int, fitz.Rect, fitz.Rect]]] = {}
    for pno in range(len(doc)):
        page = doc[pno]
        for (xref, *_rest) in page.get_images(full=True):
            for r in page.get_image_rects(xref):
                locs.setdefault(xref, []).append((pno, r, page.rect))

    header_xrefs: set[int] = set()
    for xref, uses in locs.items():
        top_uses = [u for u in uses if _image_is_banner_like(u[1], u[2])]
        if not top_uses:
            continue
        uniq_pages = {p for p, *_ in top_uses}
        if len(uniq_pages) >= MIN_REPEATS_IMG:
            header_xrefs.add(xref)
    return header_xrefs

def remove_image_draw_ops(doc: fitz.Document, xrefs_to_remove: set[int]) -> int:
    """
    Remove '/ImN Do' occurrences that draw images with given xrefs.
    Returns rough count of removed draw-ops.
    """
    total_removed = 0
    for pno in range(len(doc)):
        page = doc[pno]
        # xref -> set(resource names)
        xref_to_names: Dict[int, set[str]] = {}
        for (xref, smask, w, h, bpc, cs, alt, name) in page.get_images(full=True):
            xref_to_names.setdefault(xref, set()).add(name)

        names = set()
        for x in xrefs_to_remove:
            names |= xref_to_names.get(x, set())
        if not names:
            continue

        for cx in page.get_contents() or []:
            stream = doc.xref_stream(cx) or b""
            new_stream = stream
            for nm in sorted(names, key=len, reverse=True):
                pat = re.compile(rb"/" + nm.encode("ascii") + rb"\s+Do\b")
                # Count before replacing
                total_removed += len(pat.findall(new_stream))
                new_stream = pat.sub(b"", new_stream)
            if new_stream != stream:
                doc.update_stream(cx, new_stream)
        try:
            page.clean_contents()
        except Exception:
            pass
    return total_removed

# ---------- Step 2: repeated drawings and text in top band ----------
def _quantize_rect(r: fitz.Rect, q: int = 2) -> Tuple[int, int, int, int]:
    return (round(r.x0, q), round(r.y0, q), round(r.x1, q), round(r.y1, q))

def collect_repeated_top_drawings(
    doc: fitz.Document,
    band_frac: float = SCAN_BAND_FRAC,
    min_repeats: int = 3,
    min_width_frac: float = MIN_WIDTH_FRAC,
    max_height_frac: float = MAX_HEIGHT_FRAC,
) -> Dict[int, List[fitz.Rect]]:
    """
    Return dict: page_no -> [rects] for banner-ish drawings that repeat across pages.
    """
    counts = defaultdict(int)   # qrect -> count
    locs   = defaultdict(list)  # qrect -> [(pno, rect)]

    for pno, page in enumerate(doc):
        pr = page.rect
        band = _top_band(page, band_frac)
        for d in page.get_drawings():
            r = fitz.Rect(d["rect"])
            if not r.intersects(band):
                continue
            w_frac = r.width / pr.width if pr.width else 0.0
            h_frac = r.height / pr.height if pr.height else 0.0
            if w_frac < min_width_frac or h_frac > max_height_frac:
                continue
            key = _quantize_rect(r)
            counts[key] += 1
            locs[key].append((pno, r))

    per_page: Dict[int, List[fitz.Rect]] = defaultdict(list)
    for key, cnt in counts.items():
        if cnt >= min_repeats:
            for pno, r in locs[key]:
                per_page[pno].append(r)
    return per_page

def collect_repeated_header_text(
    doc: fitz.Document,
    band_frac: float = SCAN_BAND_FRAC,
    min_repeats: int = 3
) -> Dict[int, List[fitz.Rect]]:
    """
    Return dict: page_no -> [rects] for text blocks that repeat across pages in top band.
    """
    occ = defaultdict(list)  # normalized text -> [(pno, rect)]
    for pno, page in enumerate(doc):
        band = _top_band(page, band_frac)
        for x0, y0, x1, y1, txt, *_ in page.get_text("blocks"):
            r = fitz.Rect(x0, y0, x1, y1)
            if not r.intersects(band):
                continue
            norm = " ".join(txt.split()).strip()
            if norm:
                occ[norm].append((pno, r))

    per_page: Dict[int, List[fitz.Rect]] = defaultdict(list)
    for norm, uses in occ.items():
        pages = {p for p, _ in uses}
        if len(pages) >= min_repeats:
            for pno, r in uses:
                per_page[pno].append(r)
    return per_page

# ---------- Step 3: adaptive per-page redaction ----------
def redact_adaptive_header(
    doc: fitz.Document,
    band_frac_scan: float = SCAN_BAND_FRAC,
    fallback_ratio: float = FALLBACK_RATIO,
    pad_px: int = CUT_PAD_PX,
    max_cut_frac: float = MAX_CUT_FRAC,
    fill=(1, 1, 1),
) -> int:
    """
    Redact only up to the bottom of repeated header elements per page.
    Returns the number of pages redacted.
    """
    draw_rects = collect_repeated_top_drawings(doc, band_frac=band_frac_scan)
    text_rects = collect_repeated_header_text(doc, band_frac=band_frac_scan)

    pages_applied = 0
    for pno, page in enumerate(doc):
        pr = page.rect
        bottoms = [r.y1 for r in draw_rects.get(pno, []) + text_rects.get(pno, [])]
        if bottoms:
            y_cut = max(bottoms) + pad_px
        else:
            y_cut = pr.y0 + pr.height * fallback_ratio

        # safety caps
        y_cap = pr.y0 + pr.height * max_cut_frac
        y_cut = min(max(y_cut, pr.y0), y_cap)

        if y_cut > pr.y0:
            band = fitz.Rect(pr.x0, pr.y0, pr.x1, y_cut)
            page.add_redact_annot(band, fill=fill)
            pages_applied += 1

    apply_redactions_compat(doc)
    return pages_applied

# ---------- Orchestrator ----------
def strip_pdf_header_watermark(inp: str, outp: str, keep_text: bool = False):
    doc = fitz.open(inp)

    # 1) Remove repeated banner-like images
    header_xrefs = detect_header_images(doc)
    if header_xrefs:
        removed = remove_image_draw_ops(doc, header_xrefs)
        print(f"[OK] removed {removed} header image draw-op(s) for {len(header_xrefs)} xref(s)")
    else:
        print("[INFO] no repeated header images detected")

    # 2) Adaptive header redaction (drawings + text → compute cut)
    pages = redact_adaptive_header(
        doc,
        band_frac_scan=SCAN_BAND_FRAC,
        fallback_ratio=FALLBACK_RATIO,
        pad_px=CUT_PAD_PX,
        max_cut_frac=MAX_CUT_FRAC,
        fill=(1, 1, 1),
    )
    print(f"[OK] adaptively redacted header on {pages} page(s)")

    # (Optional) if you truly want to *preserve* header text, you could skip text
    # in collect_repeated_header_text; but for watermark removal the adaptive
    # band is the cleanest approach.

    # 3) Save cleaned file
    doc.save(outp, incremental=False, deflate=True)
    doc.close()
    print(f"[OK] wrote cleaned PDF: {outp}")

# ---------- CLI ----------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp",
                    default="/raid/ltnghia02/working/project/train_input_gd4/input/Public_113.pdf",
                    help="input PDF")
    ap.add_argument("--out", dest="outp",
                    default="/raid/ltnghia02/working/project/gd4/task_extract/marker/output_113.pdf",
                    help="output PDF")
    ap.add_argument("--keep-text", action="store_true",
                    help="(kept for compatibility; adaptive cut already considers drawings+text)")
    args = ap.parse_args()
    strip_pdf_header_watermark(args.inp, args.outp, keep_text=args.keep_text)
