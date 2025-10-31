#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, base64, re, shutil, html
from io import BytesIO
from pathlib import Path
from typing import Dict, Tuple, Iterable, List
from PIL import Image

from bs4 import BeautifulSoup
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered

# ---------- patterns ----------
MD_IMG_STD   = re.compile(r'!\[[^\]]*\]\(\s*(?P<src>[^)\s]+)(?:\s+"[^"]*")?\s*\)')
MD_IMG_ANGLE = re.compile(r'!\[[^\]]*\]\(\s*<(?P<src>[^>]+)>(?:\s+"[^"]*")?\s*\)')
HTML_IMG     = re.compile(r'<img\s+[^>]*src=["\'](?P<src>[^"\']+)["\'][^>]*>', re.I)
TABLE_RE     = re.compile(r"<table>.*?</table>", re.DOTALL | re.IGNORECASE)

# ---------- tiny utils ----------
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def safe_stem(s: str, i: int) -> str:
    stem = Path(str(s)).stem or f"image_{i}"
    stem = "".join(ch for ch in stem if ch.isalnum() or ch in ("_", "-", "."))
    return stem or f"image_{i}"

def open_pil_from_payload(payload) -> Image.Image:
    """payload may be PIL.Image | bytes | base64 | data URI"""
    if isinstance(payload, Image.Image):
        return payload
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return Image.open(BytesIO(bytes(payload)))
    if isinstance(payload, str):
        b64 = payload.split(",", 1)[1] if payload.strip().startswith("data:image/") else payload.strip()
        raw = base64.b64decode(b64)
        return Image.open(BytesIO(raw))
    raise TypeError(f"Unsupported payload type: {type(payload)}")

# ---------- table conversion (pipe-markdown -> HTML) ----------
def looks_like_pipe_row(s: str) -> bool:
    return s.count("|") >= 2 and not s.lstrip().startswith("![")

def looks_like_align_line(s: str) -> bool:
    s = s.strip()
    if not (s.startswith("|") and s.endswith("|")): return False
    parts = [p.strip() for p in s.strip("|").split("|")]
    if not parts: return False
    for p in parts:
        if not p or any(ch not in "-: " for ch in p) or p.replace(":","").replace(" ","").count("-") < 3:
            return False
    return True

def md_rows_to_html(rows: Iterable[str], has_header_sep: bool) -> str:
    rows = [r.strip() for r in rows if r.strip()]
    if not rows: return ""
    if has_header_sep and len(rows) >= 2:
        header = [c.strip() for c in rows[0].strip("|").split("|")]
        body_rows = rows[2:]
        thead = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in header) + "</tr></thead>\n"
    else:
        thead, body_rows = "", rows
    tbody = "<tbody>" + "".join(
        "<tr>" + "".join(f"<td>{c.strip()}</td>" for c in r.strip("|").split("|")) + "</tr>"
        for r in body_rows
    ) + "</tbody>"
    return "<table>\n" + thead + tbody + "\n</table>"

def replace_md_tables_with_html(md: str) -> str:
    lines = md.splitlines()
    out, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i]
        if looks_like_pipe_row(ln):
            block = [ln]; i += 1
            while i < n and looks_like_pipe_row(lines[i]):
                block.append(lines[i]); i += 1
            has_header = len(block) >= 2 and looks_like_align_line(block[1])
            html_tbl = md_rows_to_html(block, has_header)
            out.append(html_tbl if html_tbl else "\n".join(block))
        else:
            out.append(ln); i += 1
    return "\n".join(out)

# ---------- multi-page table stitcher ----------
def _parse_table(html_tbl: str):
    soup = BeautifulSoup(html_tbl, "lxml")
    thead = soup.find("thead")
    header = []
    if thead:
        header = [th.get_text(strip=True) for th in thead.find_all("th")]
    body = soup.find("tbody") or soup
    rows = []
    for tr in body.find_all("tr"):
        cells = tr.find_all(["td","th"])
        if cells:
            rows.append([c.get_text(strip=True) for c in cells])
    ncols = len(header) if header else (len(rows[0]) if rows else 0)
    return header, rows, ncols

def _build_table(header: List[str], rows: List[List[str]]) -> str:
    out = ["<table>"]
    if header:
        out.append("<thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr></thead>")
    out.append("<tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)

def _is_empty_row(row: List[str]): return all(not c.strip() for c in row)

def _between_is_artifact(s: str) -> bool:
    t = s.strip()
    if not t: return True
    if re.fullmatch(r"\|<image_\d+>\|", t): return True
    if re.fullmatch(r"\d{1,3}", t): return True                       # page number
    if re.fullmatch(r"Hình\s+\d+\.?.*", t): return True               # figure caption
    return False

def merge_multipage_tables(md_text: str) -> str:
    matches = list(TABLE_RE.finditer(md_text))
    if not matches: return md_text

    blocks = []
    for m in matches:
        hdr, rows, ncols = _parse_table(m.group(0))
        rows = [r for r in rows if not _is_empty_row(r)]
        blocks.append({"span": m.span(), "header": hdr, "rows": rows, "ncols": ncols})

    keep, i = [], 0
    while i < len(blocks):
        cur = blocks[i]
        j = i + 1
        while j < len(blocks):
            nxt = blocks[j]
            between = md_text[cur["span"][1]:nxt["span"][0]]
            if not _between_is_artifact(between): break
            if cur["ncols"] == 0 or cur["ncols"] != nxt["ncols"]: break
            same_header = (cur["header"] and nxt["header"] and cur["header"] == nxt["header"])
            cur_is_header_only = (len(cur["rows"]) == 0)
            next_has_no_header = not nxt["header"]
            if same_header or next_has_no_header or cur_is_header_only:
                header = cur["header"] or nxt["header"]
                cur["rows"].extend(nxt["rows"])
                cur["header"] = header
                cur["span"] = (cur["span"][0], nxt["span"][1])
                j += 1
            else:
                break
        keep.append(cur); i = j

    out, pos = [], 0
    for b in keep:
        start, end = b["span"]
        out.append(md_text[pos:start])
        out.append(_build_table(b["header"], b["rows"]))
        pos = end
    out.append(md_text[pos:])
    return "".join(out)

# ---------- truth-style table normalizer ----------
def _cell_texts(tr):
    return [c.get_text(" ", strip=True) for c in tr.find_all(["td","th"])]

def _build_truth_table(rows: List[List[str]]) -> str:
    out = []
    out.append("<table>")
    out.append("<colgroup>" + "<col/>" * len(rows[0]) + "</colgroup>")
    out.append("<tbody>")
    out.append("<tr>" + "".join(f"<td><strong><mark>{html.escape(t)}</mark></strong></td>" for t in rows[0]) + "</tr>")
    for r in rows[1:]:
        out.append("<tr>" + "".join(f"<td><mark>{html.escape(t)}</mark></td>" for t in r) + "</tr>")
    out.append("</tbody>")
    out.append("</table>")
    return "\n".join(out)

def format_tables_truth_style(md_text: str) -> str:
    pieces, pos = [], 0
    for m in TABLE_RE.finditer(md_text):
        pieces.append(md_text[pos:m.start()])
        soup = BeautifulSoup(m.group(0), "lxml")
        tbl = soup.find("table")
        # gather rows: header then body
        rows: List[List[str]] = []
        thead = tbl.find("thead")
        if thead:
            rows.append(_cell_texts(thead.find("tr")))
        tbody = tbl.find("tbody") or tbl
        for tr in tbody.find_all("tr"):
            rows.append(_cell_texts(tr))
        rows = [r for r in rows if any(t.strip() for t in r)]
        if len(rows) >= 2 and len(rows[0]) >= 2:
            pieces.append(_build_truth_table(rows))
        else:
            pieces.append(m.group(0))
        pos = m.end()
    pieces.append(md_text[pos:])
    return "".join(pieces)

# ---------- image handling ----------
def collect_img_occurrences(md: str) -> Tuple[str, List[Tuple[re.Pattern, re.Match]]]:
    occurrences = []
    i = 0
    while i < len(md):
        m1 = MD_IMG_STD.search(md, i)
        m2 = MD_IMG_ANGLE.search(md, i)
        m3 = HTML_IMG.search(md, i)
        candidates = [x for x in [m1, m2, m3] if x]
        if not candidates: break
        m = min(candidates, key=lambda x: x.start())
        pat = MD_IMG_STD if m is m1 else (MD_IMG_ANGLE if m is m2 else HTML_IMG)
        occurrences.append((pat, m))
        i = m.end()
    return md, occurrences

def replace_images_with_placeholders_and_save(
    md: str, pdf_dir: Path, images_api: Dict[str, object], images_out_dir: Path
) -> Tuple[str, int]:
    ensure_dir(images_out_dir)
    md, occ = collect_img_occurrences(md)
    remaining = list(images_api.items())
    used_keys = set()
    out_md_parts = []
    last = 0
    img_count = 0

    def pop_any():
        for j, (k, v) in enumerate(remaining):
            if k in used_keys: continue
            remaining.pop(j); used_keys.add(k); return k, v
        return None, None

    for _, m in occ:
        src = m.group("src").strip()
        out_md_parts.append(md[last:m.start()])
        img_count += 1
        payload = None
        if src in images_api:
            payload = images_api[src]; used_keys.add(src)
        elif Path(src).name in images_api:
            k = Path(src).name; payload = images_api[k]; used_keys.add(k)
        else:
            _, payload = pop_any()

        if payload is not None:
            try:
                im = open_pil_from_payload(payload)
                im.save(images_out_dir / f"image_{img_count}.png")
            except Exception as e:
                print(f"[WARN] failed to save image {img_count} from src='{src}': {e}")

        out_md_parts.append(f"|<image_{img_count}>|")
        last = m.end()

    out_md_parts.append(md[last:])
    return "".join(out_md_parts), img_count

# ---------- main flow ----------
def run(pdf_path: Path, out_root: Path):
    pdf_name = pdf_path.stem
    pdf_dir = out_root / pdf_name
    images_dir = pdf_dir / "images"
    ensure_dir(pdf_dir); ensure_dir(images_dir)

    conv = PdfConverter(artifact_dict=create_model_dict())
    rendered = conv(pdf_path.as_posix())
    md, meta, images = text_from_rendered(rendered)

    print("Markdown has image links:", ("yes" if "![" in md or "<img" in md.lower() else "no"))
    print("How many extracted images (API):", len(images))

    # 1) tables -> HTML
    md = replace_md_tables_with_html(md)

    # 2) merge multi-page tables
    md = merge_multipage_tables(md)

    # 3) normalize tables to “truth” style
    md = format_tables_truth_style(md)

    # 4) images -> placeholders + save files
    md, img_count = replace_images_with_placeholders_and_save(md, pdf_dir, images, images_dir)
    print(f"[OK] images placed & saved: {img_count}")

    # 5) write main.md
    (pdf_dir / "main.md").write_text(md, encoding="utf-8")
    print(f"[OK] wrote: {pdf_dir/'main.md'}")
    print(f"[OK] images dir: {images_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="/raid/ltnghia02/working/project/gd4/task_extract/marker/output_113.pdf", help="Path to one PDF")
    ap.add_argument("--outdir", default="/raid/ltnghia02/working/project/gd4/task_extract/marker", help="Output root dir")
    args = ap.parse_args()
    run(Path(args.pdf), Path(args.outdir))

if __name__ == "__main__":
    main()
