#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-file test of Marker → Markdown with your required formatting:

- Input: one .pdf
- Output folder: <outdir>/<pdf_name>/
  - main.md
  - images/image_1.png, image_2.png, ... (actual image files)
Rules:
- Convert Markdown pipe tables -> HTML <table> inside the Markdown
- Keep formulas as LaTeX text (whatever Marker outputs, e.g., $...$ or $$...$$)
- Replace all image links with |<image_n>|, in order of appearance
- Keep headings / lists / code blocks as-is (Markdown)
"""

import argparse, base64, re, shutil
from pathlib import Path
from typing import Tuple
from PIL import Image

# Marker imports
from marker.config.parser import ConfigParser
from marker.models import create_model_dict
from marker.converters.pdf import PdfConverter

# ---------- tiny helpers ----------
MD_IMG = re.compile(r'!\[[^\]]*\]\((?P<src>[^)]+)\)')

def ensure_clean_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def looks_like_pipe_row(s: str) -> bool:
    return s.count('|') >= 2 and not s.lstrip().startswith('![')

def looks_like_align_line(s: str) -> bool:
    s = s.strip()
    if not (s.startswith('|') and s.endswith('|')): return False
    parts = [p.strip() for p in s.strip('|').split('|')]
    if not parts: return False
    for p in parts:
        if not p or any(ch not in '-: ' for ch in p) or p.replace(':','').replace(' ','').count('-') < 3:
            return False
    return True

def md_rows_to_html(rows, has_header_sep):
    rows = [r.strip() for r in rows if r.strip()]
    if not rows: return ''
    if has_header_sep and len(rows) >= 2:
        header = [c.strip() for c in rows[0].strip('|').split('|')]
        body_rows = rows[2:]
        thead = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in header) + "</tr></thead>\n"
    else:
        thead, body_rows = "", rows
    tbody = "<tbody>" + "".join(
        "<tr>" + "".join(f"<td>{c.strip()}</td>" for c in r.strip('|').split('|')) + "</tr>"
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
            html = md_rows_to_html(block, has_header)
            out.append(html if html else "\n".join(block))
        else:
            out.append(ln); i += 1
    return "\n".join(out)

def save_image(src: str, base_dir: Path, out_path: Path) -> bool:
    """Save image from (relative file path or data URI) to out_path (PNG)."""
    try:
        if src.startswith("data:image/"):
            _, b64 = src.split(",", 1)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(base64.b64decode(b64))
            return True
        # relative/absolute file path
        src_path = (base_dir / src).resolve() if not src.startswith("/") else Path(src)
        if src_path.exists():
            try:
                img = Image.open(src_path)
                img.save(out_path)  # keeps original mode; PNG container
            except Exception:
                shutil.copy2(src_path, out_path)
            return True
    except Exception:
        pass
    return False

def replace_images_with_placeholders(md_text: str, pdf_out_dir: Path, images_dir: Path) -> Tuple[str, int]:
    """
    Replace image links with |<image_n>| and save concrete files into images_dir as image_{n}.png.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    counter = 0

    def _repl(m: re.Match) -> str:
        nonlocal counter
        counter += 1
        src = m.group("src").strip()
        out_path = images_dir / f"image_{counter}.png"
        _ = save_image(src, pdf_out_dir, out_path)  # best-effort
        return f"|<image_{counter}>|"

    return MD_IMG.sub(_repl, md_text), counter

def run_marker_one(pdf_path: Path, out_root: Path):
    pdf_name = pdf_path.stem
    pdf_dir = out_root / pdf_name
    images_dir = pdf_dir / "images"
    ensure_clean_dir(pdf_dir); ensure_clean_dir(images_dir)

    # 1) Run Marker → Markdown (no LLMs; local OSS pipeline)
    config = ConfigParser({"output_format": "markdown", "output_dir": str(pdf_dir)})
    conv = PdfConverter(
        config=config.generate_config_dict(),
        artifact_dict=create_model_dict(),
        processor_list=config.get_processors(),
        renderer=config.get_renderer(),
        llm_service=None,
    )
    rendered = conv(pdf_path.as_posix())
    md = rendered.markdown

    # 2) Convert Markdown tables → HTML <table> (inside the Markdown text)
    md = replace_md_tables_with_html(md)

    # 3) Images → placeholders; save actual files to images/image_{n}.png
    md, _ = replace_images_with_placeholders(md, pdf_dir, images_dir)

    # 4) Save final Markdown
    (pdf_dir / "main.md").write_text(md, encoding="utf-8")
    print(f"[OK] Wrote: {pdf_dir / 'main.md'}")
    print(f"[OK] Images (if any) in: {images_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="/raid/ltnghia02/working/project/train_input_gd4/input/Public_113.pdf", help="Path to a single PDF")
    ap.add_argument("--outdir", default='/raid/ltnghia02/working/project/gd4/task_extract/marker', help="Output root directory")
    args = ap.parse_args()
    run_marker_one(Path(args.pdf), Path(args.outdir))

if __name__ == "__main__":
    main()
