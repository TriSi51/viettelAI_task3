import os, re, sys, shutil, argparse, pathlib, base64
from pathlib import Path
from typing import List, Tuple

# --------- deps (all open-source) ----------
# pip install marker-pdf pillow markdown-it-py mdformat beautifulsoup4 lxml matplotlib
from marker.config.parser import ConfigParser
from marker.models import create_model_dict
from marker.converters.pdf import PdfConverter
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
from bs4 import BeautifulSoup
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------
# Helpers
# ---------------------------

IMG_PLACEHOLDER = "|<image_{n}>|"
FORM_PLACEHOLDER = "|<formula_{n}>|"

MD_IMG_PATTERN = re.compile(r'!\[[^\]]*\]\((?P<path>[^)]+)\)')  # ![alt](path)
DISPLAY_MATH_PATTERN = re.compile(r'\$\$(?P<expr>[\s\S]*?)\$\$', re.MULTILINE)
INLINE_MATH_PATTERN  = re.compile(r'(?<!\$)\$(?P<expr>[^$\n]+?)\$(?!\$)')

TABLE_BLOCK_PATTERN = re.compile(
    r'(?P<table>(?:^\|.*\n)+^\|(?:\s*[:-]-+[:-]\s*\|)+.*$)|'   # pipe-style tables
    r'(?P<table2>(?:^[^\n]*\|[^\n]*\n)+(?:^-+\|(?:-+\|)+-+\s*$))',  # alt header line
    re.MULTILINE
)

def ensure_clean_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

def sanitize_tex(expr: str) -> str:
    """
    Make LaTeX friendlier to matplotlib.mathtext.
    - map \le -> \leq, \ge -> \geq
    - coarse replacements for \text{}, \operatorname{}
    - strip stray dollars and newlines
    """
    s = expr.strip()
    # common alias → supported command
    s = re.sub(r'\\le(\s|$)', r'\\leq\1', s)
    s = re.sub(r'\\ge(\s|$)', r'\\geq\1', s)

    # very light normalizations (optional)
    s = s.replace(r'\operatorname', r'\mathrm')  # rough but works often
    s = re.sub(r'\\text\{([^}]*)\}', r'\\mathrm{\1}', s)

    # mathtext dislikes some newlines / unmatched $
    s = s.replace('\n', ' ').replace('\r', ' ')
    s = s.strip('$')  # we add $...$ ourselves
    return s

def render_formula_to_png(tex: str, out_png: Path, dpi: int = 200):
    """
    Render TeX to PNG with matplotlib's mathtext.
    Falls back to plain-text PNG if parsing fails.
    """
    cleaned = sanitize_tex(tex)
    try:
        fig = plt.figure()
        fig.text(0.5, 0.5, f"${cleaned}$", ha="center", va="center", fontsize=14)
        plt.axis('off')
        fig.savefig(out_png.as_posix(), dpi=dpi, bbox_inches='tight', pad_inches=0.2)
        plt.close(fig)
    except Exception as e:
        # Fallback: draw raw text (non-math) so pipeline never breaks
        plt.close('all')
        fig = plt.figure()
        fig.text(0.01, 0.5, tex, ha="left", va="center", fontsize=10, family="monospace")
        plt.axis('off')
        fig.savefig(out_png.as_posix(), dpi=150, bbox_inches='tight', pad_inches=0.2)
        plt.close(fig)

def md_table_to_html(table_text: str) -> str:
    lines = [ln.strip() for ln in table_text.strip().splitlines() if ln.strip()]
    # Remove alignment dashes line if present
    if len(lines) >= 2 and re.search(r'^[:\-| ]+$', lines[1]):
        header = [cell.strip() for cell in lines[0].strip('|').split('|')]
        rows = []
        for ln in lines[2:]:
            rows.append([cell.strip() for cell in ln.strip('|').split('|')])
        thead = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in header) + "</tr></thead>"
    else:
        # No header line — treat all as rows
        header = None
        rows = [[cell.strip() for cell in ln.strip('|').split('|')] for ln in lines]
        thead = ""

    tbody = "<tbody>" + "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    ) + "</tbody>"

    return "<table>\n" + thead + "\n" + tbody + "\n</table>"

def looks_like_pipe_row(s: str) -> bool:
    # a table row has at least two pipes and is not an image/inline link line
    return s.count('|') >= 2 and not s.lstrip().startswith('![')

def looks_like_align_line(s: str) -> bool:
    # header-separator like: | --- | :---: | ---: |
    s = s.strip()
    if not (s.startswith('|') and s.endswith('|')):
        return False
    parts = [p.strip() for p in s.strip('|').split('|')]
    if not parts:
        return False
    for p in parts:
        # only -, :, spaces; at least 3 dashes
        if not p or any(ch not in '-: ' for ch in p) or p.replace(':','').replace(' ','').count('-') < 3:
            return False
    return True

def md_rows_to_html(rows, has_header_sep):
    rows = [r.strip() for r in rows if r.strip()]
    if not rows:
        return ''
    if has_header_sep and len(rows) >= 2:
        header = [c.strip() for c in rows[0].strip('|').split('|')]
        body_rows = rows[2:]  # skip header + separator line
        thead = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in header) + "</tr></thead>"
    else:
        thead = ""
        body_rows = rows
    tbody = "<tbody>" + "".join(
        "<tr>" + "".join(f"<td>{c.strip()}</td>" for c in r.strip('|').split('|')) + "</tr>"
        for r in body_rows
    ) + "</tbody>"
    return "<table>\n" + thead + ("\n" if thead else "") + tbody + "\n</table>"

def replace_md_tables_with_html(md_text: str) -> str:

    lines = md_text.splitlines()
    out = []
    i, n = 0, len(lines)

    while i < n:
        line = lines[i]
        if looks_like_pipe_row(line):
            block = [line]
            i += 1
            while i < n and looks_like_pipe_row(lines[i]):
                block.append(lines[i]); i += 1
            has_header_sep = len(block) >= 2 and looks_like_align_line(block[1])
            html = md_rows_to_html(block, has_header_sep)
            if html:
                out.append(html)
                continue
            # fallback: if parsing failed, keep original lines
            out.extend(block)
            continue
        else:
            out.append(line)
            i += 1
    return "\n".join(out)

def replace_images_with_placeholders(md_text: str, images_dir: Path) -> Tuple[str, int]:

    counter = 0
    out_md = md_text

    def _img_repl(m: re.Match) -> str:
        nonlocal counter
        counter += 1
        # We don't move files here; Marker already put them in a folder. We just standardize naming if needed.
        return IMG_PLACEHOLDER.format(n=counter)

    out_md = MD_IMG_PATTERN.sub(_img_repl, out_md)
    return out_md, counter

def replace_math_with_placeholders(md_text: str, images_dir: Path) -> Tuple[str, int]:

    formula_n = 0
    out = md_text

    # Handle display math first
    def _display_repl(m: re.Match) -> str:
        nonlocal formula_n
        expr = m.group("expr").strip()
        if not expr:
            return m.group(0)
        formula_n += 1
        out_png = images_dir / f"formula_{formula_n}.png"
        render_formula_to_png(expr, out_png)
        return FORM_PLACEHOLDER.format(n=formula_n)

    out = DISPLAY_MATH_PATTERN.sub(_display_repl, out)

    # Then inline math
    def _inline_repl(m: re.Match) -> str:
        nonlocal formula_n
        expr = m.group("expr").strip()
        if not expr:
            return m.group(0)
        formula_n += 1
        out_png = images_dir / f"formula_{formula_n}.png"
        render_formula_to_png(expr, out_png)
        return FORM_PLACEHOLDER.format(n=formula_n)

    out = INLINE_MATH_PATTERN.sub(_inline_repl, out)
    return out, formula_n

# ---------------------------
# Core pipeline
# ---------------------------


def convert_pdf_with_marker(pdf_path: Path, out_dir: Path) -> Tuple[str, Path]:
    config = ConfigParser({
        "output_format": "markdown",
        "output_dir": str(out_dir)   # images will be saved here
    })
    conv = PdfConverter(
        config=config.generate_config_dict(),
        artifact_dict=create_model_dict(),
        processor_list=config.get_processors(),
        renderer=config.get_renderer(),
        llm_service=None,           # keep LLMs OFF to satisfy <4B open-source rule
    )
    rendered = conv(pdf_path.as_posix())
    md_text = rendered.markdown
    assets_dir = out_dir / "images"; assets_dir.mkdir(parents=True, exist_ok=True)
    return md_text, assets_dir

def process_one_pdf(pdf_path: Path, out_root: Path):
    pdf_name = pdf_path.stem
    pdf_out_dir = out_root / pdf_name
    ensure_clean_dir(pdf_out_dir)
    images_dir = pdf_out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # 1) Marker conversion (handles reading order, OCR fallback, images, code blocks)
    md_text, marker_images_dir = convert_pdf_with_marker(pdf_path, pdf_out_dir)

    # 2) Convert Markdown tables -> HTML <table> inside Markdown
    md_text = replace_md_tables_with_html(md_text)

    # 3) Replace images with placeholders |<image_n>| (assets already copied)
    md_text, _ = replace_images_with_placeholders(md_text, images_dir)

    # 4) Replace LaTeX formulas with placeholders and render to images/formula_*.png
    md_text, _ = replace_math_with_placeholders(md_text, images_dir)

    # 5) Save final Markdown
    (pdf_out_dir / "main.md").write_text(md_text, encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Folder containing PDFs")
    ap.add_argument("--output_dir", required=True, help="Where to write <pdf>/main.md + images/")
    ap.add_argument("--start", type=int, default=1, help="1-based index to start from after sorting (e.g., 25)")
    ap.add_argument("--end", type=int, default=0, help="1-based inclusive end index (0 = to the end)")
    ap.add_argument("--only_missing", action="store_true",
                    help="Skip PDFs that already have <pdf>/main.md in output_dir")
    ap.add_argument("--overwrite", action="store_true",
                    help="Force re-extract even if output exists (overrides --only_missing)")
    ap.add_argument("--require_gpu", action="store_true",
                    help="Abort if CUDA is not available")
    args = ap.parse_args()

    # Optional hard requirement on GPU
    try:
        import torch
        if args.require_gpu and not torch.cuda.is_available():
            raise SystemExit("[ERROR] --require_gpu set but CUDA is not available.")
    except Exception:
        if args.require_gpu:
            raise SystemExit("[ERROR] --require_gpu set but torch/CUDA check failed.")

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs_all = sorted([p for p in in_dir.glob("*.pdf") if p.is_file()], key=lambda p: p.name)
    if not pdfs_all:
        print(f"[WARN] No PDFs found in {in_dir.resolve()}", file=sys.stderr)
        return

    # 1-based slicing
    start_idx = max(1, args.start)
    end_idx = args.end if args.end > 0 else len(pdfs_all)
    if start_idx > end_idx or start_idx > len(pdfs_all):
        print(f"[WARN] Nothing to do: start={start_idx}, end={end_idx}, total={len(pdfs_all)}")
        return
    pdfs = pdfs_all[start_idx-1:end_idx]

    # Skip already-done outputs unless --overwrite
    if args.only_missing and not args.overwrite:
        sel = []
        for p in pdfs:
            if (out_dir / p.stem / "main.md").exists():
                print(f"[SKIP] {p.name} (exists)")
                continue
            sel.append(p)
        pdfs = sel

    if not pdfs:
        print("[OK] Nothing to process (all done or skipped).")
        return

    # Sequential processing (GPU-friendly)
    for pdf in pdfs:
        print(f"[INFO] Processing {pdf.name} ...")
        process_one_pdf(pdf, out_dir)
        print(f"[OK] {pdf.name}")

    print("[OK] Task 1 extraction done.")


if __name__ == "__main__":
    main()

