#!/usr/bin/env python3
# robust_figures_layout.py
from pathlib import Path
import fitz, json
from ultralytics import YOLO
from PIL import Image
import numpy as np

# ==== CONFIG ====
WEIGHTS = "https://huggingface.co/hantian/yolo-doclaynet/resolve/main/yolov11n-doclaynet.pt"  # try '.../yolov11s-doclaynet.pt'
DPI     = 350     # higher DPI -> better detection on small figures
IMGSZ   = 1536    # larger inference size
CONF    = 0.20    # relax to catch small/low-contrast figures
IOU     = 0.50
FIG_LABELS = {"figure", "image", "picture", "Figure", "Image"}  # model-dependent names
OUTDIR  = Path("doclayout_figs")
OUTDIR.mkdir(exist_ok=True, parents=True)

def render_pdf(pdf: Path, dpi=DPI):
    pages = []
    doc = fitz.open(pdf)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=mat, alpha=False)
        png = OUTDIR / f"page_{i+1:04d}.png"
        pix.save(png.as_posix())
        pages.append((i, page, png, pix.width, pix.height))
    return doc, pages

def detect_layout(png_path: Path, model: YOLO):
    r = model(png_path.as_posix(), imgsz=IMGSZ, conf=CONF, iou=IOU)[0]
    names = r.names
    boxes = []
    if r.boxes is not None and len(r.boxes):
        for xyxy, cls, conf in zip(r.boxes.xyxy.cpu().tolist(),
                                   r.boxes.cls.cpu().tolist(),
                                   r.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = map(int, xyxy)
            label = names[int(cls)]
            boxes.append({"label": label, "conf": float(conf), "bbox": [x1, y1, x2, y2]})
    return boxes, r  # r is used to save a preview if you want

def pdf_native_images(page):
    """
    Return a list of image bounding boxes in PDF coordinates for this page.
    Works on PyMuPDF 1.26.5 (uses get_image_rects on xrefs) and falls back to block parsing.
    """
    boxes = []

    # A) Preferred: xref -> rects
    try:
        for (xref, *_rest) in page.get_images(full=True):
            rects = page.get_image_rects(xref)  # <- correct for xref on 1.26.5
            for r in rects:
                boxes.append([int(r.x0), int(r.y0), int(r.x1), int(r.y1)])
    except Exception:
        pass

    # B) Fallback: parse page blocks (type==1 means image)
    if not boxes:
        try:
            d = page.get_text("dict")
            for blk in d.get("blocks", []):
                if blk.get("type") == 1 and "bbox" in blk:
                    x0, y0, x1, y1 = blk["bbox"]
                    boxes.append([int(x0), int(y0), int(x1), int(y1)])
        except Exception:
            pass

    return boxes

def pdf_to_image_coords(bbox_pdf, page, dpi=DPI):
    """Map PDF-space bbox to rendered PNG pixel coords."""
    zoom = dpi / 72.0
    x0, y0, x1, y1 = bbox_pdf
    return [int(x0*zoom), int(y0*zoom), int(x1*zoom), int(y1*zoom)]

def nms_union(a, b, iou=0.3):
    """Simple union: keep all boxes from a; add from b if IoU<tau with any in a."""
    def iou_xyxy(u, v):
        x1 = max(u[0], v[0]); y1 = max(u[1], v[1])
        x2 = min(u[2], v[2]); y2 = min(u[3], v[3])
        inter = max(0, x2-x1) * max(0, y2-y1)
        au = (u[2]-u[0]) * (u[3]-u[1])
        av = (v[2]-v[0]) * (v[3]-v[1])
        return inter / (au + av - inter + 1e-6)
    out = a[:]
    for bb in b:
        if all(iou_xyxy(bb, aa) < iou for aa in a):
            out.append(bb)
    return out

def main(pdf_path: str, out_json="layout_plus_figures.json"):
    pdf = Path(pdf_path)
    doc, pages = render_pdf(pdf)
    model = YOLO(WEIGHTS)

    results = []
    for pno, page, png, W, H in pages:
        # A) YOLO detections
        dets, r = detect_layout(png, model)
        # Save annotated preview if you want:
        (OUTDIR / "previews").mkdir(exist_ok=True)
        r.save(filename=str(OUTDIR / "previews" / f"page_{pno+1:04d}.jpg"))

        # B) PDF-native images -> convert to PNG coords
        native_pdf_boxes = pdf_native_images(page)
        native_png_boxes = [pdf_to_image_coords(bb, page) for bb in native_pdf_boxes]

        # Collect YOLO figure boxes
        yolo_figs = [d["bbox"] for d in dets if d["label"] in FIG_LABELS]
        # Union
        union_figs = nms_union(yolo_figs, native_png_boxes, iou=0.3)

        # Replace/augment detections with unioned figure boxes
        final_dets = []
        for d in dets:
            if d["label"] in FIG_LABELS:
                # skip; we’ll re-add from union to avoid dupes
                continue
            final_dets.append(d)
        for bb in union_figs:
            final_dets.append({"label": "figure", "conf": 1.0, "bbox": bb, "source": "union"})

        final_dets.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))
        results.append({
            "page": pno+1, "width": W, "height": H, "image": str(png),
            "detections": final_dets
        })

    Path(out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Wrote {out_json}\n🖼  Previews in {OUTDIR/'previews'}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default='/raid/ltnghia02/working/project/gd4/task_extract/marker/output_113.pdf')
    ap.add_argument("-o", "--out", default="layout_plus_figures.json")
    args = ap.parse_args()
    main(args.pdf, args.out)
