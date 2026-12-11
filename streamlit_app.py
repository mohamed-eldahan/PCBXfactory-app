"""
PCB defect detection - Streamlit app.

The models are loaded inside this app, so one process is enough:

    streamlit run streamlit_app.py

Weights are read from models/ next to this file (see the README). Every box is
reported in the pixel coordinates of the photo you uploaded.
"""
import datetime as dt
import io
import os
import re
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont

MAX_ZOOMS = 12
IMGSZ = 640
STRIDE = 512
NMS_IOU = 0.5
BATCH = 16
PALETTE = ["#e6194b", "#3cb44b", "#ffe119", "#0082c8", "#f58231", "#911eb4", "#46f0f0"]

# ─────────────── zoom helpers (no streamlit in here, so they are easy to test) ───────────────
def _font(size):
    """A font big enough to read on a 4000 px board. Falls back to the built-in one."""
    for path in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _colour(classes, name):
    return PALETTE[classes.index(name) % len(PALETTE)] if name in classes else PALETTE[0]


def _tag(draw, xy, text, fill, font):
    """A filled label with the detection number, readable even after the image is scaled down."""
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    draw.rectangle([x, y, x + w + 10, y + h + 10], fill=fill)
    draw.text((x + 5, y + 5), text, fill="white", font=font)


def zoom_crop(im, box, margin=0.6, out=360):
    """Crop a square of board around one box, scale it up, and draw the box back on the crop.

    The panel is always square so the panels line up in a grid, and the crop never leaves
    the photo, so a defect near an edge is shown with as much context as exists there.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(96.0, (1.0 + 2.0 * margin) * max(x2 - x1, y2 - y1))
    side = min(side, float(min(im.size)))

    left = min(max(0.0, cx - side / 2.0), im.size[0] - side)
    top = min(max(0.0, cy - side / 2.0), im.size[1] - side)
    crop = im.crop((int(left), int(top), int(left + side), int(top + side)))
    crop = crop.resize((out, out), Image.LANCZOS)

    scale = out / side
    draw = ImageDraw.Draw(crop)
    draw.rectangle([(x1 - left) * scale, (y1 - top) * scale,
                    (x2 - left) * scale, (y2 - top) * scale],
                   outline="#ff2d2d", width=max(2, out // 90))
    return crop


def annotate(im, dets, classes):
    """The board with every box drawn on it and a big number, so the table and the zoom panels match."""
    out = im.copy()
    draw = ImageDraw.Draw(out)
    line = max(3, max(im.size) // 250)
    font = _font(max(16, max(im.size) // 55))
    for n, d in enumerate(dets, 1):
        colour = _colour(classes, d["class"])
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=line)
        _tag(draw, (x1, max(0, y1 - line * 7)), str(n), colour, font)
    return out
# ─────────────── end zoom helpers ───────────────
# ─────────────── report helpers (no streamlit in here, so they are easy to test) ───────────────
INK = "#1f2933"
MUTED = "#64748b"
ACCENT = "#0f766e"
ACCENT_LIGHT = "#e6f4f1"
RULE = "#d9e2e8"
WARN_BG = "#fdf1d6"
WARN_INK = "#7a5300"


def build_report(image, image_name, models, settings, device="", preview_note=None, stamp=None):
    """Build the PDF report and return it as bytes.

    image        : the PIL image every model was run on
    image_name   : shown in the header and on the cover
    models       : one dict per model, with key, label, classes, training, detections, tiles, conf
    settings     : the run settings printed on the cover, conf / tile / margin
    device       : what the API ran on, cuda or cpu
    preview_note : when set, every page carries a layout-preview banner (used for the sample PDF)
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph,
                                        SimpleDocTemplate, Spacer, Table, TableStyle)
    except ImportError as exc:
        raise RuntimeError("The PDF report needs reportlab. In the venv run: pip install reportlab") from exc

    page_w, page_h = A4
    margin = 15 * mm
    width = page_w - 2 * margin

    ink = colors.HexColor(INK)
    muted = colors.HexColor(MUTED)
    accent = colors.HexColor(ACCENT)
    tint = colors.HexColor(ACCENT_LIGHT)
    line = colors.HexColor(RULE)

    H1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=ink, spaceAfter=3)
    SUB = ParagraphStyle("SUB", fontName="Helvetica", fontSize=9, leading=12.5, textColor=muted, spaceAfter=8)
    H2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=13, leading=16.5, textColor=ink, spaceAfter=2)
    H3 = ParagraphStyle("H3", fontName="Helvetica-Bold", fontSize=9.5, leading=12.5, textColor=accent,
                        spaceBefore=10, spaceAfter=4)
    BODY = ParagraphStyle("BODY", fontName="Helvetica", fontSize=8.6, leading=11.8, textColor=ink, spaceAfter=5)
    SMALL = ParagraphStyle("SMALL", fontName="Helvetica", fontSize=7.2, leading=9.6, textColor=muted)
    CELL = ParagraphStyle("CELL", fontName="Helvetica", fontSize=7.6, leading=10, textColor=ink)
    CELLB = ParagraphStyle("CELLB", fontName="Helvetica-Bold", fontSize=7.6, leading=10, textColor=ink)
    CAP = ParagraphStyle("CAP", fontName="Helvetica", fontSize=7, leading=9, textColor=ink, alignment=1)
    NOTE = ParagraphStyle("NOTE", fontName="Helvetica-Bold", fontSize=8, leading=11,
                          textColor=colors.HexColor(WARN_INK), spaceAfter=8)

    def _rl(pil, max_w, max_h):
        """A PIL image as a reportlab flowable, scaled to fit the box it is given."""
        raw = io.BytesIO()
        pil.convert("RGB").save(raw, format="JPEG", quality=88)
        raw.seek(0)
        w, h = pil.size
        s = min(max_w / float(w), max_h / float(h))
        return RLImage(raw, width=w * s, height=h * s)

    def _kv(rows, w1=0.26, total=None):
        total = total or width
        t = Table([[Paragraph(str(a), CELLB), Paragraph(str(b), CELL)] for a, b in rows],
                  colWidths=[total * w1, total * (1 - w1)])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("BACKGROUND", (0, 0), (0, -1), tint),
            ("LINEBELOW", (0, 0), (-1, -2), 0.4, line),
            ("BOX", (0, 0), (-1, -1), 0.4, line),
        ]))
        return t

    def _panel(per_row):
        """The widest a zoom panel can be in a row of per_row panels, with a little air on each side."""
        return (width - 8 * per_row) / float(per_row) - 10

    def _panel(per_row):
        """The widest a zoom panel can be in a row of per_row panels, with a little air on each side."""
        return (width - 8 * per_row) / float(per_row) - 10

    def _chrome(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(margin, page_h - margin + 14, "PCB defect detection report")
        canvas.drawRightString(page_w - margin, page_h - margin + 14, image_name)
        canvas.setStrokeColor(line)
        canvas.setLineWidth(0.5)
        canvas.line(margin, page_h - margin + 10, page_w - margin, page_h - margin + 10)
        canvas.line(margin, margin - 6, page_w - margin, margin - 6)
        canvas.drawString(margin, margin - 16, "Made with the PCB defect detector app")
        canvas.drawRightString(page_w - margin, margin - 16, "page %d" % doc.page)
        if preview_note:
            canvas.setFillColor(colors.HexColor(WARN_BG))
            canvas.rect(0, page_h - 15, page_w, 15, stroke=0, fill=1)
            canvas.setFillColor(colors.HexColor(WARN_INK))
            canvas.setFont("Helvetica-Bold", 7)
            canvas.drawCentredString(page_w / 2.0, page_h - 10.5,
                                     "LAYOUT PREVIEW - boxes, confidences and training values in this file are "
                                     "placeholders, not model output")
        canvas.restoreState()

    story = [Paragraph("PCB defect detection report", H1)]
    when = stamp or dt.datetime.now().strftime("%d %b %Y, %H:%M")
    story.append(Paragraph("%s &nbsp;&nbsp;|&nbsp;&nbsp; %s &nbsp;&nbsp;|&nbsp;&nbsp; %d x %d px"
                           % (image_name, when, image.size[0], image.size[1]), SUB))
    if preview_note:
        story.append(Paragraph(preview_note, NOTE))

    total = sum(len(m.get("detections") or []) for m in models)
    story.append(_kv([
        ("Models", ", ".join(m["key"] for m in models) or "none"),
        ("Confidence", "%.2f" % settings.get("conf", 0.25)),
        ("Tiling", "on, 640 px tiles with overlap" if settings.get("tile", True)
                   else "off, the whole image resized to 640 px"),
        ("Zoom panels", "up to %d per model, margin %.1f" % (MAX_ZOOMS, settings.get("margin", 0.6))),
        ("Detections", "%d in total" % total),
        ("Device", device or "not reported"),
    ]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("1. Original image", H2))
    story.append(_rl(image, width, page_h - 2 * margin - 230))
    story.append(Paragraph("The photo as uploaded. Every section below is this same photo run through one model.", SMALL))

    for i, m in enumerate(models, start=2):
        dets = m.get("detections") or []
        classes = m.get("classes") or []
        story.append(PageBreak())
        story.append(Paragraph("%d. Model %s - %s" % (i, m["key"], m.get("label", "")), H2))
        story.append(Paragraph("%d detection(s) in %d tile(s) at confidence %.2f"
                               % (len(dets), m.get("tiles", 1), m.get("conf", settings.get("conf", 0))), SUB))

        if dets:
            story.append(_rl(annotate(image, dets, classes), width, page_h - 2 * margin - 260))
            story.append(Paragraph("Each number on the board matches the row in the table and the zoom panel below.", SMALL))
            story.append(Spacer(1, 10))

            head = ["#", "defect", "conf", "x1", "y1", "x2", "y2", "size (px)"]
            rows = [[Paragraph(h, CELLB) for h in head]]
            for n, d in enumerate(dets, 1):
                b = d["box"]
                rows.append([Paragraph(str(n), CELL), Paragraph(str(d["class"]), CELL),
                             Paragraph("%.2f" % d["conf"], CELL)]
                            + [Paragraph("%.0f" % v, CELL) for v in b]
                            + [Paragraph("%.0f x %.0f" % (b[2] - b[0], b[3] - b[1]), CELL)])
            table = Table(rows, colWidths=[width * x for x in (0.06, 0.2, 0.09, 0.105, 0.105, 0.105, 0.105, 0.23)],
                          repeatRows=1)
            table.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 0), (-1, 0), tint),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("LINEBELOW", (0, 1), (-1, -1), 0.35, line),
                ("BOX", (0, 0), (-1, -1), 0.5, line),
            ]))
            story.append(table)

            story.append(Paragraph("Zoom on each detection", H3))
            cells = []
            for n, d in enumerate(dets[:MAX_ZOOMS], 1):
                b = d["box"]
                crop = zoom_crop(image, b, margin=settings.get("margin", 0.6), out=300)
                cells.append([_rl(crop, (width - 24) / 3.0, 150),
                              Paragraph("#%d &nbsp; %s &nbsp; %.2f<br/>%.0f x %.0f px"
                                        % (n, d["class"], d["conf"], b[2] - b[0], b[3] - b[1]), CAP)])
            grid = []
            for r in range(0, len(cells), 3):
                row = cells[r:r + 3]
                while len(row) < 3:
                    row.append("")
                grid.append(row)
            col_w = (width - 24) / 3.0
            gt = Table(grid, colWidths=[col_w, col_w, col_w])
            gt.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(gt)
            if len(dets) > MAX_ZOOMS:
                story.append(Paragraph("Showing the first %d of %d detections. Raise the confidence threshold to "
                                       "keep only the strongest ones." % (MAX_ZOOMS, len(dets)), SMALL))
        else:
            story.append(Paragraph("This model found nothing on this photo at this confidence.", BODY))
            story.append(_rl(image, width, page_h - 2 * margin - 260))

    story.append(PageBreak())
    story.append(Paragraph("%d. Summary: what each model was trained on" % (len(models) + 2), H2))
    story.append(Paragraph("Read from each run folder next to the weights (Ultralytics writes args.yaml there). "
                           "A model can only name the classes it was trained on, so the same board can come back "
                           "with different classes from different models, and a confidence from one model is not "
                           "comparable with a confidence from another.", BODY))

    for m in models:
        tr = m.get("training") or {}
        per = {}
        for d in m.get("detections") or []:
            per[d["class"]] = per.get(d["class"], 0) + 1
        found = ", ".join("%s x%d" % (k, v) for k, v in sorted(per.items(), key=lambda kv: (-kv[1], kv[0])))
        rows = [("Trained on", tr.get("trained_on") or m.get("label", "not recorded")),
                ("Dataset file", tr.get("data") or "not recorded in args.yaml"),
                ("Epochs", tr.get("epochs") or "not recorded"),
                ("Image size", tr.get("imgsz") or "not recorded"),
                ("Batch", tr.get("batch") or "not recorded"),
                ("Started from", tr.get("model") or "not recorded"),
                ("Classes", ", ".join(m.get("classes") or []) or "not recorded"),
                ("Found here", found or "nothing at this confidence")]
        if tr.get("map50") is not None:
            rows.insert(1, ("mAP50, own test split", "%.3f" % float(tr["map50"])))
        story.append(KeepTogether([Paragraph("Model %s - %s" % (m["key"], m.get("label", "")), H3), _kv(rows)]))

    story.append(Spacer(1, 6))
    story.append(Paragraph("Every box above is in the pixel coordinates of the original photo, so the numbers can be "
                           "checked against it. With tiling on, the photo was cut into overlapping 640 px tiles and "
                           "the boxes were merged afterwards, which is why one defect can appear in two neighbouring "
                           "tiles. A blank section means that model found nothing at the confidence used.", SMALL))

    raw = io.BytesIO()
    doc = SimpleDocTemplate(raw, pagesize=A4, leftMargin=margin, rightMargin=margin,
                            topMargin=margin + 8, bottomMargin=margin + 12,
                            title="PCB defect detection report - %s" % image_name,
                            author="PCB defect detector app",
                            subject="One photo through every trained model")
    doc.build(story, onFirstPage=_chrome, onLaterPages=_chrome)
    return raw.getvalue()
# ─────────────── end report helpers ───────────────

# ─────────────── models ───────────────
MODELS_DIR = Path(os.getenv("PCB_MODELS_DIR", "models"))

# key -> (file name in models/, label, training facts printed in the PDF report)
SPECS = {
    "A": ("A_best.pt", "trained on DsPCBSD+ (source), 60 epochs",
          {"trained_on": "DsPCBSD+ (source)", "epochs": 60, "imgsz": IMGSZ, "map50": 0.853}),
    "C": ("C_best.pt", "A fine-tuned on PCB-IND (target), 40 epochs",
          {"trained_on": "PCB-IND (target)", "epochs": 40, "imgsz": IMGSZ, "map50": 0.772}),
    "D": ("D_best.pt", "control: COCO weights fine-tuned on PCB-IND only",
          {"trained_on": "PCB-IND only (control)", "epochs": 40, "imgsz": IMGSZ, "map50": 0.764}),
    "H": ("H_best.pt", "A fine-tuned on the Peking synthetic set",
          {"trained_on": "Peking PCB (synthetic)", "epochs": 40, "imgsz": IMGSZ, "map50": 0.991}),
}


def available_models():
    """The weights that are actually in models/, under the names SPECS expects.

    Any other .pt in that folder is still listed, using the first part of its
    file name as the key, so a renamed file does not silently disappear.
    """
    found = {}
    if not MODELS_DIR.is_dir():
        return found
    for key, (fname, label, training) in SPECS.items():
        p = MODELS_DIR / fname
        if p.is_file():
            found[key] = {"key": key, "path": str(p), "label": label, "training": training}
    known = {Path(v["path"]).name for v in found.values()}
    for p in sorted(MODELS_DIR.glob("*.pt")):
        if p.name in known:
            continue
        key = re.split(r"[_\-. ]", p.stem)[0][:4].upper()
        found[key] = {"key": key, "path": str(p), "label": p.stem.replace("_", " "), "training": {}}
    return found


@st.cache_resource(show_spinner=False)
def load_model(path):
    """Load a YOLO checkpoint once per process. Loading is the slow part, not inference."""
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_resource(show_spinner=False)
def device_name():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def class_names(model):
    names = getattr(model, "names", None) or {}
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


# ─────────────── inference ───────────────
def _positions(length, tile, stride):
    """Where to start each tile along one axis, so the last tile always reaches the edge."""
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] + tile < length:
        pos.append(length - tile)
    return pos


def _nms(dets, thr):
    """Class-aware greedy NMS over (cls, conf, x1, y1, x2, y2), needed once tiles overlap."""
    keep = []
    for d in sorted(dets, key=lambda t: -t[1]):
        ok = True
        for k in keep:
            if k[0] != d[0]:
                continue
            ix1, iy1 = max(k[2], d[2]), max(k[3], d[3])
            ix2, iy2 = min(k[4], d[4]), min(k[5], d[5])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (k[4] - k[2]) * (k[5] - k[3]) + (d[4] - d[2]) * (d[5] - d[3]) - inter
            if union > 0 and inter / union > thr:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def predict(model, im, conf, tile=True, tile_px=IMGSZ, stride=STRIDE):
    """Run the model on the whole photo, in overlapping tiles when it is large.

    Returns (detections in original pixel coordinates, number of tiles used).
    A defect smaller than a few dozen pixels disappears when a 4000 px board is
    squashed into 640 px, which is why the photo is tiled instead of resized.
    """
    names = class_names(model)
    W, H = im.size
    if tile and max(W, H) > 1.5 * tile_px:
        offs = [(tx, ty) for ty in _positions(H, tile_px, stride) for tx in _positions(W, tile_px, stride)]
        crops = [im.crop((tx, ty, min(tx + tile_px, W), min(ty + tile_px, H))) for tx, ty in offs]
    else:
        offs, crops = [(0, 0)], [im]

    raw = []
    for i in range(0, len(crops), BATCH):
        results = model.predict(crops[i:i + BATCH], imgsz=tile_px, conf=conf, verbose=False)
        for r, (ox, oy) in zip(results, offs[i:i + BATCH]):
            b = getattr(r, "boxes", None)
            if b is None or len(b) == 0:
                continue
            for c, sc, xy in zip(b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()):
                x1, y1, x2, y2 = [float(v) for v in xy]
                raw.append((int(c), float(sc), x1 + ox, y1 + oy, x2 + ox, y2 + oy))

    dets = [{"class": names[c] if c < len(names) else str(c),
             "conf": round(sc, 3),
             "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]}
            for c, sc, x1, y1, x2, y2 in _nms(raw, NMS_IOU)]
    dets.sort(key=lambda d: -d["conf"])
    return dets, len(crops)


# ─────────────── page ───────────────
st.set_page_config(page_title="PCB defect detection", layout="wide")
st.title("PCB defect detection")
st.caption("YOLO11 detectors fine-tuned on PCB surface-defect datasets. Upload a board photo; "
           "every box is in the pixel coordinates of your photo.")

detectors = available_models()
if not detectors:
    st.error(f"No weights found in {MODELS_DIR.resolve()}. Copy the best.pt files into models/ "
             "(A_best.pt, C_best.pt, ... - see the README), then reload this page.")
    st.stop()

with st.sidebar:
    st.header("What to run")
    key = st.selectbox("Model", list(detectors), format_func=lambda k: f"{k} - {detectors[k]['label']}")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    tile = st.checkbox("Tile large images", value=True,
                       help="Cuts the photo into overlapping 640 px tiles so small defects are not shrunk away.")
    show_zoom = st.checkbox("Zoom on each detection", value=True,
                            help="Adds one enlarged panel per detection under the table.")
    zoom_margin = st.slider("Zoom margin", 0.2, 2.0, 0.6, 0.1,
                            help="How much board to keep around each box in the zoom panels.")
    st.divider()
    st.caption(f"Device: {device_name()}")

up = st.file_uploader("Upload a PCB photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
if up is None:
    st.info("Upload an image to run it.")
    st.stop()

im = Image.open(up).convert("RGB")
model = load_model(detectors[key]["path"])
classes = class_names(model)

left, right = st.columns(2)
left.image(im, caption=f"input ({im.size[0]} x {im.size[1]} px)", width="stretch")

with st.spinner(f"Running model {key}..."):
    dets, n_tiles = predict(model, im, conf, tile=tile)

if not dets:
    right.image(im, caption="no detections", width="stretch")
    st.warning("Nothing found at this confidence with this model. Lower the slider, try another model, "
               "or check that the defects in this photo are about the size this model was trained on. "
               "You can still build the PDF report below with the other models.")
else:
    right.image(annotate(im, dets, classes),
                caption=f"{len(dets)} detection(s), numbered like the zoom panels", width="stretch")

    st.subheader(f"{len(dets)} detection(s) with model {key}, in {n_tiles} tile(s)")
    st.dataframe(
        [{"n": n, "class": d["class"], "conf": d["conf"],
          "x1": d["box"][0], "y1": d["box"][1], "x2": d["box"][2], "y2": d["box"][3],
          "w": round(d["box"][2] - d["box"][0], 1), "h": round(d["box"][3] - d["box"][1], 1)}
         for n, d in enumerate(dets, 1)],
    )

    if show_zoom:
        st.subheader("Zoom on each detection")
        st.caption("Each panel is the board cropped around one box and scaled up, so a 70 px defect "
                   "is no longer a dot. The number matches the box in the overview above.")
        cols = st.columns(3)
        for n, d in enumerate(dets[:MAX_ZOOMS], 1):
            w = d["box"][2] - d["box"][0]
            h = d["box"][3] - d["box"][1]
            cols[(n - 1) % 3].image(zoom_crop(im, d["box"], margin=zoom_margin),
                                    caption=f"#{n}  {d['class']}  {d['conf']:.2f}  ({w:.0f} x {h:.0f} px)",
                                    width="stretch")
        if len(dets) > MAX_ZOOMS:
            st.caption(f"Showing the first {MAX_ZOOMS} of {len(dets)}. Raise the confidence threshold "
                       "to keep only the strongest ones.")

    buf = io.BytesIO()
    annotate(im, dets, classes).save(buf, format="JPEG", quality=92)
    st.download_button("Download the annotated image", buf.getvalue(),
                       file_name=f"{up.name.rsplit('.', 1)[0]}_{key}_pred.jpg", mime="image/jpeg")

st.divider()
st.subheader("PDF report")
st.caption("Runs this photo through every model you tick and writes one PDF: the original photo, one section "
           "per model with its name, its boxes and a zoom panel per defect, and a last page saying what each "
           "model was trained on.")
picked = st.multiselect("Models in the report", list(detectors), default=list(detectors),
                        format_func=lambda k: f"{k} - {detectors[k]['label']}")

if st.button("Build the PDF report", type="primary", disabled=not picked):
    progress = st.progress(0.0)
    results, failed = [], []
    for i, k in enumerate(picked, start=1):
        progress.progress((i - 1) / float(len(picked)), text=f"Running model {k} ({i} of {len(picked)})")
        try:
            m = load_model(detectors[k]["path"])
            d, n = predict(m, im, conf, tile=tile)
        except Exception as exc:
            failed.append(f"{k}: {exc}")
            continue
        results.append({"key": k, "label": detectors[k]["label"], "classes": class_names(m),
                        "training": detectors[k].get("training") or {},
                        "detections": d, "tiles": n, "conf": conf})
    progress.progress(1.0, text="Building the PDF")
    if failed:
        st.error("These models did not run, so they are not in the report: " + "; ".join(failed))
    if results:
        pdf = build_report(im, up.name, results,
                           {"conf": conf, "tile": tile, "margin": zoom_margin},
                           device=device_name())
        st.session_state["report"] = {
            "for": up.name,
            "pdf": pdf,
            "name": f"{up.name.rsplit('.', 1)[0]}_report.pdf",
            "note": "%d model(s), %d detection(s) in total, confidence %.2f, tiling %s"
                    % (len(results), sum(len(m["detections"]) for m in results), conf,
                       "on" if tile else "off"),
        }
    progress.empty()

report = st.session_state.get("report")
if report and report.get("for") == up.name:
    st.success(f"Report ready: {report['note']}.")
    st.download_button("Download the PDF report", report["pdf"],
                       file_name=report["name"], mime="application/pdf")
