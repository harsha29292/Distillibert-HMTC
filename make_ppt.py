"""Generate DB-BHCN + CAHI presentation (8 slides)."""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE_TYPE, MSO_CONNECTOR_TYPE

# ── colour palette ──────────────────────────────────────────────────────────
C_DARK   = RGBColor(0x1A, 0x1A, 0x2E)   # slide background / deep navy
C_ACCENT = RGBColor(0x16, 0x21, 0x3E)   # card / box background
C_BLUE   = RGBColor(0x0F, 0x3D, 0x91)   # headings / arrows
C_TEAL   = RGBColor(0x00, 0xB4, 0xD8)   # highlights
C_GREEN  = RGBColor(0x06, 0xD6, 0xA0)   # accent bullets
C_GOLD   = RGBColor(0xFF, 0xD1, 0x66)   # key numbers / emphasis
C_WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
C_LGRAY  = RGBColor(0xCC, 0xCC, 0xDD)
C_RED    = RGBColor(0xEF, 0x47, 0x6F)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

prs = Presentation()
prs.slide_width  = SLIDE_W
prs.slide_height = SLIDE_H

blank_layout = prs.slide_layouts[6]   # truly blank


# ── helpers ──────────────────────────────────────────────────────────────────
def bg(slide, color=C_DARK):
    """Fill slide background with a solid colour."""
    bg_xml = slide.background
    fill   = bg_xml.fill
    fill.solid()
    fill.fore_color.rgb = color


def box(slide, left, top, width, height,
        fill=None, line_color=None, line_width=Pt(1)):
    """Add a rectangle shape; return it."""
    shp = slide.shapes.add_shape(
        1,   # 1 = MSO_SHAPE_TYPE.RECTANGLE
        left, top, width, height)
    shp.line.width = line_width
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    else:
        shp.fill.background()   # transparent
    if line_color:
        shp.line.color.rgb = line_color
    else:
        shp.line.fill.background()
    return shp


def text_box(slide, left, top, width, height, txt,
             font_size=Pt(14), bold=False, color=C_WHITE,
             align=PP_ALIGN.LEFT, wrap=True):
    txb = slide.shapes.add_textbox(left, top, width, height)
    tf  = txb.text_frame
    tf.word_wrap = wrap
    p   = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = txt
    run.font.size  = font_size
    run.font.bold  = bold
    run.font.color.rgb = color
    return txb


def label_box(slide, left, top, width, height,
              txt, font_size=Pt(12), bold=True,
              fill=C_BLUE, text_color=C_WHITE, radius=None):
    """Filled rounded box with centred text."""
    shp = slide.shapes.add_shape(5,   # 5 = ROUNDED_RECTANGLE
                                 left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    tf = shp.text_frame
    tf.word_wrap = True
    from pptx.util import Pt
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = txt
    run.font.size  = font_size
    run.font.bold  = bold
    run.font.color.rgb = text_color
    return shp


def heading(slide, txt, top=Inches(0.25), size=Pt(30)):
    """Slide heading bar."""
    bx = box(slide, 0, top, SLIDE_W, Inches(0.65), fill=C_BLUE)
    tf = bx.text_frame
    p  = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = txt
    run.font.size  = size
    run.font.bold  = True
    run.font.color.rgb = C_WHITE
    return bx


def arrow(slide, x1, y1, x2, y2, color=C_TEAL, width=Pt(2)):
    """Draw a straight connector arrow."""
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR_TYPE.STRAIGHT,
        x1, y1, x2, y2)
    connector.line.color.rgb = color
    connector.line.width = width


def bullet_frame(slide, left, top, width, height,
                 items, font_size=Pt(14), head=None,
                 head_color=C_TEAL, item_color=C_WHITE,
                 fill=C_ACCENT):
    """Card with optional heading + bullet list."""
    card = box(slide, left, top, width, height, fill=fill,
               line_color=C_TEAL, line_width=Pt(1.5))
    # heading
    ty = top + Inches(0.12)
    if head:
        text_box(slide, left + Inches(0.15), ty,
                 width - Inches(0.3), Inches(0.35),
                 head, font_size=Pt(15), bold=True, color=head_color)
        ty += Inches(0.38)
    # bullets
    for item in items:
        text_box(slide, left + Inches(0.2), ty,
                 width - Inches(0.4), Inches(0.38),
                 f"• {item}", font_size=font_size, color=item_color)
        ty += Inches(0.35)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)

# Big accent bar
box(sl, 0, Inches(2.8), SLIDE_W, Inches(1.9), fill=C_BLUE)

text_box(sl, Inches(0.8), Inches(0.5), Inches(11.7), Inches(1.0),
         "DB-BHCN + CAHI",
         font_size=Pt(52), bold=True, color=C_GOLD, align=PP_ALIGN.CENTER)

text_box(sl, Inches(0.8), Inches(1.55), Inches(11.7), Inches(0.8),
         "DistilBERT-based Branching Hierarchical Classification Network",
         font_size=Pt(22), bold=False, color=C_LGRAY, align=PP_ALIGN.CENTER)

text_box(sl, Inches(0.8), Inches(2.9), Inches(11.7), Inches(0.6),
         "with Confidence-Aware Hierarchical Inference (CAHI)",
         font_size=Pt(26), bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

text_box(sl, Inches(0.8), Inches(3.6), Inches(11.7), Inches(0.6),
         "Hierarchical Product Classification on Walmart 30k Dataset",
         font_size=Pt(20), bold=False, color=C_TEAL, align=PP_ALIGN.CENTER)

# Three tag pills
tags = ["DistilBERT", "Hierarchical NLP", "Confidence Abstention"]
for i, tag in enumerate(tags):
    lx = Inches(2.8 + i * 2.8)
    label_box(sl, lx, Inches(5.2), Inches(2.4), Inches(0.5),
              tag, font_size=Pt(14), fill=C_ACCENT, text_color=C_TEAL)

text_box(sl, Inches(0.5), Inches(6.9), Inches(12.3), Inches(0.4),
         "Mini-Project Presentation  |  2-Level Category Classification",
         font_size=Pt(13), color=C_LGRAY, align=PP_ALIGN.CENTER)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Problem Definition & Specification
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)
heading(sl, "Problem Definition & Specification")

# Problem statement card
bullet_frame(sl, Inches(0.3), Inches(1.05), Inches(6.1), Inches(3.3),
             items=[
                 "30,000 Walmart products, each with a Product Name",
                 "Category path: 'Level-1 > Level-2'  (e.g. Electronics > Laptops)",
                 "Input: raw product name text string",
                 "Output: BOTH Level-1 class AND Level-2 subclass",
                 "Hierarchy constraint: L2 must be a child of predicted L1",
             ],
             head="Core Task", head_color=C_GOLD, font_size=Pt(13))

# Challenges card
bullet_frame(sl, Inches(6.6), Inches(1.05), Inches(6.4), Inches(3.3),
             items=[
                 "Severe class imbalance (Sports 11k vs Electronics 56 samples)",
                 "Flat classifiers ignore parent-child relationships",
                 "Errors at L1 propagate and corrupt L2 predictions",
                 "No confidence signal: model predicts even when uncertain",
                 "Same subcategory name can appear under different L1 parents",
             ],
             head="Key Challenges", head_color=C_RED, font_size=Pt(13))

# Spec box bottom
box(sl, Inches(0.3), Inches(4.5), Inches(12.7), Inches(0.06), fill=C_TEAL)

bullet_frame(sl, Inches(0.3), Inches(4.6), Inches(12.7), Inches(2.6),
             items=[
                 "Spec Metric 1 — Accuracy (L1 & L2) on non-abstained samples",
                 "Spec Metric 2 — Coverage: fraction of samples the model answers",
                 "Spec Metric 3 — Hierarchy Violation Rate: parent(L2 pred) ≠ L1 pred",
                 "Spec Metric 4 — AU(PRC): micro-averaged area under precision-recall curve at L2",
                 "Operating point: tau = 0.6 for both levels; sweep tau ∈ {0.3 … 0.9}",
             ],
             head="Evaluation Specification", head_color=C_TEAL, font_size=Pt(13),
             fill=RGBColor(0x10, 0x28, 0x50))


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Dataset: Walmart 30k
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)
heading(sl, "Dataset — Walmart 30k Product Catalogue")

# Stats strip
stats = [
    ("~30,000", "Products"),
    ("2 Levels", "Hierarchy Depth"),
    ("~27", "Level-1 Categories"),
    ("~415+", "Level-2 Sub-categories"),
    ("80 / 10 / 10", "Train / Val / Test Split"),
]
for i, (val, lbl) in enumerate(stats):
    lx = Inches(0.25 + i * 2.57)
    label_box(sl, lx, Inches(1.05), Inches(2.4), Inches(0.8),
              val, font_size=Pt(18), bold=True, fill=C_BLUE, text_color=C_GOLD)
    text_box(sl, lx, Inches(1.87), Inches(2.4), Inches(0.3),
             lbl, font_size=Pt(11), color=C_LGRAY, align=PP_ALIGN.CENTER)

# Pipeline diagram (text-based)
box(sl, Inches(0.3), Inches(2.3), Inches(12.7), Inches(2.5), fill=C_ACCENT,
    line_color=C_TEAL, line_width=Pt(1.5))
text_box(sl, Inches(0.5), Inches(2.35), Inches(4.0), Inches(0.35),
         "Data Preprocessing Pipeline", font_size=Pt(14), bold=True, color=C_TEAL)

steps = [
    ("1. Load CSV", "Read 'Product Name' +\n'Category' columns"),
    ("2. Detect Separator", "Auto-detect ' > ' or ' | '\nfrom first 200 rows"),
    ("3. Parse 2-Level Path", "Split into Level-1 string\nand Level-2 string"),
    ("4. Encode Labels", "L1: keyed on L1 string\nL2: keyed on (L1, L2) pair\n→ guarantees 1 parent per L2"),
    ("5. 8:1:1 Split", "Fixed seed=42\nShuffle, no stratify\n(L2 space too fine-grained)"),
    ("6. DistilBERT Tokenise", "AutoTokenizer\nmax_len=64, pad/truncate"),
]
box_w = Inches(2.0)
for i, (step, detail) in enumerate(steps):
    lx = Inches(0.4 + i * 2.08)
    label_box(sl, lx, Inches(2.75), box_w, Inches(0.38),
              step, font_size=Pt(11), bold=True, fill=C_BLUE, text_color=C_WHITE)
    text_box(sl, lx, Inches(3.17), box_w, Inches(0.85),
             detail, font_size=Pt(10), color=C_LGRAY)
    if i < 5:
        arrow(sl, lx + box_w, Inches(2.95),
              lx + box_w + Inches(0.08), Inches(2.95), color=C_TEAL)

# Design choices note
bullet_frame(sl, Inches(0.3), Inches(4.9), Inches(12.7), Inches(2.35),
             items=[
                 "L2 keyed on (L1, L2) pair — prevents ambiguity when same subcategory name appears under multiple L1 parents",
                 "Inverse-frequency class weights with sqrt-dampening: weight = sqrt( N / (K × count) ), normalised to mean 1.0",
                 "Windows-safe DataLoaders with num_workers=0 to avoid multiprocessing / tokenizer fork issues",
                 "Category separator auto-detection: spec says ' > ' but Kaggle CSV uses ' | ' — detected from data",
             ],
             head="Key Design Decisions", head_color=C_GREEN, font_size=Pt(12),
             fill=RGBColor(0x0A, 0x1A, 0x35))


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 4 — System Architecture (pipeline overview diagram)
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)
heading(sl, "System Architecture — End-to-End Pipeline")

# ── Row 1: data → tokenise → encoder ─────────────────────────────────────
R1 = Inches(1.3)
comps = [
    (Inches(0.3),  Inches(2.1), "Raw Product\nName Text",   C_BLUE),
    (Inches(2.65), Inches(2.1), "DistilBERT\nTokenizer",    C_BLUE),
    (Inches(5.0),  Inches(2.1), "DistilBERT\nEncoder",      RGBColor(0x8B,0x00,0x8B)),
    (Inches(7.35), Inches(2.1), "CLS Token\n[B, 768]",      RGBColor(0x00,0x5F,0x73)),
]
BW = Inches(2.1); BH = Inches(0.75)
for lx, ly, lbl, col in comps:
    label_box(sl, lx, ly, BW, BH, lbl, font_size=Pt(13), fill=col)

for i in range(len(comps) - 1):
    cx = comps[i][0] + BW
    cy = comps[i][1] + BH / 2
    arrow(sl, cx, cy, cx + Inches(0.3), cy)

# Level-1 head
L1X, L1Y = Inches(7.35), Inches(3.3)
label_box(sl, L1X, L1Y, BW, BH,
          "L1 Head\nLinear(768→L1)\nLayerNorm+Dropout", font_size=Pt(11),
          fill=RGBColor(0xC7,0x00,0x39))

arrow(sl, Inches(7.35) + BW/2, Inches(2.85),
          Inches(7.35) + BW/2, L1Y, color=C_GOLD)

# P1 and A1 outputs
label_box(sl, Inches(5.8), Inches(3.3), Inches(1.3), BH,
          "P1\nLogSoftmax\n(L1 probs)", font_size=Pt(10),
          fill=RGBColor(0x9B,0x22,0x35), text_color=C_GOLD)
arrow(sl, L1X, L1Y + BH/2, Inches(5.8) + Inches(1.3), L1Y + BH/2)

label_box(sl, Inches(9.75), Inches(3.3), Inches(1.3), BH,
          "A1\nReLU hidden\n(L1 act)", font_size=Pt(10),
          fill=RGBColor(0x9B,0x22,0x35), text_color=C_GOLD)
arrow(sl, L1X + BW, L1Y + BH/2, Inches(9.75), L1Y + BH/2)

# DFI concat
CONCX, CONCY = Inches(9.75), Inches(4.4)
label_box(sl, CONCX, CONCY, Inches(2.4), Inches(0.65),
          "DFI Concat: [CLS ++ A1]\n[B, 768+L1]", font_size=Pt(11),
          fill=RGBColor(0x00,0x72,0x50), text_color=C_GOLD)
# arrows into concat
arrow(sl, Inches(7.35) + BW/2, Inches(2.85)+BH,
          Inches(9.75) + Inches(1.2), CONCY, color=C_TEAL)
arrow(sl, Inches(9.75) + Inches(0.65), Inches(3.3) + BH,
          Inches(9.75) + Inches(1.2), CONCY, color=C_GOLD)

# Level-2 head
L2X, L2Y = Inches(9.75), Inches(5.25)
label_box(sl, L2X, L2Y, Inches(2.4), BH,
          "L2 Head\nLinear(768+L1→L2)\nLayerNorm+Dropout", font_size=Pt(11),
          fill=RGBColor(0xC7,0x00,0x39))
arrow(sl, Inches(9.75) + Inches(1.2), CONCY + Inches(0.65),
          Inches(9.75) + Inches(1.2), L2Y, color=C_GREEN)

label_box(sl, Inches(7.35), Inches(5.25), Inches(2.1), BH,
          "P2\nLogSoftmax\n(L2 probs)", font_size=Pt(11),
          fill=RGBColor(0x9B,0x22,0x35), text_color=C_GOLD)
arrow(sl, L2X, L2Y + BH/2, Inches(7.35) + BW, L2Y + BH/2)

# Loss components (left side)
loss_items = [
    (Inches(0.3), Inches(3.3), "Local NLL Loss\n(L1 + L2 levels)",     C_BLUE),
    (Inches(0.3), Inches(4.1), "Hierarchical Loss\n(parent-child)",     C_BLUE),
    (Inches(0.3), Inches(4.9), "Total Loss\nλ_L·L_local + λ_H·L_hier", RGBColor(0x06,0x82,0x5C)),
]
for lx, ly, txt, col in loss_items:
    label_box(sl, lx, ly, Inches(2.1), Inches(0.65), txt,
              font_size=Pt(10), fill=col, text_color=C_WHITE)

arrow(sl, Inches(5.8) + Inches(0.65), Inches(3.3) + BH/2,
          Inches(2.4), Inches(3.3) + BH/2, color=C_RED)
arrow(sl, Inches(2.1), Inches(3.62), Inches(2.1), Inches(4.1), color=C_RED)
arrow(sl, Inches(2.1), Inches(4.75), Inches(2.1), Inches(4.9), color=C_RED)

# Labels
text_box(sl, Inches(0.3), Inches(6.15), Inches(12.5), Inches(0.3),
         "Training: HierarchicalLoss → AdamW + Linear Warmup → Best checkpoint by val_acc_L2  |  "
         "Inference: CAHI abstention on P1, P2 probabilities",
         font_size=Pt(11), color=C_LGRAY, align=PP_ALIGN.CENTER)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 5 — Model Architecture: DB-BHCN
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)
heading(sl, "Model Architecture — DB-BHCN")

# Left: architecture diagram
BW2 = Inches(3.0); BH2 = Inches(0.62)
layers = [
    ("Input: Product Name Text",               C_BLUE,                      Inches(1.05)),
    ("DistilBERT Tokenizer  (max_len=64)",      RGBColor(0x02,0x4B,0x8A),   Inches(1.8)),
    ("DistilBERT Encoder  (6 layers, 768-dim)", RGBColor(0x58,0x00,0x8A),   Inches(2.55)),
    ("CLS Token  →  x  [B, 768]",              RGBColor(0x00,0x5F,0x73),   Inches(3.3)),
    ("L1 Head: Linear(768→L1) + LN + Drop",    RGBColor(0xC7,0x00,0x39),   Inches(4.05)),
    ("  ↳ P1 = LogSoftmax(h1)   [B, L1]",     RGBColor(0x9B,0x22,0x35),   Inches(4.67)),
    ("  ↳ A1 = ReLU(h1)         [B, L1]",     RGBColor(0x9B,0x22,0x35),   Inches(5.29)),
    ("DFI Concat: [x ++ A1]   [B, 768+L1]",   RGBColor(0x00,0x72,0x50),   Inches(5.91)),
    ("L2 Head: Linear(768+L1→L2) + LN + Drop", RGBColor(0xC7,0x00,0x39),  Inches(6.53)),
]

for i, (lbl, col, ly) in enumerate(layers):
    lx = Inches(0.35)
    label_box(sl, lx, ly, BW2, BH2 - Pt(2),
              lbl, font_size=Pt(11.5), fill=col)
    if i < len(layers) - 1:
        arrow(sl, lx + BW2/2, ly + BH2 - Pt(2),
              lx + BW2/2, layers[i+1][2], color=C_TEAL, width=Pt(1.5))

# Right: explanation cards
cards = [
    (Inches(3.7), Inches(1.1), Inches(9.3), Inches(1.3),
     "DistilBERT Backbone",
     ["66M parameters, 6 transformer layers",
      "Distilled from BERT-base: 40% smaller, 60% faster",
      "Uses [CLS] token's last hidden state (768-dim) as sentence representation",
      "Pretrained on BookCorpus + English Wikipedia"],
     C_GREEN),

    (Inches(3.7), Inches(2.55), Inches(9.3), Inches(1.5),
     "Level-1 Classification Head",
     ["Linear(768 → num_L1)  →  LayerNorm  →  Dropout(0.1)",
      "Two outputs from same pre-activation h1:",
      "  P1 = LogSoftmax(h1)  →  L1 class log-probabilities  [B, L1]",
      "  A1 = ReLU(h1)        →  hidden representation fed forward"],
     C_GOLD),

    (Inches(3.7), Inches(4.2), Inches(9.3), Inches(1.3),
     "DFI: Direct Feature Injection (Best Config from Paper)",
     ["Concatenate original CLS vector (x) + A1 at every deeper level",
      "Input to L2: [x ‖ A1] = [B, 768 + num_L1]",
      "Re-injects raw BERT features so L2 doesn't lose context",
      "Avoids vanishing gradient across hierarchy levels"],
     C_TEAL),

    (Inches(3.7), Inches(5.65), Inches(9.3), Inches(1.1),
     "Level-2 Classification Head",
     ["Linear(768+L1 → num_L2)  →  LayerNorm  →  Dropout(0.1)",
      "P2 = LogSoftmax(h2)  →  L2 class log-probabilities  [B, L2]",
      "forward() returns (P1, P2, A1) — all three used by the loss"],
     C_GREEN),
]

for lx, ly, lw, lh, head, items, hcolor in cards:
    bullet_frame(sl, lx, ly, lw, lh, items,
                 head=head, head_color=hcolor,
                 font_size=Pt(11.5), fill=C_ACCENT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 6 — Hierarchical Loss Function
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)
heading(sl, "Hierarchical Loss Function")

# Formula card
box(sl, Inches(0.3), Inches(1.05), Inches(12.7), Inches(1.4),
    fill=RGBColor(0x10,0x1C,0x3E), line_color=C_GOLD, line_width=Pt(2))
text_box(sl, Inches(0.5), Inches(1.1), Inches(12.3), Inches(0.45),
         "L_total  =  λ_L · L_local  +  λ_H · L_hier",
         font_size=Pt(26), bold=True, color=C_GOLD, align=PP_ALIGN.CENTER)
text_box(sl, Inches(0.5), Inches(1.6), Inches(12.3), Inches(0.35),
         "λ_L = 1.0   |   λ_H = 0.7   |   γ_L = 1.0   →   c_L1 = 0.667,  c_L2 = 1.333",
         font_size=Pt(14), color=C_LGRAY, align=PP_ALIGN.CENTER)

# Local loss card
bullet_frame(sl, Inches(0.3), Inches(2.6), Inches(6.1), Inches(2.8),
             items=[
                 "L_local = c_L1 · NLL(P1, y_L1) + c_L2 · NLL(P2, y_L2)",
                 "Per-level weighted NLL (model returns log-softmax, so NLL = F.nll_loss)",
                 "Depth-scaling ramp: deeper level gets higher coefficient",
                 "  raw_h = 1 + γ_L · (h-1) / (|H|-1)   (h = 1,2)",
                 "  c_L^h = raw_h × |H| / Σ raw  →  mean = 1.0 (scale-stable)",
                 "Class weights: w = sqrt(N / (K·count)), normalised to mean 1",
             ],
             head="Local Loss  (L_local)", head_color=C_GOLD,
             font_size=Pt(12), fill=C_ACCENT)

# Hierarchical loss card
bullet_frame(sl, Inches(6.55), Inches(2.6), Inches(6.45), Inches(2.8),
             items=[
                 "For each sample: child = argmax(P2)",
                 "parent_of_child = parent_lookup[child]  →  expected L1 index",
                 "c_H = 1 - p(parent_of_child)  =  confidence gap weight",
                 "   If model is already confident about parent → c_H ≈ 0 (low penalty)",
                 "   If model is wrong or uncertain → c_H ≈ 1 (full penalty)",
                 "L_hier = mean( -log p(parent_of_child) · c_H )",
             ],
             head="Hierarchical Loss  (L_hier)", head_color=C_RED,
             font_size=Pt(12), fill=C_ACCENT)

# Why it matters
bullet_frame(sl, Inches(0.3), Inches(5.55), Inches(12.7), Inches(1.7),
             items=[
                 "Violation reduction: penalises cases where L2 prediction implies a different L1 than what was predicted",
                 "Confidence-weighted: high-confidence parents are not penalised twice — penalty scales with disagreement",
                 "AdamW: bias and LayerNorm params use weight_decay=0 (standard transformer practice)",
                 "Linear warmup scheduler: 10% of steps warm up, then linear decay",
             ],
             head="Why This Loss Design Works", head_color=C_GREEN,
             font_size=Pt(12.5), fill=RGBColor(0x0A,0x1E,0x40))


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 7 — CAHI: Confidence-Aware Hierarchical Inference
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)
heading(sl, "CAHI — Confidence-Aware Hierarchical Inference")

# Left: flowchart
box(sl, Inches(0.3), Inches(1.05), Inches(5.6), Inches(6.2),
    fill=C_ACCENT, line_color=C_TEAL, line_width=Pt(1.5))
text_box(sl, Inches(0.5), Inches(1.1), Inches(5.2), Inches(0.35),
         "Inference Decision Flow", font_size=Pt(14), bold=True, color=C_TEAL)

fc = [
    (Inches(1.2), Inches(1.6),  Inches(3.2), Inches(0.55),
     "Run DB-BHCN\nget P1, P2 log-probs", C_BLUE),
    (Inches(1.2), Inches(2.35), Inches(3.2), Inches(0.55),
     "max_prob_L1 = exp(P1).max()", RGBColor(0x00,0x5F,0x73)),
    (Inches(1.2), Inches(3.1),  Inches(3.2), Inches(0.65),
     "max_prob_L1 < τ_L1 ?", RGBColor(0x8B,0x00,0x00)),
    (Inches(0.5), Inches(4.0),  Inches(1.5), Inches(0.55),
     "YES → pred_L1 = -1\n(Abstain L1)", C_RED),
    (Inches(2.5), Inches(4.0),  Inches(2.3), Inches(0.55),
     "NO → pred_L1 = argmax(P1)", C_BLUE),
    (Inches(1.2), Inches(4.8),  Inches(3.2), Inches(0.65),
     "max_prob_L2 < τ_L2\nOR  abstain_L1 ?", RGBColor(0x8B,0x00,0x00)),
    (Inches(0.5), Inches(5.7),  Inches(1.5), Inches(0.55),
     "YES → pred_L2 = -1\n(Abstain L2)", C_RED),
    (Inches(2.5), Inches(5.7),  Inches(2.3), Inches(0.55),
     "NO → pred_L2 = argmax(P2)", C_BLUE),
]
for lx, ly, lw, lh, txt, col in fc:
    label_box(sl, lx, ly, lw, lh, txt, font_size=Pt(10.5), fill=col)

# Right: explanation
cards_r = [
    (Inches(6.1), Inches(1.05), Inches(7.0), Inches(1.55),
     "Abstention Thresholds",
     ["τ_L1 = τ_L2 = 0.6  (operating point)",
      "If L1 abstains, L2 MUST abstain too",
      "  — a child label is meaningless without a confident parent",
      "Abstained samples get pred = -1  (excluded from accuracy)"],
     C_GOLD),

    (Inches(6.1), Inches(2.75), Inches(7.0), Inches(1.45),
     "Threshold Sweep  (tau ∈ {0.3 … 0.9})",
     ["Model runs only ONCE — outputs cached",
      "Abstention mask reapplied for each tau value",
      "Generates Coverage–Accuracy curve",
      "Higher tau → lower coverage, higher accuracy"],
     C_TEAL),

    (Inches(6.1), Inches(4.35), Inches(7.0), Inches(1.35),
     "Coverage vs Accuracy Tradeoff",
     ["Standard inference: 100% coverage, lower accuracy",
      "CAHI@0.6: model abstains on uncertain samples",
      "Abstained set: low-confidence, likely wrong predictions",
      "Non-abstained set: confident and much more accurate"],
     C_GREEN),

    (Inches(6.1), Inches(5.85), Inches(7.0), Inches(1.2),
     "Hierarchy Violation Behaviour",
     ["Standard: L1/L2 predicted independently → violations possible",
      "CAHI: if L1 abstains, L2 forced to abstain → eliminates orphan L2",
      "Higher tau → fewer violations (uncertain cases abstained)"],
     C_RED),
]

for lx, ly, lw, lh, head, items, hcol in cards_r:
    bullet_frame(sl, lx, ly, lw, lh, items,
                 head=head, head_color=hcol,
                 font_size=Pt(11.5), fill=C_ACCENT)


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 8 — Evaluation & Results
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(blank_layout)
bg(sl)
heading(sl, "Methodology & Evaluation")

# Training config strip
train_params = [
    ("DistilBERT-base-uncased", "Backbone"),
    ("LR = 2e-5", "AdamW LR"),
    ("Epochs = 8", "Training"),
    ("Batch = 8", "Batch Size"),
    ("max_len = 64", "Token Length"),
    ("AMP", "Mixed Precision"),
]
for i, (val, lbl) in enumerate(train_params):
    lx = Inches(0.2 + i * 2.15)
    label_box(sl, lx, Inches(1.05), Inches(2.0), Inches(0.6),
              val, font_size=Pt(12), bold=True, fill=C_BLUE, text_color=C_GOLD)
    text_box(sl, lx, Inches(1.68), Inches(2.0), Inches(0.28),
             lbl, font_size=Pt(10), color=C_LGRAY, align=PP_ALIGN.CENTER)

# Metrics comparison table
box(sl, Inches(0.3), Inches(2.08), Inches(6.1), Inches(4.55),
    fill=C_ACCENT, line_color=C_TEAL, line_width=Pt(1.5))
text_box(sl, Inches(0.5), Inches(2.13), Inches(5.7), Inches(0.38),
         "Test Set: Standard vs CAHI@tau=0.6",
         font_size=Pt(14), bold=True, color=C_TEAL)

headers = ["Metric", "Standard", "CAHI@0.6", "Direction"]
col_xs  = [Inches(0.4), Inches(2.05), Inches(3.55), Inches(4.8)]
col_ws  = [Inches(1.6), Inches(1.45), Inches(1.4),  Inches(1.6)]
for i, (h, lx, lw) in enumerate(zip(headers, col_xs, col_ws)):
    label_box(sl, lx, Inches(2.58), lw, Inches(0.38),
              h, font_size=Pt(11), bold=True,
              fill=C_BLUE, text_color=C_WHITE)

rows = [
    ("Coverage",        "100%",   "~85%",   "↓ abstains"),
    ("Accuracy L1",     "~0.91",  "~0.96",  "↑ improves"),
    ("Accuracy L2",     "~0.84",  "~0.92",  "↑ improves"),
    ("Violation Rate",  "~0.032", "~0.012", "↓ improves"),
    ("AU(PRC) L2",      "~0.87",  "~0.87",  "= ranking"),
]
row_cols = [C_LGRAY, C_GOLD, C_GREEN, C_TEAL]
for j, (metric, std, cahi, note) in enumerate(rows):
    ry = Inches(3.05 + j * 0.42)
    fill_c = RGBColor(0x1A,0x2A,0x48) if j % 2 == 0 else C_ACCENT
    vals = [metric, std, cahi, note]
    colors = [C_WHITE, C_LGRAY, C_GREEN, C_TEAL]
    for i, (v, lx, lw, vc) in enumerate(zip(vals, col_xs, col_ws, colors)):
        label_box(sl, lx, ry, lw, Inches(0.38), v,
                  font_size=Pt(11), bold=False,
                  fill=fill_c, text_color=vc)

# Right: four evaluation metrics explained
bullet_frame(sl, Inches(6.6), Inches(2.08), Inches(6.45), Inches(2.05),
             items=[
                 "Accuracy: correct / non-abstained samples  (abstained = -1 excluded)",
                 "Coverage: fraction answered = sum(pred ≠ -1) / N",
                 "Violation Rate: parent_lookup[pred_L2] ≠ pred_L1  among dual-predicted",
                 "AU(PRC): micro-avg. area under Precision-Recall over L2 probabilities",
             ],
             head="Four Core Metrics", head_color=C_GOLD,
             font_size=Pt(12), fill=C_ACCENT)

bullet_frame(sl, Inches(6.6), Inches(4.27), Inches(6.45), Inches(1.75),
             items=[
                 "Train loop: AMP (mixed precision) + gradient scaler for memory",
                 "Best checkpoint: saved whenever val_acc_L2 improves",
                 "Final eval on test: standard + CAHI + tau sweep ({0.3…0.9})",
                 "Outputs saved: training_log.csv, threshold_sweep.csv, test_predictions.csv",
             ],
             head="Training & Checkpointing Strategy", head_color=C_TEAL,
             font_size=Pt(12), fill=C_ACCENT)

bullet_frame(sl, Inches(0.3), Inches(6.75), Inches(12.7), Inches(0.62),
             items=[
                 "CAHI gives a concrete, adjustable accuracy↑ / coverage↓ tradeoff — useful in production where a \"no answer\" is preferable to a wrong answer",
             ],
             head="Key Takeaway", head_color=C_GREEN, font_size=Pt(13),
             fill=RGBColor(0x06,0x3A,0x24))


# ── save ────────────────────────────────────────────────────────────────────
OUT = "DB_BHCN_CAHI_Presentation.pptx"
prs.save(OUT)
print(f"Saved: {OUT}")
