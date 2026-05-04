"""
generate_test_image.py
----------------------
Generates a synthetic research-paper-page PNG at input/page1.png
so that main.py can be tested without a real paper scan.

The image simulates a figure at the top of a page with:
  - A white background
  - Labelled boxes representing MatMul, SoftMax, Linear, etc.
  - Black text-like lines inside each box
  - Horizontal connecting arrows (thin lines between boxes)

Run once before running main.py:

    python generate_test_image.py
    python main.py

Pillow is the ONLY dependency used here.
"""

import os
from PIL import Image, ImageDraw, ImageFont


def make_test_image(output_path: str = os.path.join("input", "page1.png")) -> None:
    """Generate a synthetic A4-like paper page with a simple figure."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # --- Canvas ---------------------------------------------------------
    # Simulate a 794 x 1123 px image (A4 at 96 dpi)
    width, height = 794, 1123
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Try to load a system font; fall back to default if unavailable
    try:
        font_large = ImageFont.truetype("arial.ttf", 18)
        font_small = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()

    # --- Figure title ---------------------------------------------------
    draw.text((250, 30), "Figure 1: Transformer Architecture", fill=(0, 0, 0), font=font_large)

    # --- Helper: draw a labelled box ------------------------------------
    def draw_box(x: int, y: int, w: int, h: int, label: str) -> None:
        draw.rectangle([x, y, x + w, y + h], outline=(0, 0, 0), width=2)
        # Centre label inside box
        bbox = draw.textbbox((0, 0), label, font=font_small)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = x + (w - tw) // 2
        ty = y + (h - th) // 2
        draw.text((tx, ty), label, fill=(0, 0, 0), font=font_small)

    # --- Helper: horizontal arrow ---------------------------------------
    def h_arrow(x1: int, y: int, x2: int) -> None:
        draw.line([x1, y, x2, y], fill=(0, 0, 0), width=1)
        # Arrowhead
        draw.polygon([(x2, y), (x2 - 6, y - 4), (x2 - 6, y + 4)], fill=(0, 0, 0))

    # --- Helper: vertical arrow -----------------------------------------
    def v_arrow(x: int, y1: int, y2: int) -> None:
        draw.line([x, y1, x, y2], fill=(0, 0, 0), width=1)
        draw.polygon([(x, y2), (x - 4, y2 - 6), (x + 4, y2 - 6)], fill=(0, 0, 0))

    # --- Figure boxes (top 36 % → within y=0..404) ----------------------
    # Row 1 – bottom boxes
    draw_box(60,  260, 100, 40, "MatMul")
    draw_box(200, 260, 100, 40, "Scale")
    draw_box(340, 260, 100, 40, "Mask")
    draw_box(480, 260, 100, 40, "SoftMax")
    draw_box(620, 260, 100, 40, "MatMul")

    # Row 2 – arrows connecting row 1 boxes
    h_arrow(160, 280, 200)
    h_arrow(300, 280, 340)
    h_arrow(440, 280, 480)
    h_arrow(580, 280, 620)

    # Row 3 – middle boxes
    draw_box(130, 180, 100, 40, "Linear")
    draw_box(330, 180, 100, 40, "Linear")
    draw_box(530, 180, 100, 40, "Linear")

    # Row 4 – arrows from middle to top row
    v_arrow(180, 220, 260)
    v_arrow(380, 220, 260)
    v_arrow(580, 220, 260)

    # Row 5 – top single box
    draw_box(330,  95, 120, 40, "Add & Norm")
    v_arrow(390, 135, 180)

    # Q / K / V labels
    draw.text((145, 320), "Q", fill=(0, 0, 0), font=font_large)
    draw.text((345, 320), "K", fill=(0, 0, 0), font=font_large)
    draw.text((545, 320), "V", fill=(0, 0, 0), font=font_large)

    # --- Body text (below the figure — y > 404) -------------------------
    body_lines = [
        "The architecture shown above is the scaled dot-product attention mechanism",
        "introduced in 'Attention Is All You Need' (Vaswani et al., 2017).",
        "",
        "Equation (1):   Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V",
        "",
        "The MatMul operations compute the dot products between queries and keys,",
        "followed by scaling, optional masking, and a SoftMax normalisation step.",
        "The output is a weighted sum of the value vectors.",
    ]
    y_text = 440
    for line in body_lines:
        draw.text((60, y_text), line, fill=(0, 0, 0), font=font_small)
        y_text += 22

    # --- Save -----------------------------------------------------------
    img.save(output_path)
    print(f"[✓] Test image saved to: {output_path}")
    print(f"    Size: {width} x {height} px")
    print("\nNow run:  python main.py")


if __name__ == "__main__":
    make_test_image()
