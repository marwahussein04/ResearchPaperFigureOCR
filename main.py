"""Single-image entry point for the stable Person 1 text-region pipeline."""

import os
import sys

from src.pipeline import OCRTextRegionPipeline


THRESHOLD = 200
AUTO_CROP_PADDING = 40
REMOVE_LINES = False
MIN_HORIZONTAL_RUN = 45
MIN_VERTICAL_RUN = 45
MAX_LINE_THICKNESS = 3
TEXT_X_GAP = 8
TEXT_Y_OVERLAP_RATIO = 0.25

INPUT_IMAGE_PATH = os.path.join("input", "page1.png")
OUTPUT_DIR = "output"
PLACEHOLDER_TEXT = "OCR recognition will be implemented by Person 2."


def _section(title: str) -> None:
    print(f"\n{'-' * 64}")
    print(title)
    print(f"{'-' * 64}")


def main() -> None:
    """Run the shared stable text-region pipeline on input/page1.png."""
    if not os.path.isfile(INPUT_IMAGE_PATH):
        print(
            f"[ERROR] Input image not found: {INPUT_IMAGE_PATH}\n"
            "Add the source image at input/page1.png and run again."
        )
        sys.exit(1)

    pipeline = OCRTextRegionPipeline(
        threshold=THRESHOLD,
        auto_crop_padding=AUTO_CROP_PADDING,
        remove_lines=REMOVE_LINES,
        min_horizontal_run=MIN_HORIZONTAL_RUN,
        min_vertical_run=MIN_VERTICAL_RUN,
        max_line_thickness=MAX_LINE_THICKNESS,
        text_x_gap=TEXT_X_GAP,
        text_y_overlap_ratio=TEXT_Y_OVERLAP_RATIO,
        placeholder_text=PLACEHOLDER_TEXT,
    )

    _section("ResearchPaperFigureOCR - Person 1 Stable Pipeline")
    summary = pipeline.run(INPUT_IMAGE_PATH, OUTPUT_DIR)

    crop_box = summary["crop_box"]
    print(f"[OK] Input image: {INPUT_IMAGE_PATH}")
    print(f"[OK] Crop box: {crop_box[0]}, {crop_box[1]}, {crop_box[2]}, {crop_box[3]}")
    print(f"[OK] Raw components: {summary['raw_components']}")
    print(f"[OK] Kept components: {summary['kept_components']}")
    print(f"[OK] Rejected components: {summary['rejected_components']}")
    print(f"[OK] Final text boxes: {summary['final_text_boxes']}")
    if summary["notes"]:
        print(f"[OK] Notes: {summary['notes']}")
    print(f"[OK] Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
