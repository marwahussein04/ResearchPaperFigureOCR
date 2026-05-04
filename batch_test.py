"""Batch runner for the stable Person 1 OCR text-region detection pipeline."""

import csv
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

TEST_IMAGES_DIR = "test_images"
BATCH_RESULTS_DIR = os.path.join("output", "batch_results")
SUMMARY_CSV_PATH = os.path.join(BATCH_RESULTS_DIR, "summary.csv")
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
PLACEHOLDER_TEXT = "OCR recognition will be implemented by Person 2."


def _section(title: str) -> None:
    print(f"\n{'-' * 64}")
    print(title)
    print(f"{'-' * 64}")


def _build_pipeline() -> OCRTextRegionPipeline:
    return OCRTextRegionPipeline(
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


def _format_crop_box(crop_box: tuple | None) -> str:
    if crop_box is None:
        return ""
    return f"{crop_box[0]}, {crop_box[1]}, {crop_box[2]}, {crop_box[3]}"


def process_image(image_path: str, output_dir: str) -> dict:
    """Process one image and return a summary row."""
    pipeline = _build_pipeline()

    try:
        summary = pipeline.run(image_path, output_dir)
        summary["status"] = "OK"
        return summary
    except Exception as exc:  # noqa: BLE001
        return {
            "image_path": image_path,
            "status": "ERROR",
            "crop_box": None,
            "raw_components": 0,
            "kept_components": 0,
            "rejected_components": 0,
            "final_text_boxes": 0,
            "notes": "",
            "error": str(exc),
        }


def main() -> None:
    """Process all supported images in test_images/."""
    _section("ResearchPaperFigureOCR - Batch Test Runner")

    if not os.path.isdir(TEST_IMAGES_DIR):
        print(
            f"[ERROR] Folder not found: {TEST_IMAGES_DIR}\n"
            "Create test_images/ and add .png, .jpg, or .jpeg files."
        )
        sys.exit(1)

    image_files = []
    for entry in sorted(os.listdir(TEST_IMAGES_DIR)):
        ext = os.path.splitext(entry)[1].lower()
        if ext in SUPPORTED_EXTENSIONS:
            image_files.append(entry)

    if not image_files:
        print("No supported test images were found in test_images/.")
        sys.exit(0)

    os.makedirs(BATCH_RESULTS_DIR, exist_ok=True)

    summaries = []
    for index, filename in enumerate(image_files, start=1):
        image_path = os.path.join(TEST_IMAGES_DIR, filename)
        image_stem = os.path.splitext(filename)[0]
        output_dir = os.path.join(BATCH_RESULTS_DIR, image_stem)

        _section(f"[{index}/{len(image_files)}] {filename}")
        result = process_image(image_path, output_dir)
        summaries.append((filename, result))

        if result["status"] == "OK":
            print(f"[OK] Crop box: {_format_crop_box(result['crop_box'])}")
            print(f"[OK] Raw components: {result['raw_components']}")
            print(f"[OK] Kept components: {result['kept_components']}")
            print(f"[OK] Rejected components: {result['rejected_components']}")
            print(f"[OK] Final text boxes: {result['final_text_boxes']}")
            if result["notes"]:
                print(f"[OK] Notes: {result['notes']}")
            print(f"[OK] Saved to: {output_dir}")
        else:
            print(f"[ERROR] {result['error']}")

    rows = []
    ok_count = 0
    for filename, result in summaries:
        if result["status"] == "OK":
            ok_count += 1

        rows.append({
            "image_name": filename,
            "status": result["status"],
            "crop_box": _format_crop_box(result["crop_box"]),
            "raw_components": result["raw_components"],
            "kept_components": result["kept_components"],
            "rejected_components": result["rejected_components"],
            "final_text_boxes": result["final_text_boxes"],
            "error": result["error"] or "",
        })

    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "image_name",
                "status",
                "crop_box",
                "raw_components",
                "kept_components",
                "rejected_components",
                "final_text_boxes",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    _section("Batch Summary")
    print(f"Processed: {len(summaries)}")
    print(f"OK: {ok_count}")
    print(f"Batch results: {BATCH_RESULTS_DIR}")
    print(f"Summary CSV: {SUMMARY_CSV_PATH}")


if __name__ == "__main__":
    main()
