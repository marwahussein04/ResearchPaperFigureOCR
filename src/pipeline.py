"""
src/pipeline.py
---------------
Shared Person 1 text-region detection pipeline.
"""

import os

from src.connected_components import ConnectedComponentDetector
from src.cropper import FigureCropper
from src.image_loader import ImageLoader
from src.output_writer import OutputWriter
from src.preprocessing import ImagePreprocessor


class OCRTextRegionPipeline:
    """General text-region detection pipeline for diagrams, slides, and screenshots."""

    def __init__(
        self,
        threshold: int,
        auto_crop_padding: int,
        remove_lines: bool,
        min_horizontal_run: int,
        min_vertical_run: int,
        max_line_thickness: int,
        text_x_gap: int,
        text_y_overlap_ratio: float,
        placeholder_text: str,
    ) -> None:
        self.threshold = threshold
        self.auto_crop_padding = auto_crop_padding
        self.remove_lines = remove_lines
        self.min_horizontal_run = min_horizontal_run
        self.min_vertical_run = min_vertical_run
        self.max_line_thickness = max_line_thickness
        self.text_x_gap = text_x_gap
        self.text_y_overlap_ratio = text_y_overlap_ratio
        self.placeholder_text = placeholder_text

        self.loader = ImageLoader()
        self.preprocessor = ImagePreprocessor(threshold=threshold)
        self.cropper = FigureCropper()
        self.detector = ConnectedComponentDetector(
            min_width=1,
            min_height=2,
            max_width=320,
            max_height=180,
        )
        self.writer = OutputWriter()

    def _build_output_paths(self, output_dir: str) -> dict:
        """Return the standard output file set for one processed image."""
        return {
            "grayscale": os.path.join(output_dir, "grayscale_image.png"),
            "binary": os.path.join(output_dir, "binary_image.png"),
            "cropped_figure": os.path.join(output_dir, "cropped_figure.png"),
            "cropped_binary": os.path.join(output_dir, "cropped_binary.png"),
            "crop_box": os.path.join(output_dir, "crop_box.txt"),
            "debug_all_components": os.path.join(output_dir, "debug_all_components.png"),
            "debug_kept_components": os.path.join(output_dir, "debug_kept_components.png"),
            "debug_rejected_components": os.path.join(
                output_dir, "debug_rejected_components.png"
            ),
            "debug_line_removed_binary": os.path.join(
                output_dir, "debug_line_removed_binary.png"
            ),
            "detected_text_regions": os.path.join(
                output_dir, "detected_text_regions.png"
            ),
            "detected_text_regions_clean": os.path.join(
                output_dir, "detected_text_regions_clean.png"
            ),
            "final_text_boxes": os.path.join(output_dir, "final_text_boxes.txt"),
            "extracted_text": os.path.join(output_dir, "extracted_text.txt"),
        }

    def _remove_legacy_outputs(self, output_dir: str) -> None:
        """Delete stale files from older pipeline versions."""
        legacy_names = [
            "debug_label_components.png",
            "debug_rejected_lines.png",
            "text_boxes.txt",
        ]
        for filename in legacy_names:
            path = os.path.join(output_dir, filename)
            if os.path.exists(path):
                os.remove(path)

    def _format_crop_box(self, crop_box: tuple) -> str:
        """Return a stable crop-box string."""
        return f"{crop_box[0]}, {crop_box[1]}, {crop_box[2]}, {crop_box[3]}\n"

    def _write_boxes_file(self, output_path: str, boxes: list) -> None:
        """Write boxes in cropped-image coordinates."""
        lines = [
            "# min_x, min_y, max_x, max_y, width, height, area\n",
            "# All coordinates are in the CROPPED image coordinate system.\n",
        ]

        for box in boxes:
            lines.append(
                f"{box['min_x']}, {box['min_y']}, "
                f"{box['max_x']}, {box['max_y']}, "
                f"{box['width']}, {box['height']}, {box['area']}\n"
            )

        self.writer.write_text_file(output_path, "".join(lines))

    def _prepare_binary(self, rgb_matrix: list) -> tuple:
        """Run the shared preprocessing pipeline and return grayscale and binary images."""
        grayscale = self.preprocessor.rgb_to_grayscale(rgb_matrix)
        normalized_gray, binary_matrix, _ = self.preprocessor.robust_binarize(grayscale)
        binary_matrix = self.preprocessor.remove_small_noise(
            binary_matrix, min_black_neighbors=1
        )
        binary_matrix = self.preprocessor.bridge_small_gaps(binary_matrix)
        binary_matrix = self.preprocessor.remove_small_noise(
            binary_matrix, min_black_neighbors=0
        )
        return normalized_gray, binary_matrix

    def _group_content_components(
        self,
        content_components: list,
        image_width: int,
        image_height: int,
    ) -> list:
        """Merge nearby content components before crop selection."""
        x_gap = max(12, image_width // 55)
        y_gap = max(12, image_height // 55)
        return self.detector.merge_nearby_components(
            content_components,
            x_gap=x_gap,
            y_gap=y_gap,
        )

    def run(self, image_path: str, output_dir: str) -> dict:
        """Process one image and save the full Person 1 output set."""
        self.writer.ensure_output_dir(output_dir)
        self._remove_legacy_outputs(output_dir)
        output_paths = self._build_output_paths(output_dir)

        summary = {
            "image_path": image_path,
            "status": "OK",
            "crop_box": None,
            "raw_components": 0,
            "kept_components": 0,
            "rejected_components": 0,
            "final_text_boxes": 0,
            "notes": "",
            "error": None,
        }

        rgb_matrix = self.loader.load_rgb_image(image_path)
        processed_gray, binary_matrix = self._prepare_binary(rgb_matrix)

        self.loader.save_grayscale_image(processed_gray, output_paths["grayscale"])
        self.loader.save_binary_image(binary_matrix, output_paths["binary"])

        full_height = len(binary_matrix)
        full_width = len(binary_matrix[0]) if full_height > 0 else 0

        full_components = self.detector.find_components(binary_matrix)
        content_components = self.detector.filter_content_components(
            full_components,
            image_width=full_width,
            image_height=full_height,
        )
        grouped_content_components = self._group_content_components(
            content_components,
            image_width=full_width,
            image_height=full_height,
        )
        crop_box, crop_note = self.cropper.compute_content_crop_box(
            binary_matrix,
            grouped_content_components,
            padding=self.auto_crop_padding,
        )

        cropped_rgb, crop_box = self.cropper.crop_to_box(rgb_matrix, crop_box)
        cropped_binary, _ = self.cropper.crop_to_box(binary_matrix, crop_box)

        self.loader.save_rgb_matrix(cropped_rgb, output_paths["cropped_figure"])
        self.loader.save_binary_image(cropped_binary, output_paths["cropped_binary"])
        self.writer.write_text_file(
            output_paths["crop_box"], self._format_crop_box(crop_box)
        )

        text_detection_binary = self.preprocessor.copy_binary_matrix(cropped_binary)
        removed_line_boxes = []
        if self.remove_lines:
            text_detection_binary, removed_line_boxes = self.preprocessor.remove_long_lines(
                text_detection_binary,
                min_horizontal_run=self.min_horizontal_run,
                min_vertical_run=self.min_vertical_run,
                max_thickness=self.max_line_thickness,
                return_removed_boxes=True,
            )

        self.loader.save_binary_image(
            text_detection_binary, output_paths["debug_line_removed_binary"]
        )

        raw_components = self.detector.find_components(text_detection_binary)
        kept_components, rejected_components = (
            self.detector.split_text_and_non_text_components(
                raw_components,
                image_width=len(cropped_binary[0]) if cropped_binary else 0,
                image_height=len(cropped_binary),
            )
        )

        merged_debug_boxes = self.detector.merge_text_components_by_line(
            kept_components,
            x_gap=self.text_x_gap,
            y_overlap_ratio=self.text_y_overlap_ratio,
        )
        merged_debug_boxes = [
            box
            for box in merged_debug_boxes
            if self.detector.is_valid_final_box(
                box,
                image_width=len(cropped_binary[0]) if cropped_binary else 0,
                image_height=len(cropped_binary),
            )
        ]
        merged_debug_boxes = self.detector.sort_components_reading_order(
            merged_debug_boxes
        )

        final_clean_boxes = self.detector.filter_clean_final_text_boxes(
            merged_debug_boxes,
            image_width=len(cropped_binary[0]) if cropped_binary else 0,
            image_height=len(cropped_binary),
        )
        final_clean_boxes = self.detector.sort_components_reading_order(
            final_clean_boxes
        )

        self.writer.draw_bounding_boxes(
            rgb_matrix=cropped_rgb,
            boxes=raw_components,
            output_path=output_paths["debug_all_components"],
            color=(255, 165, 0),
            thickness=1,
        )
        self.writer.draw_bounding_boxes(
            rgb_matrix=cropped_rgb,
            boxes=kept_components,
            output_path=output_paths["debug_kept_components"],
            color=(0, 0, 255),
            thickness=1,
        )
        self.writer.draw_bounding_boxes(
            rgb_matrix=cropped_rgb,
            boxes=rejected_components,
            output_path=output_paths["debug_rejected_components"],
            color=(128, 0, 128),
            thickness=1,
        )
        self.writer.draw_bounding_boxes(
            rgb_matrix=cropped_rgb,
            boxes=merged_debug_boxes,
            output_path=output_paths["detected_text_regions"],
            color=(255, 0, 0),
            thickness=2,
        )
        self.writer.draw_bounding_boxes(
            rgb_matrix=cropped_rgb,
            boxes=final_clean_boxes,
            output_path=output_paths["detected_text_regions_clean"],
            color=(255, 0, 0),
            thickness=2,
        )

        self._write_boxes_file(output_paths["final_text_boxes"], final_clean_boxes)
        self.writer.write_text_file(
            output_paths["extracted_text"], self.placeholder_text
        )

        notes = []
        if crop_note:
            notes.append(crop_note)
        if not self.remove_lines:
            notes.append("line removal disabled")

        summary["crop_box"] = crop_box
        summary["raw_components"] = len(raw_components)
        summary["kept_components"] = len(kept_components)
        summary["rejected_components"] = len(rejected_components)
        summary["final_text_boxes"] = len(final_clean_boxes)
        summary["notes"] = "; ".join(notes)

        return summary
