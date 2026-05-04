"""
src/cropper.py
--------------
Manual 2-D matrix cropping utilities for robust content-aware cropping.
"""


class FigureCropper:
    """Crop 2-D matrices using stable content-aware boxes."""

    def __init__(self) -> None:
        pass

    def crop_matrix(
        self,
        matrix: list,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> list:
        """Crop a matrix using an inclusive-exclusive rectangle."""
        height = len(matrix)
        width = len(matrix[0]) if height > 0 else 0

        if x1 < 0 or y1 < 0:
            raise ValueError(f"Crop origin ({x1}, {y1}) must be non-negative.")
        if x2 > width or y2 > height:
            raise ValueError(
                f"Crop end ({x2}, {y2}) exceeds image dimensions ({width} x {height})."
            )
        if x1 >= x2 or y1 >= y2:
            raise ValueError(
                f"Invalid crop box: x1={x1} must be < x2={x2} and y1={y1} must be < y2={y2}."
            )

        cropped = []
        for y in range(y1, y2):
            cropped.append(matrix[y][x1:x2])

        return cropped

    def union_boxes(self, boxes: list) -> dict | None:
        """Return one union box covering all input boxes."""
        if not boxes:
            return None

        min_x = boxes[0]["min_x"]
        min_y = boxes[0]["min_y"]
        max_x = boxes[0]["max_x"]
        max_y = boxes[0]["max_y"]
        total_count = boxes[0].get("char_count", 1)

        for box in boxes[1:]:
            if box["min_x"] < min_x:
                min_x = box["min_x"]
            if box["min_y"] < min_y:
                min_y = box["min_y"]
            if box["max_x"] > max_x:
                max_x = box["max_x"]
            if box["max_y"] > max_y:
                max_y = box["max_y"]
            total_count += box.get("char_count", 1)

        return {
            "min_x": min_x,
            "min_y": min_y,
            "max_x": max_x,
            "max_y": max_y,
            "width": max_x - min_x + 1,
            "height": max_y - min_y + 1,
            "area": (max_x - min_x + 1) * (max_y - min_y + 1),
            "char_count": total_count,
        }

    def clamp_box_to_matrix(self, matrix: list, box: tuple) -> tuple:
        """Clamp a crop box to matrix bounds."""
        height = len(matrix)
        width = len(matrix[0]) if height > 0 else 0

        x1, y1, x2, y2 = box
        x1 = max(0, min(width, x1))
        y1 = max(0, min(height, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))

        return (x1, y1, x2, y2)

    def boxes_distance(self, a: dict, b: dict) -> int:
        """Return Manhattan-like gap between two non-overlapping boxes."""
        gap_x = 0
        gap_y = 0

        if a["max_x"] < b["min_x"]:
            gap_x = b["min_x"] - a["max_x"] - 1
        elif b["max_x"] < a["min_x"]:
            gap_x = a["min_x"] - b["max_x"] - 1

        if a["max_y"] < b["min_y"]:
            gap_y = b["min_y"] - a["max_y"] - 1
        elif b["max_y"] < a["min_y"]:
            gap_y = a["min_y"] - b["max_y"] - 1

        return gap_x + gap_y

    def score_crop_group(self, box: dict, image_width: int, image_height: int) -> float:
        """Score a merged content group for crop selection."""
        full_area = max(image_width * image_height, 1)
        area_ratio = box["area"] / full_area
        component_score = min(box.get("char_count", 1) / 80.0, 1.0)

        score = area_ratio * 0.65 + component_score * 0.35

        touches_edges = 0
        if box["min_x"] <= 2:
            touches_edges += 1
        if box["min_y"] <= 2:
            touches_edges += 1
        if box["max_x"] >= image_width - 3:
            touches_edges += 1
        if box["max_y"] >= image_height - 3:
            touches_edges += 1

        if area_ratio >= 0.92 and touches_edges >= 3:
            score -= 0.25

        return score

    def select_crop_components(self, boxes: list, image_width: int, image_height: int) -> list:
        """Select one or more related groups to define the crop."""
        if not boxes:
            return []

        sorted_boxes = sorted(
            boxes,
            key=lambda box: self.score_crop_group(box, image_width, image_height),
            reverse=True,
        )
        selected = [sorted_boxes[0]]

        max_distance = max(25, min(image_width, image_height) // 10)
        for box in sorted_boxes[1:]:
            if box["area"] < int(image_width * image_height * 0.01):
                continue

            close_to_selected = False
            for chosen in selected:
                if self.boxes_distance(chosen, box) <= max_distance:
                    close_to_selected = True
                    break

                horizontal_overlap = min(chosen["max_x"], box["max_x"]) - max(
                    chosen["min_x"], box["min_x"]
                ) + 1
                vertical_overlap = min(chosen["max_y"], box["max_y"]) - max(
                    chosen["min_y"], box["min_y"]
                ) + 1
                if horizontal_overlap > 0 or vertical_overlap > 0:
                    close_to_selected = True
                    break

            if close_to_selected:
                selected.append(box)

        return selected

    def _count_black_pixels_in_box(
        self,
        matrix: list,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> int:
        """Count black pixels inside one clamped stripe box."""
        x1, y1, x2, y2 = self.clamp_box_to_matrix(matrix, (x1, y1, x2, y2))
        if x1 >= x2 or y1 >= y2:
            return 0

        count = 0
        for y in range(y1, y2):
            for x in range(x1, x2):
                if matrix[y][x] == 0:
                    count += 1
        return count

    def should_fallback_to_full_image(self, matrix: list, crop_box: tuple) -> tuple:
        """Return (should_fallback, note) for crop stability checks."""
        height = len(matrix)
        width = len(matrix[0]) if height > 0 else 0
        if width == 0 or height == 0:
            return True, "empty image"

        x1, y1, x2, y2 = self.clamp_box_to_matrix(matrix, crop_box)
        crop_width = x2 - x1
        crop_height = y2 - y1
        crop_area = crop_width * crop_height
        full_area = max(width * height, 1)

        if crop_width <= 0 or crop_height <= 0:
            return True, "invalid crop"

        if crop_width < max(60, int(width * 0.32)):
            return True, "crop width too small"
        if crop_height < max(60, int(height * 0.22)):
            return True, "crop height too small"

        if crop_area >= int(full_area * 0.96):
            return True, "full image already likely content"

        touched_edges = 0
        if x1 == 0:
            touched_edges += 1
        if y1 == 0:
            touched_edges += 1
        if x2 == width:
            touched_edges += 1
        if y2 == height:
            touched_edges += 1

        if touched_edges >= 3 and crop_area >= int(full_area * 0.88):
            return True, "crop offers little reduction"

        band = 6
        suspicious_sides = 0

        if x1 > 0:
            black_left = self._count_black_pixels_in_box(matrix, x1 - band, y1, x1, y2)
            if black_left >= max(40, int(crop_height * 0.05)):
                suspicious_sides += 1

        if x2 < width:
            black_right = self._count_black_pixels_in_box(matrix, x2, y1, x2 + band, y2)
            if black_right >= max(40, int(crop_height * 0.05)):
                suspicious_sides += 1

        if y1 > 0:
            black_top = self._count_black_pixels_in_box(matrix, x1, y1 - band, x2, y1)
            if black_top >= max(40, int(crop_width * 0.05)):
                suspicious_sides += 1

        if y2 < height:
            black_bottom = self._count_black_pixels_in_box(matrix, x1, y2, x2, y2 + band)
            if black_bottom >= max(40, int(crop_width * 0.05)):
                suspicious_sides += 1

        if suspicious_sides >= 2:
            return True, "crop may cut visible content"

        return False, ""

    def compute_content_crop_box(
        self,
        matrix: list,
        boxes: list,
        padding: int = 45,
    ) -> tuple:
        """Compute a stable content-aware crop box with graceful fallbacks."""
        height = len(matrix)
        width = len(matrix[0]) if height > 0 else 0
        full_box = (0, 0, width, height)

        if not boxes:
            return full_box, "fallback: no content components"

        selected_boxes = self.select_crop_components(boxes, width, height)
        union_box = self.union_boxes(selected_boxes)
        if union_box is None:
            return full_box, "fallback: no merged content region"

        crop_box = (
            union_box["min_x"] - padding,
            union_box["min_y"] - padding,
            union_box["max_x"] + 1 + padding,
            union_box["max_y"] + 1 + padding,
        )
        crop_box = self.clamp_box_to_matrix(matrix, crop_box)

        should_fallback, note = self.should_fallback_to_full_image(matrix, crop_box)
        if should_fallback:
            return full_box, f"fallback: {note}"

        return crop_box, ""

    def crop_to_box(self, matrix: list, crop_box: tuple) -> tuple:
        """Crop a matrix to a precomputed crop box."""
        x1, y1, x2, y2 = self.clamp_box_to_matrix(matrix, crop_box)
        if x1 >= x2 or y1 >= y2:
            height = len(matrix)
            width = len(matrix[0]) if height > 0 else 0
            x1, y1, x2, y2 = 0, 0, width, height

        return self.crop_matrix(matrix, x1, y1, x2, y2), (x1, y1, x2, y2)

    def crop_to_bounding_box(
        self, matrix: list, boxes: list, padding: int = 45
    ) -> tuple:
        """Compatibility helper that computes and applies a content crop box."""
        crop_box, _ = self.compute_content_crop_box(matrix, boxes, padding=padding)
        return self.crop_to_box(matrix, crop_box)
