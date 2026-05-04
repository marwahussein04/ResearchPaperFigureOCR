"""
src/preprocessing.py
--------------------
Pure-Python image preprocessing for text-region detection.

All pixel processing is implemented with Python lists and loops.
Pillow is used elsewhere only for image I/O and drawing.
"""


class ImagePreprocessor:
    """Manual grayscale, normalization, thresholding, cleanup, and line removal."""

    def __init__(self, threshold: int = 180) -> None:
        self.threshold = threshold

    def rgb_to_grayscale(self, rgb_matrix: list) -> list:
        """Convert RGB pixels to grayscale using the luminosity formula."""
        height = len(rgb_matrix)
        width = len(rgb_matrix[0]) if height > 0 else 0

        gray_matrix = []
        for y in range(height):
            row = []
            for x in range(width):
                r, g, b = rgb_matrix[y][x]
                gray = int(0.299 * r + 0.587 * g + 0.114 * b)
                if gray < 0:
                    gray = 0
                elif gray > 255:
                    gray = 255
                row.append(gray)
            gray_matrix.append(row)

        return gray_matrix

    def copy_binary_matrix(self, binary_matrix: list) -> list:
        """Return a row-wise copy of a binary matrix."""
        return [list(row) for row in binary_matrix]

    def compute_histogram(self, gray_matrix: list) -> list:
        """Build a 256-bin grayscale histogram."""
        histogram = [0] * 256
        for row in gray_matrix:
            for value in row:
                histogram[value] += 1
        return histogram

    def percentile_from_histogram(self, histogram: list, percentile: float) -> int:
        """Return the grayscale value at the requested histogram percentile."""
        total = sum(histogram)
        if total <= 0:
            return 0

        target = int(total * percentile)
        seen = 0
        for value, count in enumerate(histogram):
            seen += count
            if seen >= target:
                return value
        return 255

    def normalize_contrast(
        self,
        gray_matrix: list,
        low_percentile: float = 0.02,
        high_percentile: float = 0.98,
    ) -> list:
        """Stretch contrast using histogram percentiles."""
        histogram = self.compute_histogram(gray_matrix)
        low_value = self.percentile_from_histogram(histogram, low_percentile)
        high_value = self.percentile_from_histogram(histogram, high_percentile)

        if high_value <= low_value:
            return [list(row) for row in gray_matrix]

        normalized = []
        scale = 255.0 / (high_value - low_value)
        for row in gray_matrix:
            new_row = []
            for value in row:
                stretched = int((value - low_value) * scale)
                if stretched < 0:
                    stretched = 0
                elif stretched > 255:
                    stretched = 255
                new_row.append(stretched)
            normalized.append(new_row)

        return normalized

    def threshold_image(self, gray_matrix: list, threshold: int | None = None) -> list:
        """Apply a simple global threshold."""
        threshold_value = self.threshold if threshold is None else threshold
        binary_matrix = []

        for row in gray_matrix:
            binary_row = []
            for value in row:
                binary_row.append(0 if value <= threshold_value else 255)
            binary_matrix.append(binary_row)

        return binary_matrix

    def otsu_threshold(self, gray_matrix: list) -> int:
        """Compute a global threshold with Otsu's method."""
        histogram = self.compute_histogram(gray_matrix)
        total = sum(histogram)
        if total <= 0:
            return self.threshold

        sum_total = 0
        for value, count in enumerate(histogram):
            sum_total += value * count

        sum_background = 0
        weight_background = 0
        best_threshold = self.threshold
        best_variance = -1.0

        for threshold in range(256):
            weight_background += histogram[threshold]
            if weight_background == 0:
                continue

            weight_foreground = total - weight_background
            if weight_foreground == 0:
                break

            sum_background += threshold * histogram[threshold]
            mean_background = sum_background / weight_background
            mean_foreground = (sum_total - sum_background) / weight_foreground
            between_class_variance = (
                weight_background
                * weight_foreground
                * (mean_background - mean_foreground) ** 2
            )

            if between_class_variance > best_variance:
                best_variance = between_class_variance
                best_threshold = threshold

        return best_threshold

    def build_integral_image(self, gray_matrix: list) -> list:
        """Build an integral image for fast local-mean queries."""
        height = len(gray_matrix)
        width = len(gray_matrix[0]) if height > 0 else 0
        integral = [[0] * (width + 1) for _ in range(height + 1)]

        for y in range(height):
            row_sum = 0
            for x in range(width):
                row_sum += gray_matrix[y][x]
                integral[y + 1][x + 1] = integral[y][x + 1] + row_sum

        return integral

    def local_mean_from_integral(
        self,
        integral: list,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> float:
        """Return the local mean for one inclusive-exclusive window."""
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return 255.0

        value_sum = (
            integral[y2][x2]
            - integral[y1][x2]
            - integral[y2][x1]
            + integral[y1][x1]
        )
        return value_sum / area

    def robust_binarize(
        self,
        gray_matrix: list,
        window_radius: int | None = None,
        adaptive_offset: int = 12,
        global_bias: int = 6,
        adaptive_slack: int = 28,
    ) -> tuple:
        """
        Combine contrast normalization, Otsu thresholding, and local means.

        Returns:
            normalized_gray, binary_matrix, global_threshold
        """
        normalized_gray = self.normalize_contrast(gray_matrix)
        global_threshold = self.otsu_threshold(normalized_gray)
        guided_global = max(55, min(225, global_threshold + global_bias))

        height = len(normalized_gray)
        width = len(normalized_gray[0]) if height > 0 else 0
        if window_radius is None:
            window_radius = max(4, min(12, max(4, min(width, height) // 70)))

        integral = self.build_integral_image(normalized_gray)
        binary_matrix = []

        for y in range(height):
            row = []
            y1 = max(0, y - window_radius)
            y2 = min(height, y + window_radius + 1)

            for x in range(width):
                x1 = max(0, x - window_radius)
                x2 = min(width, x + window_radius + 1)

                local_mean = self.local_mean_from_integral(integral, x1, y1, x2, y2)
                adaptive_threshold = local_mean - adaptive_offset
                threshold_value = max(guided_global, int(adaptive_threshold))

                gray_value = normalized_gray[y][x]
                is_global_black = gray_value <= guided_global
                is_adaptive_black = (
                    gray_value <= adaptive_threshold
                    and gray_value <= guided_global + adaptive_slack
                )

                row.append(0 if (is_global_black or is_adaptive_black) else 255)
            binary_matrix.append(row)

        return normalized_gray, binary_matrix, guided_global

    def remove_small_noise(
        self, binary_matrix: list, min_black_neighbors: int = 1
    ) -> list:
        """Remove isolated black pixels with an 8-neighbourhood rule."""
        height = len(binary_matrix)
        width = len(binary_matrix[0]) if height > 0 else 0
        cleaned = self.copy_binary_matrix(binary_matrix)

        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

        for y in range(height):
            for x in range(width):
                if binary_matrix[y][x] != 0:
                    continue

                black_neighbor_count = 0
                for dy, dx in neighbors:
                    ny = y + dy
                    nx = x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if binary_matrix[ny][nx] == 0:
                            black_neighbor_count += 1

                if black_neighbor_count <= min_black_neighbors:
                    cleaned[y][x] = 255

        return cleaned

    def bridge_small_gaps(self, binary_matrix: list) -> list:
        """Fill tiny one-pixel gaps inside likely text strokes."""
        height = len(binary_matrix)
        width = len(binary_matrix[0]) if height > 0 else 0
        bridged = self.copy_binary_matrix(binary_matrix)

        for y in range(1, height - 1):
            for x in range(1, width - 1):
                if binary_matrix[y][x] == 0:
                    continue

                horizontal_bridge = (
                    binary_matrix[y][x - 1] == 0 and binary_matrix[y][x + 1] == 0
                )
                vertical_bridge = (
                    binary_matrix[y - 1][x] == 0 and binary_matrix[y + 1][x] == 0
                )

                support = 0
                if binary_matrix[y - 1][x - 1] == 0:
                    support += 1
                if binary_matrix[y - 1][x + 1] == 0:
                    support += 1
                if binary_matrix[y + 1][x - 1] == 0:
                    support += 1
                if binary_matrix[y + 1][x + 1] == 0:
                    support += 1

                if (horizontal_bridge or vertical_bridge) and support >= 1:
                    bridged[y][x] = 0

        return bridged

    def _measure_vertical_thickness(self, binary_matrix: list, x: int, y: int) -> int:
        """Measure contiguous black thickness above and below one pixel."""
        height = len(binary_matrix)
        thickness = 1

        up = y - 1
        while up >= 0 and binary_matrix[up][x] == 0:
            thickness += 1
            up -= 1

        down = y + 1
        while down < height and binary_matrix[down][x] == 0:
            thickness += 1
            down += 1

        return thickness

    def _measure_horizontal_thickness(self, binary_matrix: list, x: int, y: int) -> int:
        """Measure contiguous black thickness left and right from one pixel."""
        width = len(binary_matrix[0]) if binary_matrix else 0
        thickness = 1

        left = x - 1
        while left >= 0 and binary_matrix[y][left] == 0:
            thickness += 1
            left -= 1

        right = x + 1
        while right < width and binary_matrix[y][right] == 0:
            thickness += 1
            right += 1

        return thickness

    def _append_box(self, boxes: list, x1: int, y1: int, x2: int, y2: int) -> None:
        """Store one removed-line region as a simple box dict."""
        if x1 > x2 or y1 > y2:
            return

        boxes.append({
            "min_x": x1,
            "min_y": y1,
            "max_x": x2,
            "max_y": y2,
            "width": x2 - x1 + 1,
            "height": y2 - y1 + 1,
            "area": (x2 - x1 + 1) * (y2 - y1 + 1),
        })

    def remove_long_lines(
        self,
        binary_matrix: list,
        min_horizontal_run: int = 45,
        min_vertical_run: int = 45,
        max_thickness: int = 3,
        return_removed_boxes: bool = False,
    ):
        """Remove long straight horizontal and vertical runs from a binary copy."""
        height = len(binary_matrix)
        width = len(binary_matrix[0]) if height > 0 else 0

        cleaned = self.copy_binary_matrix(binary_matrix)
        remove_mask = [[False] * width for _ in range(height)]
        removed_boxes = []

        for y in range(height):
            x = 0
            while x < width:
                if binary_matrix[y][x] != 0:
                    x += 1
                    continue

                run_start = x
                while x < width and binary_matrix[y][x] == 0:
                    x += 1
                run_end = x - 1
                run_length = run_end - run_start + 1

                if run_length < min_horizontal_run:
                    continue

                thickest_point = 0
                run_top = y
                run_bottom = y
                for rx in range(run_start, run_end + 1):
                    thickness = self._measure_vertical_thickness(binary_matrix, rx, y)
                    if thickness > thickest_point:
                        thickest_point = thickness

                    top = y
                    while top - 1 >= 0 and binary_matrix[top - 1][rx] == 0:
                        top -= 1
                    if top < run_top:
                        run_top = top

                    bottom = y
                    while bottom + 1 < height and binary_matrix[bottom + 1][rx] == 0:
                        bottom += 1
                    if bottom > run_bottom:
                        run_bottom = bottom

                if thickest_point <= max_thickness:
                    for rx in range(run_start, run_end + 1):
                        remove_mask[y][rx] = True
                    self._append_box(
                        removed_boxes, run_start, run_top, run_end, run_bottom
                    )

        for x in range(width):
            y = 0
            while y < height:
                if binary_matrix[y][x] != 0:
                    y += 1
                    continue

                run_start = y
                while y < height and binary_matrix[y][x] == 0:
                    y += 1
                run_end = y - 1
                run_length = run_end - run_start + 1

                if run_length < min_vertical_run:
                    continue

                thickest_point = 0
                run_left = x
                run_right = x
                for ry in range(run_start, run_end + 1):
                    thickness = self._measure_horizontal_thickness(binary_matrix, x, ry)
                    if thickness > thickest_point:
                        thickest_point = thickness

                    left = x
                    while left - 1 >= 0 and binary_matrix[ry][left - 1] == 0:
                        left -= 1
                    if left < run_left:
                        run_left = left

                    right = x
                    while right + 1 < width and binary_matrix[ry][right + 1] == 0:
                        right += 1
                    if right > run_right:
                        run_right = right

                if thickest_point <= max_thickness:
                    for ry in range(run_start, run_end + 1):
                        remove_mask[ry][x] = True
                    self._append_box(
                        removed_boxes, run_left, run_start, run_right, run_end
                    )

        for y in range(height):
            for x in range(width):
                if remove_mask[y][x]:
                    cleaned[y][x] = 255

        if return_removed_boxes:
            return cleaned, removed_boxes
        return cleaned
