"""
src/connected_components.py
---------------------------
Pure-Python connected-component detection and text-like grouping.
"""

from collections import deque


class ConnectedComponentDetector:
    """Detect, analyze, filter, merge, and sort connected black-pixel regions."""

    def __init__(
        self,
        min_width: int = 1,
        min_height: int = 2,
        max_width: int = 320,
        max_height: int = 180,
    ) -> None:
        self.min_width = min_width
        self.min_height = min_height
        self.max_width = max_width
        self.max_height = max_height

    def find_components(self, binary_matrix: list) -> list:
        """Return 8-connected black-pixel components with geometric features."""
        height = len(binary_matrix)
        width = len(binary_matrix[0]) if height > 0 else 0
        visited = [[False] * width for _ in range(height)]
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

        components = []

        for y in range(height):
            for x in range(width):
                if visited[y][x] or binary_matrix[y][x] != 0:
                    continue

                queue = deque([(y, x)])
                visited[y][x] = True

                min_x = x
                min_y = y
                max_x = x
                max_y = y
                area = 0
                pixels = []

                while queue:
                    cy, cx = queue.popleft()
                    area += 1
                    pixels.append((cx, cy))

                    if cx < min_x:
                        min_x = cx
                    if cx > max_x:
                        max_x = cx
                    if cy < min_y:
                        min_y = cy
                    if cy > max_y:
                        max_y = cy

                    for dy, dx in directions:
                        ny = cy + dy
                        nx = cx + dx
                        if 0 <= ny < height and 0 <= nx < width:
                            if not visited[ny][nx] and binary_matrix[ny][nx] == 0:
                                visited[ny][nx] = True
                                queue.append((ny, nx))

                component = {
                    "min_x": min_x,
                    "min_y": min_y,
                    "max_x": max_x,
                    "max_y": max_y,
                    "width": max_x - min_x + 1,
                    "height": max_y - min_y + 1,
                    "area": area,
                    "pixels": pixels,
                    "char_count": 1,
                }
                components.append(self._annotate_component(component))

        return components

    def _build_local_bitmap(self, comp: dict) -> list:
        """Build a local binary bitmap for one component."""
        width = comp["width"]
        height = comp["height"]
        bitmap = [[0] * width for _ in range(height)]
        min_x = comp["min_x"]
        min_y = comp["min_y"]

        for px, py in comp.get("pixels", []):
            bitmap[py - min_y][px - min_x] = 1

        return bitmap

    def _edge_ratios(self, comp: dict) -> tuple:
        """Return occupancy ratios for top, bottom, left, and right edges."""
        pixels = comp.get("pixels", [])
        width = comp["width"]
        height = comp["height"]
        if not pixels or width <= 0 or height <= 0:
            return (0.0, 0.0, 0.0, 0.0)

        min_x = comp["min_x"]
        max_x = comp["max_x"]
        min_y = comp["min_y"]
        max_y = comp["max_y"]

        top = 0
        bottom = 0
        left = 0
        right = 0

        for px, py in pixels:
            if py == min_y:
                top += 1
            if py == max_y:
                bottom += 1
            if px == min_x:
                left += 1
            if px == max_x:
                right += 1

        return (
            top / max(width, 1),
            bottom / max(width, 1),
            left / max(height, 1),
            right / max(height, 1),
        )

    def _annotate_component(self, comp: dict) -> dict:
        """Compute reusable geometric features for one component."""
        width = comp["width"]
        height = comp["height"]
        area = comp["area"]
        box_area = max(width * height, 1)
        density = area / box_area
        aspect_ratio = width / max(height, 1)
        inverse_aspect_ratio = height / max(width, 1)

        bitmap = self._build_local_bitmap(comp)
        row_counts = [0] * height
        col_counts = [0] * width
        row_segments = [0] * height
        col_segments = [0] * width
        endpoints = 0
        branch_points = 0

        for y in range(height):
            in_segment = False
            for x in range(width):
                if bitmap[y][x] == 1:
                    row_counts[y] += 1
                    col_counts[x] += 1

                    if not in_segment:
                        row_segments[y] += 1
                        in_segment = True

                    neighbor_count = 0
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            ny = y + dy
                            nx = x + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                if bitmap[ny][nx] == 1:
                                    neighbor_count += 1

                    if neighbor_count <= 1:
                        endpoints += 1
                    elif neighbor_count >= 3:
                        branch_points += 1
                else:
                    in_segment = False

        for x in range(width):
            in_segment = False
            for y in range(height):
                if bitmap[y][x] == 1:
                    if not in_segment:
                        col_segments[x] += 1
                        in_segment = True
                else:
                    in_segment = False

        rows_with_black = 0
        cols_with_black = 0
        total_row_segments = 0
        total_col_segments = 0
        rows_with_multi_segments = 0
        cols_with_multi_segments = 0
        max_row_fill_ratio = 0.0
        max_col_fill_ratio = 0.0

        for count, segments in zip(row_counts, row_segments):
            if count > 0:
                rows_with_black += 1
                total_row_segments += segments
                if segments >= 2:
                    rows_with_multi_segments += 1
                fill_ratio = count / max(width, 1)
                if fill_ratio > max_row_fill_ratio:
                    max_row_fill_ratio = fill_ratio

        for count, segments in zip(col_counts, col_segments):
            if count > 0:
                cols_with_black += 1
                total_col_segments += segments
                if segments >= 2:
                    cols_with_multi_segments += 1
                fill_ratio = count / max(height, 1)
                if fill_ratio > max_col_fill_ratio:
                    max_col_fill_ratio = fill_ratio

        top_edge_ratio, bottom_edge_ratio, left_edge_ratio, right_edge_ratio = (
            self._edge_ratios(comp)
        )

        comp["density"] = density
        comp["aspect_ratio"] = aspect_ratio
        comp["inverse_aspect_ratio"] = inverse_aspect_ratio
        comp["rows_with_black"] = rows_with_black
        comp["cols_with_black"] = cols_with_black
        comp["avg_row_segments"] = (
            total_row_segments / max(rows_with_black, 1)
        )
        comp["avg_col_segments"] = (
            total_col_segments / max(cols_with_black, 1)
        )
        comp["rows_with_multi_segments"] = rows_with_multi_segments
        comp["cols_with_multi_segments"] = cols_with_multi_segments
        comp["max_row_fill_ratio"] = max_row_fill_ratio
        comp["max_col_fill_ratio"] = max_col_fill_ratio
        comp["endpoints"] = endpoints
        comp["branch_points"] = branch_points
        comp["top_edge_ratio"] = top_edge_ratio
        comp["bottom_edge_ratio"] = bottom_edge_ratio
        comp["left_edge_ratio"] = left_edge_ratio
        comp["right_edge_ratio"] = right_edge_ratio

        return comp

    def component_density(self, comp: dict) -> float:
        """Return a component density, computing it if needed."""
        if "density" not in comp:
            box_area = max(comp["width"] * comp["height"], 1)
            comp["density"] = comp["area"] / box_area
        return comp["density"]

    def component_aspect_ratio(self, comp: dict) -> float:
        """Return width/height for a component."""
        if "aspect_ratio" not in comp:
            comp["aspect_ratio"] = comp["width"] / max(comp["height"], 1)
        return comp["aspect_ratio"]

    def is_border_like_component(self, comp: dict) -> bool:
        """Detect box frames and border-like shapes."""
        width = comp["width"]
        height = comp["height"]
        density = self.component_density(comp)
        if width < 16 or height < 16:
            return False

        strong_edges = 0
        for ratio in (
            comp.get("top_edge_ratio", 0.0),
            comp.get("bottom_edge_ratio", 0.0),
            comp.get("left_edge_ratio", 0.0),
            comp.get("right_edge_ratio", 0.0),
        ):
            if ratio >= 0.72:
                strong_edges += 1

        if strong_edges >= 3 and density <= 0.45:
            return True
        if (
            comp.get("top_edge_ratio", 0.0) >= 0.8
            and comp.get("bottom_edge_ratio", 0.0) >= 0.8
            and density <= 0.4
        ):
            return True
        if (
            comp.get("left_edge_ratio", 0.0) >= 0.8
            and comp.get("right_edge_ratio", 0.0) >= 0.8
            and density <= 0.4
        ):
            return True

        return False

    def is_straight_line_component(self, comp: dict) -> bool:
        """Detect components dominated by one horizontal or vertical stroke."""
        width = comp["width"]
        height = comp["height"]
        aspect = comp.get("aspect_ratio", self.component_aspect_ratio(comp))
        inverse_aspect = comp.get(
            "inverse_aspect_ratio", height / max(width, 1)
        )
        max_row_fill = comp.get("max_row_fill_ratio", 0.0)
        max_col_fill = comp.get("max_col_fill_ratio", 0.0)

        if width >= 30 and height <= 4 and max_row_fill >= 0.8:
            return True
        if height >= 30 and width <= 4 and max_col_fill >= 0.8:
            return True
        if aspect >= 10 and height <= 8 and max_row_fill >= 0.7:
            return True
        if inverse_aspect >= 10 and width <= 8 and max_col_fill >= 0.7:
            return True

        return False

    def is_sparse_diagonal_component(self, comp: dict) -> bool:
        """Detect sparse diagonal strokes and arrow shafts."""
        width = comp["width"]
        height = comp["height"]
        density = self.component_density(comp)
        aspect = comp.get("aspect_ratio", self.component_aspect_ratio(comp))
        inverse_aspect = comp.get("inverse_aspect_ratio", height / max(width, 1))

        if (aspect >= 4 or inverse_aspect >= 4) and density <= 0.13:
            if comp.get("avg_row_segments", 0.0) <= 1.25:
                if comp.get("avg_col_segments", 0.0) <= 1.25:
                    return True

        if (width >= 20 or height >= 20) and density <= 0.05:
            return True

        return False

    def is_arrowhead_component(self, comp: dict) -> bool:
        """Detect obvious arrowheads without rejecting small text letters."""
        width = comp["width"]
        height = comp["height"]
        density = self.component_density(comp)
        aspect = comp.get("aspect_ratio", self.component_aspect_ratio(comp))
        inverse_aspect = comp.get("inverse_aspect_ratio", height / max(width, 1))

        if width < 6 or height < 6 or width > 24 or height > 24:
            return False

        if density > 0.33:
            return False

        shape_is_slanted = (
            (aspect >= 1.6 and aspect <= 4.8)
            or (inverse_aspect >= 1.6 and inverse_aspect <= 4.8)
        )
        if not shape_is_slanted:
            return False

        if comp.get("rows_with_multi_segments", 0) > 1:
            return False
        if comp.get("cols_with_multi_segments", 0) > 1:
            return False
        if comp.get("branch_points", 0) > 1:
            return False
        if comp.get("endpoints", 0) > 4:
            return False

        return True

    def is_filled_block_component(self, comp: dict) -> bool:
        """Detect filled icons, large solid blocks, and decorative shapes."""
        width = comp["width"]
        height = comp["height"]
        density = self.component_density(comp)
        area = comp["area"]

        if width >= 18 and height >= 18 and density >= 0.85:
            return True
        if area >= 1800 and density >= 0.7:
            return True

        return False

    def is_large_sparse_shape(self, comp: dict) -> bool:
        """Detect large sparse non-text diagram shapes."""
        width = comp["width"]
        height = comp["height"]
        density = self.component_density(comp)

        if width >= 35 and height >= 35 and density <= 0.08:
            return True
        if (
            width >= 28
            and height >= 28
            and density <= 0.18
            and comp.get("avg_row_segments", 0.0) <= 1.25
            and comp.get("avg_col_segments", 0.0) <= 1.25
        ):
            return True

        return False

    def is_arrow_or_line_fragment(self, comp: dict) -> bool:
        """Detect obvious lines, arrow shafts, and arrow fragments."""
        width = comp["width"]
        height = comp["height"]
        aspect = comp.get("aspect_ratio", self.component_aspect_ratio(comp))
        inverse_aspect = comp.get("inverse_aspect_ratio", height / max(width, 1))

        if width >= 70 and height <= 4:
            return True
        if height >= 70 and width <= 4:
            return True
        if aspect > 18 or inverse_aspect > 18:
            return True
        if self.is_straight_line_component(comp):
            return True
        if self.is_sparse_diagonal_component(comp):
            return True
        if self.is_arrowhead_component(comp):
            return True

        return False

    def is_non_text_component(self, comp: dict, image_width: int = 0, image_height: int = 0) -> bool:
        """Reject components that are unlikely to be text."""
        width = comp["width"]
        height = comp["height"]
        area = comp["area"]
        density = self.component_density(comp)

        if area < 2:
            return True
        if width < 1 or height < 2:
            return True
        if width > self.max_width and height > max(24, self.max_height // 2):
            return True
        if height > self.max_height and width > max(20, self.max_width // 8):
            return True

        if self.is_arrow_or_line_fragment(comp):
            return True
        if self.is_border_like_component(comp):
            return True
        if self.is_filled_block_component(comp):
            return True
        if self.is_large_sparse_shape(comp):
            return True

        if density <= 0.012 and area >= 20:
            return True
        if density >= 0.96 and area >= 45:
            return True

        if (
            width >= 60
            and height <= 18
            and density < 0.35
            and comp.get("avg_col_segments", 0.0) <= 1.2
            and comp.get("rows_with_multi_segments", 0) <= 1
        ):
            return True

        if (
            height >= 60
            and width <= 18
            and density < 0.35
            and comp.get("avg_row_segments", 0.0) <= 1.2
            and comp.get("cols_with_multi_segments", 0) <= 1
        ):
            return True

        if image_width > 0 and image_height > 0:
            if width >= int(image_width * 0.9) and height <= 8:
                return True
            if height >= int(image_height * 0.9) and width <= 8:
                return True
            if width >= int(image_width * 0.92) and height >= int(image_height * 0.92):
                return True

        return False

    def filter_text_like_components(self, components: list) -> list:
        """Compatibility wrapper for existing callers."""
        kept, _ = self.split_text_and_non_text_components(components)
        return kept

    def filter_content_components(
        self,
        components: list,
        image_width: int = 0,
        image_height: int = 0,
    ) -> list:
        """Keep relaxed components for content-aware cropping."""
        filtered = []
        for comp in components:
            width = comp["width"]
            height = comp["height"]
            area = comp["area"]

            if area < 3:
                continue

            spans_whole_page = (
                image_width > 0
                and image_height > 0
                and width >= int(image_width * 0.98)
                and height >= int(image_height * 0.98)
            )
            page_border = self.is_border_like_component(comp) and width >= int(
                image_width * 0.6
            ) and height >= int(image_height * 0.6)

            if spans_whole_page or page_border:
                continue

            if self.is_straight_line_component(comp) and max(width, height) >= int(
                max(image_width, image_height) * 0.6
            ):
                continue

            filtered.append(comp)

        return filtered

    def filter_label_text_components(
        self,
        components: list,
        image_width: int = 0,
        image_height: int = 0,
    ) -> list:
        """Return only components that pass the text-like filter."""
        kept, _ = self.split_text_and_non_text_components(
            components, image_width=image_width, image_height=image_height
        )
        return kept

    def split_text_and_non_text_components(
        self,
        components: list,
        image_width: int = 0,
        image_height: int = 0,
    ) -> tuple:
        """Split components into kept text-like and rejected non-text lists."""
        kept = []
        rejected = []

        for comp in components:
            if self.is_non_text_component(
                comp,
                image_width=image_width,
                image_height=image_height,
            ):
                rejected.append(comp)
            else:
                kept.append(comp)

        return kept, rejected

    def vertical_overlap_ratio(self, a: dict, b: dict) -> float:
        """Return vertical overlap ratio using the smaller box height."""
        overlap_top = max(a["min_y"], b["min_y"])
        overlap_bottom = min(a["max_y"], b["max_y"])
        overlap_height = overlap_bottom - overlap_top + 1
        if overlap_height <= 0:
            return 0.0

        smaller_height = min(a["height"], b["height"])
        return overlap_height / max(smaller_height, 1)

    def horizontal_gap(self, a: dict, b: dict) -> int:
        """Return horizontal gap between two left-to-right boxes."""
        return b["min_x"] - a["max_x"] - 1

    def center_y(self, comp: dict) -> float:
        """Return vertical center."""
        return (comp["min_y"] + comp["max_y"]) / 2.0

    def baseline_distance(self, a: dict, b: dict) -> int:
        """Return baseline difference between two boxes."""
        return abs(a["max_y"] - b["max_y"])

    def _same_text_line(self, a: dict, b: dict, y_overlap_ratio: float) -> bool:
        """Return True when two components likely share one text baseline."""
        overlap_ratio = self.vertical_overlap_ratio(a, b)
        if overlap_ratio >= y_overlap_ratio:
            return True

        center_distance = abs(self.center_y(a) - self.center_y(b))
        if center_distance <= max(a["height"], b["height"]) * 0.65:
            return True

        return False

    def _merge_two_boxes(self, a: dict, b: dict) -> dict:
        """Return a new box covering both inputs and recompute features."""
        pixels = []
        if "pixels" in a:
            pixels.extend(a["pixels"])
        if "pixels" in b:
            pixels.extend(b["pixels"])

        merged = {
            "min_x": min(a["min_x"], b["min_x"]),
            "min_y": min(a["min_y"], b["min_y"]),
            "max_x": max(a["max_x"], b["max_x"]),
            "max_y": max(a["max_y"], b["max_y"]),
            "pixels": pixels,
            "area": a.get("area", 0) + b.get("area", 0),
            "char_count": a.get("char_count", 1) + b.get("char_count", 1),
        }
        merged["width"] = merged["max_x"] - merged["min_x"] + 1
        merged["height"] = merged["max_y"] - merged["min_y"] + 1
        return self._annotate_component(merged)

    def is_merge_compatible(self, current: dict, nxt: dict, x_gap: int, y_overlap_ratio: float) -> bool:
        """Return True when two boxes can be merged into one word box."""
        if self.is_arrow_or_line_fragment(nxt) or self.is_border_like_component(nxt):
            return False

        overlap_ratio = self.vertical_overlap_ratio(current, nxt)
        center_distance = abs(self.center_y(current) - self.center_y(nxt))
        if not (
            overlap_ratio >= y_overlap_ratio
            or center_distance <= max(current["height"], nxt["height"]) * 0.7
        ):
            return False

        height_ratio = max(current["height"], nxt["height"]) / max(
            min(current["height"], nxt["height"]), 1
        )
        if height_ratio > 2.8:
            return False

        baseline_shift = self.baseline_distance(current, nxt)
        average_height = (current["height"] + nxt["height"]) / 2.0
        if baseline_shift > average_height * 0.65:
            return False

        gap = self.horizontal_gap(current, nxt)
        allowed_gap = max(x_gap, int(average_height * 0.7))
        if gap > allowed_gap:
            return False

        if nxt["width"] > current["width"] * 5 and nxt["height"] <= 5:
            return False
        if nxt["height"] > current["height"] * 5 and nxt["width"] <= 5:
            return False

        return True

    def is_valid_final_box(
        self,
        box: dict,
        image_width: int = 0,
        image_height: int = 0,
    ) -> bool:
        """Reject final merged boxes that still look like diagram graphics."""
        width = box["width"]
        height = box["height"]
        area = box["area"]
        density = self.component_density(box)

        if area < 4:
            return False
        if width < 2 or height < 3:
            return False
        if self.is_arrow_or_line_fragment(box):
            return False
        if self.is_border_like_component(box):
            return False
        if self.is_filled_block_component(box):
            return False

        if density <= 0.015 and width >= 2 * height:
            return False
        if box.get("max_row_fill_ratio", 0.0) >= 0.96 and height <= 6:
            return False
        if box.get("max_col_fill_ratio", 0.0) >= 0.96 and width <= 6:
            return False

        if (
            width >= 55
            and height <= 18
            and density < 0.35
            and box.get("avg_col_segments", 0.0) <= 1.2
            and box.get("rows_with_multi_segments", 0) <= 1
            and box.get("char_count", 1) <= 4
        ):
            return False

        if (
            height >= 55
            and width <= 18
            and density < 0.35
            and box.get("avg_row_segments", 0.0) <= 1.2
            and box.get("cols_with_multi_segments", 0) <= 1
            and box.get("char_count", 1) <= 4
        ):
            return False

        if (
            width >= 50
            and height <= 20
            and density < 0.32
            and box.get("char_count", 1) <= 3
            and box.get("branch_points", 0) <= 6
        ):
            return False

        if (
            height >= 50
            and width <= 20
            and density < 0.32
            and box.get("char_count", 1) <= 3
            and box.get("branch_points", 0) <= 6
        ):
            return False

        if image_width > 0 and width >= int(image_width * 0.95) and height <= 12:
            return False
        if image_height > 0 and height >= int(image_height * 0.95) and width <= 12:
            return False

        return True

    def is_clean_final_text_box(
        self,
        box: dict,
        image_width: int = 0,
        image_height: int = 0,
    ) -> bool:
        """Stricter final validation used for Person 2-facing outputs."""
        if not self.is_valid_final_box(box, image_width=image_width, image_height=image_height):
            return False

        width = box["width"]
        height = box["height"]
        density = self.component_density(box)
        char_count = box.get("char_count", 1)

        if width < 3 or height < 4:
            return False
        if density <= 0.02 and width >= height * 1.8:
            return False
        if (
            char_count <= 1
            and box.get("max_row_fill_ratio", 0.0) >= 0.92
            and width >= 40
            and height <= 20
        ):
            return False
        if (
            char_count <= 1
            and box.get("max_col_fill_ratio", 0.0) >= 0.92
            and height >= 40
            and width <= 20
        ):
            return False

        return True

    def filter_clean_final_text_boxes(
        self,
        boxes: list,
        image_width: int = 0,
        image_height: int = 0,
    ) -> list:
        """Return final clean boxes recommended for downstream OCR stages."""
        filtered = []
        for box in boxes:
            if self.is_clean_final_text_box(
                box,
                image_width=image_width,
                image_height=image_height,
            ):
                filtered.append(box)
        return filtered

    def merge_text_components_by_line(
        self,
        components: list,
        x_gap: int = 8,
        y_overlap_ratio: float = 0.25,
    ) -> list:
        """Merge text-like components into word-level boxes using line-aware rules."""
        if not components:
            return []

        candidates = sorted(components, key=lambda comp: (comp["min_y"], comp["min_x"]))
        lines = []

        for comp in candidates:
            best_index = -1
            best_score = None

            for index, line in enumerate(lines):
                line_box = line["box"]
                if not self._same_text_line(line_box, comp, y_overlap_ratio):
                    continue

                height_ratio = max(line["avg_height"], comp["height"]) / max(
                    min(line["avg_height"], comp["height"]), 1
                )
                if height_ratio > 3.0:
                    continue

                score = abs(self.center_y(line_box) - self.center_y(comp))
                if best_score is None or score < best_score:
                    best_score = score
                    best_index = index

            if best_index == -1:
                lines.append({
                    "box": dict(comp),
                    "components": [comp],
                    "avg_height": comp["height"],
                })
            else:
                lines[best_index]["components"].append(comp)
                lines[best_index]["box"] = self._merge_two_boxes(
                    lines[best_index]["box"], comp
                )
                total_height = 0
                for item in lines[best_index]["components"]:
                    total_height += item["height"]
                lines[best_index]["avg_height"] = total_height / len(
                    lines[best_index]["components"]
                )

        lines.sort(key=lambda line: (line["box"]["min_y"], line["box"]["min_x"]))

        merged_boxes = []
        for line in lines:
            line_components = sorted(
                line["components"], key=lambda comp: (comp["min_x"], comp["min_y"])
            )
            current = dict(line_components[0])

            for nxt in line_components[1:]:
                if self.is_merge_compatible(current, nxt, x_gap, y_overlap_ratio):
                    current = self._merge_two_boxes(current, nxt)
                else:
                    merged_boxes.append(current)
                    current = dict(nxt)

            merged_boxes.append(current)

        return merged_boxes

    def merge_nearby_components(
        self,
        components: list,
        x_gap: int = 12,
        y_gap: int = 12,
    ) -> list:
        """Coarsely merge nearby components for crop-region grouping."""
        if not components:
            return []

        boxes = [dict(component) for component in components]
        changed = True

        while changed:
            changed = False
            new_boxes = []
            used = [False] * len(boxes)

            for index, box in enumerate(boxes):
                if used[index]:
                    continue

                current = dict(box)
                used[index] = True

                for other_index in range(index + 1, len(boxes)):
                    if used[other_index]:
                        continue

                    other = boxes[other_index]
                    close_x = (
                        current["min_x"] - x_gap <= other["max_x"]
                        and other["min_x"] - x_gap <= current["max_x"]
                    )
                    close_y = (
                        current["min_y"] - y_gap <= other["max_y"]
                        and other["min_y"] - y_gap <= current["max_y"]
                    )

                    if close_x and close_y:
                        current = self._merge_two_boxes(current, other)
                        used[other_index] = True
                        changed = True

                new_boxes.append(current)

            boxes = new_boxes

        return boxes

    def sort_components_reading_order(self, components: list) -> list:
        """Sort boxes top-to-bottom and then left-to-right."""
        return sorted(components, key=lambda comp: (comp["min_y"], comp["min_x"]))
