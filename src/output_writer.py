"""
src/output_writer.py
---------------------
Handles all output: bounding-box visualisation and text-file writing.

Pillow is used *only* for:
  - Converting a Python 2-D list back to a PIL image.
  - Drawing rectangles via ImageDraw.

No NumPy, no OpenCV.

Person 1 responsibility.
"""

import os
from PIL import Image, ImageDraw


class OutputWriter:
    """
    Writes all pipeline outputs to disk.

    Responsibilities:
    - Ensure the output directory exists.
    - Overlay bounding boxes on the cropped RGB image and save it.
    - Write the extracted-text placeholder file for Person 2.
    """

    def __init__(self) -> None:
        """Initialise OutputWriter (stateless)."""
        pass

    # ------------------------------------------------------------------
    # Directory helper
    # ------------------------------------------------------------------

    def ensure_output_dir(self, output_dir: str) -> None:
        """
        Create *output_dir* (and any missing parents) if it does not
        already exist.

        Parameters
        ----------
        output_dir : str
            Path to the desired output directory.
        """
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Bounding-box visualisation
    # ------------------------------------------------------------------

    def draw_bounding_boxes(
        self,
        rgb_matrix: list,
        boxes: list,
        output_path: str,
        color: tuple = (255, 0, 0),
        thickness: int = 2,
    ) -> None:
        """
        Draw coloured bounding rectangles on the cropped RGB image and
        save the result.

        Steps:
        1. Convert the Python 2-D RGB list to a PIL Image manually.
        2. Use PIL ImageDraw to draw each rectangle.
        3. Save the annotated image.

        Parameters
        ----------
        rgb_matrix : list
            2-D list [height][width] of (R, G, B) tuples representing the
            **cropped** figure image.
        boxes : list
            List of dicts with keys ``min_x``, ``min_y``, ``max_x``,
            ``max_y`` in the *cropped* coordinate system.
        output_path : str
            Destination file path for the annotated PNG.
        color : tuple, optional
            RGB colour of the bounding-box outline (default red).
        thickness : int, optional
            Line thickness in pixels (default 2).
        """
        height = len(rgb_matrix)
        width = len(rgb_matrix[0]) if height > 0 else 0

        # --- Step 1: build a PIL image from the Python matrix manually ---
        pil_image = Image.new("RGB", (width, height))
        for y in range(height):
            for x in range(width):
                r, g, b = rgb_matrix[y][x]
                pil_image.putpixel((x, y), (int(r), int(g), int(b)))

        # --- Step 2: draw rectangles using ImageDraw ---
        draw = ImageDraw.Draw(pil_image)

        for box in boxes:
            x1 = max(0, min(width - 1, box["min_x"])) if width > 0 else 0
            y1 = max(0, min(height - 1, box["min_y"])) if height > 0 else 0
            x2 = max(0, min(width - 1, box["max_x"])) if width > 0 else 0
            y2 = max(0, min(height - 1, box["max_y"])) if height > 0 else 0

            # Draw rectangle with the requested thickness by drawing
            # multiple nested rectangles
            for t in range(thickness):
                draw.rectangle(
                    [x1 - t, y1 - t, x2 + t, y2 + t],
                    outline=color,
                )

        # --- Step 3: save ---
        pil_image.save(output_path)

    # ------------------------------------------------------------------
    # Text-file output
    # ------------------------------------------------------------------

    def write_text_file(self, output_path: str, text: str) -> None:
        """
        Create or overwrite the extracted-text file at *output_path*.

        Parameters
        ----------
        output_path : str
            Destination file path (e.g. ``output/extracted_text.txt``).
        text : str
            Content to write.
        """
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(text)
