"""
src/image_loader.py
-------------------
Handles all image I/O using Pillow.
- Reading: PIL.Image.open → pure Python 2-D list (no NumPy)
- Writing: pure Python 2-D list → PIL.Image → saved file

Person 1 responsibility.
"""

from PIL import Image


class ImageLoader:
    """
    Loads images from disk into plain Python 2-D lists and saves
    processed matrices back to disk using Pillow.

    No NumPy arrays are used at any point.
    """

    def __init__(self) -> None:
        """Initialise ImageLoader (stateless)."""
        pass

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_rgb_image(self, image_path: str) -> list:
        """
        Open an image file and return its pixel data as a 2-D Python list.

        Parameters
        ----------
        image_path : str
            Absolute or relative path to the source image.

        Returns
        -------
        list
            A 2-D list of shape [height][width] where each element is an
            (R, G, B) tuple of integers in [0, 255].

        Raises
        ------
        FileNotFoundError
            If *image_path* does not exist on disk.
        """
        # Open via Pillow and force RGB colour space so we always get 3 channels
        pil_image = Image.open(image_path).convert("RGB")

        width, height = pil_image.size

        # Build a plain Python 2-D list row by row
        # pil_image.getpixel((x, y)) returns (R, G, B)
        rgb_matrix: list = []
        for y in range(height):
            row: list = []
            for x in range(width):
                pixel = pil_image.getpixel((x, y))   # (R, G, B)
                row.append(pixel)
            rgb_matrix.append(row)

        return rgb_matrix

    # ------------------------------------------------------------------
    # Saving helpers
    # ------------------------------------------------------------------

    def save_grayscale_image(self, gray_matrix: list, output_path: str) -> None:
        """
        Persist a 2-D grayscale matrix to *output_path*.

        Parameters
        ----------
        gray_matrix : list
            2-D list [height][width] of integer intensity values (0-255).
        output_path : str
            Destination file path (format inferred from extension).
        """
        height = len(gray_matrix)
        width = len(gray_matrix[0]) if height > 0 else 0

        # Create a blank 'L' (8-bit greyscale) PIL image
        pil_image = Image.new("L", (width, height))

        # Write every pixel manually — no NumPy putdata shortcuts
        for y in range(height):
            for x in range(width):
                pil_image.putpixel((x, y), int(gray_matrix[y][x]))

        pil_image.save(output_path)

    def save_binary_image(self, binary_matrix: list, output_path: str) -> None:
        """
        Persist a 2-D binary matrix (values 0 or 255) to *output_path*.

        Parameters
        ----------
        binary_matrix : list
            2-D list [height][width] of integer values (0 or 255).
        output_path : str
            Destination file path.
        """
        height = len(binary_matrix)
        width = len(binary_matrix[0]) if height > 0 else 0

        pil_image = Image.new("L", (width, height))

        for y in range(height):
            for x in range(width):
                pil_image.putpixel((x, y), int(binary_matrix[y][x]))

        pil_image.save(output_path)

    def save_rgb_matrix(self, rgb_matrix: list, output_path: str) -> None:
        """
        Persist a 2-D RGB matrix to *output_path*.

        Parameters
        ----------
        rgb_matrix : list
            2-D list [height][width] of (R, G, B) tuples.
        output_path : str
            Destination file path.
        """
        height = len(rgb_matrix)
        width = len(rgb_matrix[0]) if height > 0 else 0

        pil_image = Image.new("RGB", (width, height))

        for y in range(height):
            for x in range(width):
                r, g, b = rgb_matrix[y][x]
                pil_image.putpixel((x, y), (int(r), int(g), int(b)))

        pil_image.save(output_path)
