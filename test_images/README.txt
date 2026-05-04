test_images/
=============

Place research paper figure images here for batch processing.

Supported extensions: .png  .jpg  .jpeg

Run:
    python batch_test.py

Results will be saved to:
    output/batch_results/<image_name>/
        grayscale_image.png
        binary_image.png
        cropped_figure.png
        detected_text_regions.png
        crop_box.txt
        text_boxes.txt
        extracted_text.txt

For single-image testing use:
    python main.py          (input/page1.png → output/)
