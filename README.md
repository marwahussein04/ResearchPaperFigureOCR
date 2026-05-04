# Research Paper Figure OCR

From-scratch text-region detection for research-paper figures, diagrams, slides, flowcharts, architecture drawings, and screenshots.

## Scope

This project currently does text detection only:

- detect visible text regions
- draw bounding boxes around text
- export final text-region coordinates

It does not perform OCR text recognition yet.

## Constraints

- No OpenCV
- No NumPy
- No OCR libraries
- Pillow is used only for image loading, image saving, and drawing boxes
- All image-processing logic is implemented with Python lists, loops, and connected components

## Pipeline Overview

### 1. Preprocessing

- RGB to grayscale conversion with a manual luminosity formula
- contrast normalization using percentile-based stretching
- robust binarization using:
  - Otsu-style global thresholding
  - local mean adaptive thresholding
- small-noise removal
- tiny gap bridging for broken strokes
- optional long horizontal and vertical line removal

### 2. Connected Components

Connected components are found with pure-Python BFS.

Each component stores:

- `min_x`, `min_y`, `max_x`, `max_y`
- `width`, `height`
- `area`
- `density`
- `aspect_ratio`
- local structural features such as fill ratios, segment counts, and edge occupancy

### 3. Non-Text Rejection

Components are filtered with general geometric rules to reject:

- long horizontal lines
- long vertical lines
- sparse diagonal strokes
- arrow fragments and arrowheads
- page borders and frame-like boxes
- filled blocks and icons
- large sparse diagram shapes
- tiny noise

### 4. Character-to-Word Merging

Text-like components are grouped into lines using:

- vertical overlap
- center-y distance
- height compatibility
- baseline consistency

Within each line, components merge only when the horizontal gap is small enough relative to text size.

### 5. Final Validation

Merged boxes are validated again to reject boxes that still look like:

- connector lines
- borders
- elongated single-stroke graphics
- sparse non-text regions

## Cropping

Cropping is content-aware, but conservative.

- If the image is already mostly a figure or screenshot, the pipeline may keep the full image.
- If a large page contains a smaller content cluster, it crops around the strongest grouped content region.
- If the crop is too small or likely to cut visible content, it falls back to the full image.

## Outputs

### Single image

Running `python main.py` writes to `output/`:

- `grayscale_image.png`
- `binary_image.png`
- `cropped_figure.png`
- `cropped_binary.png`
- `debug_all_components.png`
- `debug_kept_components.png`
- `debug_rejected_components.png`
- `debug_line_removed_binary.png`
- `detected_text_regions.png`
- `detected_text_regions_clean.png`
- `final_text_boxes.txt`
- `crop_box.txt`
- `extracted_text.txt`

### Batch mode

Running `python batch_test.py` writes per-image outputs under:

- `output/batch_results/<image_name>/`

It also writes:

- `output/batch_results/summary.csv`

CSV columns:

- `image_name`
- `status`
- `crop_box`
- `raw_components`
- `kept_components`
- `rejected_components`
- `final_text_boxes`
- `error`

## Debug Images

- `debug_all_components.png`: all raw connected components after preprocessing
- `debug_kept_components.png`: components that passed the text-like filter
- `debug_rejected_components.png`: components rejected as non-text
- `detected_text_regions.png`: broader debug detection after merging
- `detected_text_regions_clean.png`: cleaner final detection intended for downstream use

`final_text_boxes.txt` is the recommended file for Person 2 or any later recognition stage.

## Run Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the single-image pipeline:

```bash
python main.py
```

Run the batch test set:

```bash
python batch_test.py
```

## Project Files

- `main.py`: single-image entry point
- `batch_test.py`: batch runner for all images in `test_images/`
- `src/image_loader.py`: Pillow-based image I/O
- `src/preprocessing.py`: grayscale conversion, normalization, thresholding, cleanup, optional line removal
- `src/cropper.py`: robust content-aware cropping
- `src/connected_components.py`: BFS connected components, filtering, merging, final validation
- `src/output_writer.py`: debug drawing and text-file output
- `src/pipeline.py`: shared pipeline used by both entry points

## Limitations

This detector is still based on connected foreground regions, not semantic text understanding. In complex diagrams it may still keep a few arrows, borders, or decorative elements, especially when those shapes have text-like size and contrast. It is designed to prefer keeping real text over over-filtering, so some extra boxes can remain in difficult images.
