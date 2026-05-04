# src package — ResearchPaperFigureOCR
# Person 1 modules: image_loader, preprocessing, cropper, connected_components, output_writer
# Person 2 modules (placeholders): segmentation, template_matching

from src.image_loader import ImageLoader
from src.preprocessing import ImagePreprocessor
from src.cropper import FigureCropper
from src.connected_components import ConnectedComponentDetector
from src.output_writer import OutputWriter
from src.pipeline import OCRTextRegionPipeline
from src.segmentation import CharacterSegmenter
from src.template_matching import TemplateMatcher

__all__ = [
    "ImageLoader",
    "ImagePreprocessor",
    "FigureCropper",
    "ConnectedComponentDetector",
    "OutputWriter",
    "OCRTextRegionPipeline",
    "CharacterSegmenter",
    "TemplateMatcher",
]
