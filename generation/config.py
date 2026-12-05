"""Four paper benchmarks and fixed, local generation prompts."""
from dataclasses import dataclass

VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)
CITY_CLASSES = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
ART_NEGATIVE = "Disfigured, poorly drawn, wrong anatomy, ugly, disgusting, bad architecture, collaged, patched"

@dataclass(frozen=True)
class Benchmark:
    source: str
    target: str
    classes: tuple[str, ...]
    prompt: str
    negative: str
    road: bool = False
    min_size: float = 0.1
    foreground_strength: float = 0.4
    background_strength: float = 0.6

BENCHMARKS = {
    "voc-clipart": Benchmark("VOC0712", "clipart", VOC_CLASSES,
        "A clipart, anime, cartoon style, hand drawn brief stroke ", ART_NEGATIVE,
        foreground_strength=0.5, background_strength=0.5),
    "voc-watercolor": Benchmark("VOC0712_6", "watercolor",
        ("bicycle", "bird", "car", "cat", "dog", "person"),
        "A vintage-inspired ink painting, watercolor style ", ART_NEGATIVE),
    "sim10k-cityscapes": Benchmark("sim10k", "cityscapes_car_only", ("car",),
        "A realistic street scene, urban city view, photorealistic, taken from a dashcam, soft natural lighting, European urban architecture, overcast sky ",
        "Cartoon style, video game graphics, low resolution, artificial color, unrealistic lighting, pixelated, low quality, 3D rendering, GTA style", True, 0.05, background_strength=0.5),
    "cityscapes-foggy": Benchmark("cityscapes", "foggy_cityscapes", CITY_CLASSES,
        "A city street in fog, overcast weather, low contrast, soft ambient light, slightly desaturated colors, realistic atmosphere, veiled by mist, early morning haze ",
        "Sunny, clear sky, high contrast, strong shadows, colorful, vivid lighting, vibrant colors, surreal, fantasy, cartoon, illustration",
        True, 0.02, 0.6, 0.4),
}
