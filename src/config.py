"""
FashionVision AI — Central Configuration
========================================
All model names, paths, and fashion domain taxonomies live here so the rest
of the codebase stays free of magic strings. The taxonomies below are used
to build the *text prompts* that CLIP compares against images (zero-shot
classification), which is the core multimodal trick of this project.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_DIR = DATA_DIR / "database"          # gallery images for similarity search
SAMPLES_DIR = DATA_DIR / "samples"            # a few demo query images
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npz" # precomputed CLIP embeddings
METADATA_FILE = DATA_DIR / "metadata.json"    # per-image metadata (filename, labels)
ASSETS_DIR = PROJECT_ROOT / "assets"

# --------------------------------------------------------------------------
# Pretrained model identifiers (Hugging Face Hub)
# --------------------------------------------------------------------------
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"   # ViT-B/32 CLIP — fast & accurate
BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"
DEVICE_PREFERENCE = "cuda"                          # falls back to CPU automatically

# Transfer-learning backbones (torchvision) used by src/classifier.py
RESNET_WEIGHTS = "IMAGENET1K_V2"
EFFICIENTNET_VARIANT = "efficientnet_b0"

# --------------------------------------------------------------------------
# Image preprocessing
# --------------------------------------------------------------------------
IMAGE_SIZE = 224                                    # CLIP/ResNet expected input
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}

# --------------------------------------------------------------------------
# Fashion taxonomies — used to build CLIP zero-shot text prompts
# --------------------------------------------------------------------------
CLOTHING_CATEGORIES = [
    "dress", "t-shirt", "shirt", "blouse", "sweater", "hoodie", "jacket",
    "coat", "blazer", "jeans", "trousers", "shorts", "skirt", "suit",
    "saree", "kurta", "lehenga", "jumpsuit", "cardigan", "tank top",
    "polo shirt", "sweatshirt", "leggings", "gown",
]

FASHION_STYLES = [
    "casual", "formal", "business casual", "streetwear", "bohemian",
    "vintage", "sporty athleisure", "elegant evening", "casual summer",
    "winter cozy", "minimalist", "preppy", "ethnic traditional", "party",
]

DOMINANT_COLORS = [
    "black", "white", "gray", "navy blue", "sky blue", "royal blue",
    "red", "maroon", "pink", "hot pink", "orange", "yellow", "mustard",
    "green", "olive green", "mint green", "teal", "purple", "lavender",
    "brown", "beige", "cream", "khaki", "gold", "silver", "multicolor floral",
]

FABRIC_TYPES = [
    "cotton", "denim", "silk", "satin", "leather", "wool knit", "linen",
    "chiffon", "velvet", "lace", "polyester blend", "corduroy", "tweed",
]

FORMALITY_LEVELS = ["casual everyday wear", "semi-formal wear", "formal wear"]

SEASONS = ["summer", "winter", "spring", "autumn", "all-season"]

OCCASIONS = [
    "office work", "party", "wedding", "beach vacation", "gym workout",
    "casual outing", "date night", "festival", "travel",
]

# Prompt templates: prompt-ensembling improves CLIP zero-shot accuracy.
PROMPT_TEMPLATES = [
    "a photo of a {}",
    "a photo of a person wearing a {}",
    "a fashion product photo of a {}",
]

# --------------------------------------------------------------------------
# Similarity search
# --------------------------------------------------------------------------
TOP_K = 5             # number of similar items returned
MIN_SIMILARITY = 0.5  # gallery hits below this cosine score are hidden
