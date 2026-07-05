"""
FashionVision AI — Accessory & Outfit Recommender
=================================================
Steps 5 & 6 of the architecture.

Design: a knowledge-based recommender driven by the *AI-predicted*
attributes (category, style, color, formality, season) from the CLIP
analyzer. The fashion pairing rules encode stylist domain knowledge —
color harmony, formality matching, and seasonal appropriateness — and every
recommendation carries an explicit natural-language *reason*, which makes
the system explainable (a key talking point for the viva).

Why not a learned recommender? A collaborative-filtering or learned model
needs large interaction datasets; a rules-over-embeddings hybrid gives
high-quality, controllable, explainable output with zero training — exactly
the transfer-learning-first philosophy of this project.
"""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# Stylist knowledge base
# ---------------------------------------------------------------------------

# Color harmony: for each dominant garment color family → accessory palette.
COLOR_HARMONY = {
    "black":  ["silver", "white", "red", "gold"],
    "white":  ["tan", "gold", "pastel", "navy"],
    "gray":   ["black", "burgundy", "blush pink"],
    "blue":   ["white", "beige", "silver", "tan brown"],
    "red":    ["black", "gold", "nude"],
    "pink":   ["white", "gray", "rose gold"],
    "green":  ["brown", "cream", "gold"],
    "yellow": ["white", "denim blue", "brown"],
    "brown":  ["cream", "olive", "gold"],
    "beige":  ["white", "brown", "emerald"],
    "purple": ["silver", "black", "gray"],
    "orange": ["navy", "white", "brown"],
    "default": ["neutral tan", "white", "silver"],
}

# Accessory sets keyed by (formality bucket) — the workhorse lookup table.
ACCESSORY_RULES = {
    "casual": {
        "footwear": ["white sneakers", "canvas slip-ons", "strappy sandals"],
        "bag": ["beige canvas tote", "crossbody sling bag"],
        "jewelry": ["minimalist watch", "silver bracelet", "small hoop earrings"],
        "extras": ["baseball cap", "round sunglasses", "denim jacket"],
    },
    "semi-formal": {
        "footwear": ["leather loafers", "block-heel pumps", "chelsea boots"],
        "bag": ["structured leather handbag", "slim messenger bag"],
        "jewelry": ["pendant necklace", "leather-strap watch", "stud earrings"],
        "extras": ["silk scarf", "slim belt", "light blazer"],
    },
    "formal": {
        "footwear": ["oxford dress shoes", "classic stiletto heels"],
        "bag": ["leather briefcase", "satin clutch"],
        "jewelry": ["pearl earrings", "cufflinks", "dress watch"],
        "extras": ["pocket square", "formal tie", "tailored overcoat"],
    },
}

# Outfit completion: what garments pair with the detected category.
OUTFIT_PAIRINGS = {
    "dress":    ["light denim jacket", "cropped cardigan", "sheer shrug"],
    "t-shirt":  ["slim-fit jeans", "chino shorts", "bomber jacket"],
    "shirt":    ["tailored trousers", "dark-wash jeans", "navy blazer"],
    "blouse":   ["pencil skirt", "high-waist trousers", "structured blazer"],
    "jeans":    ["white tee", "oversized knit sweater", "leather jacket"],
    "skirt":    ["tucked-in blouse", "fitted turtleneck", "cropped jacket"],
    "sweater":  ["straight-leg jeans", "wool coat", "plaid scarf"],
    "hoodie":   ["joggers", "denim jeans", "puffer vest"],
    "blazer":   ["crisp white shirt", "slim trousers", "silk camisole"],
    "suit":     ["dress shirt", "silk tie", "leather belt"],
    "jacket":   ["basic tee", "dark jeans", "ankle boots"],
    "shorts":   ["linen shirt", "graphic tee", "espadrilles"],
    "kurta":    ["churidar", "nehru jacket", "juttis"],
    "saree":    ["embellished blouse", "clutch", "jhumka earrings"],
    "default":  ["neutral layering piece", "well-fitted denim", "classic white top"],
}

SEASON_EXTRAS = {
    "summer": ["straw hat", "polarised sunglasses"],
    "winter": ["wool beanie", "knit scarf", "leather gloves"],
    "spring": ["light trench coat"],
    "autumn": ["suede ankle boots", "long cardigan"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _formality_bucket(formality_label: str) -> str:
    if "formal wear" == formality_label.strip():
        return "formal"
    if "semi" in formality_label:
        return "semi-formal"
    return "casual"


def _color_family(color_label: str) -> str:
    for family in COLOR_HARMONY:
        if family in color_label:
            return family
    return "default"


def _lookup(table: dict, key: str):
    return table.get(key, table["default"]) if "default" in table else table.get(key, [])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def recommend_accessories(clip_report: Dict) -> List[Dict]:
    """Step 5 — accessory recommendations with per-item reasoning."""
    category = clip_report["category"][0]["label"]
    color = clip_report["color"][0]["label"]
    style = clip_report["style"][0]["label"]
    formality = clip_report["formality"][0]["label"]
    season = clip_report["season"][0]["label"]

    bucket = _formality_bucket(formality)
    palette = COLOR_HARMONY[_color_family(color)]
    rules = ACCESSORY_RULES[bucket]

    recs = [
        {
            "item": rules["footwear"][0],
            "type": "Footwear",
            "reason": f"{rules['footwear'][0].capitalize()} keep the look grounded in the "
                      f"{bucket} register of a {style} {category}.",
        },
        {
            "item": f"{palette[0]} {rules['bag'][0].split(' ', 1)[-1]}",
            "type": "Bag",
            "reason": f"A {palette[0]}-toned bag harmonises with the {color} base — "
                      f"adjacent neutrals lift the dominant colour without competing.",
        },
        {
            "item": rules["jewelry"][0],
            "type": "Jewelry",
            "reason": f"{rules['jewelry'][0].capitalize()} adds polish while matching the "
                      f"{bucket} dress code.",
        },
        {
            "item": rules["jewelry"][1],
            "type": "Jewelry",
            "reason": f"A subtle second accent that complements {palette[1]} tones in the palette.",
        },
    ]

    for extra in SEASON_EXTRAS.get(season, [])[:1]:
        recs.append(
            {
                "item": extra,
                "type": "Seasonal",
                "reason": f"Practical and stylish for {season} wear.",
            }
        )
    return recs


def complete_outfit(clip_report: Dict) -> Dict:
    """Step 6 — full outfit suggestion around the detected garment."""
    category = clip_report["category"][0]["label"]
    color = clip_report["color"][0]["label"]
    style = clip_report["style"][0]["label"]
    formality = clip_report["formality"][0]["label"]

    bucket = _formality_bucket(formality)
    rules = ACCESSORY_RULES[bucket]
    pairings = _lookup(OUTFIT_PAIRINGS, category)
    palette = COLOR_HARMONY[_color_family(color)]

    return {
        "anchor": f"{color} {category}",
        "layers_and_pairings": pairings,
        "footwear": rules["footwear"][:2],
        "bags": rules["bag"],
        "jewelry": rules["jewelry"][:2],
        "summary": (
            f"Anchor the outfit with the {color} {category}. Pair it with "
            f"{pairings[0]} and {rules['footwear'][0]}; finish with "
            f"{rules['jewelry'][0]} and a {palette[0]} {rules['bag'][0].split(' ', 1)[-1]}. "
            f"The result is a cohesive {style} look that respects the "
            f"{bucket} dress code while using colour harmony "
            f"({color} × {palette[0]}) for visual balance."
        ),
    }


def styling_insights(clip_report: Dict) -> List[str]:
    """Step 7b — general fashion insights derived from the analysis."""
    color = clip_report["color"][0]["label"]
    style = clip_report["style"][0]["label"]
    season = clip_report["season"][0]["label"]
    occasion = clip_report["occasion"][0]["label"]
    palette = COLOR_HARMONY[_color_family(color)]

    return [
        f"Colour theory: {color} pairs naturally with {', '.join(palette[:3])} — "
        f"keep accessories inside this palette for a coordinated look.",
        f"Styling direction: lean into the {style} aesthetic with one statement "
        f"piece and keep the rest minimal (the 'one hero item' rule).",
        f"Occasion fit: this piece reads best for {occasion}; dress it up or "
        f"down by swapping footwear formality.",
        f"Season note: fabrics and layers here suit {season} — transition "
        f"across seasons by adding or removing a light outer layer.",
    ]
