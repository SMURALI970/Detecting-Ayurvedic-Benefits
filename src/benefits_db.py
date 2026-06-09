"""
benefits_db.py
--------------
Ayurvedic benefits database for common Indian medicinal plants.
Each entry contains: botanical name, common names, and medicinal benefits.
"""

PLANT_BENEFITS = {
    "Tulsi": {
        "botanical_name": "Ocimum tenuiflorum",
        "common_names": ["Holy Basil", "Sacred Basil", "Tulasi"],
        "benefits": [
            "Boosts immunity and fights infections",
            "Relieves stress and anxiety (adaptogen)",
            "Treats cold, cough, and respiratory disorders",
            "Anti-inflammatory and antibacterial properties",
            "Improves digestion and reduces bloating",
            "Regulates blood sugar levels",
        ],
        "parts_used": "Leaves, seeds, roots",
        "taste": "Pungent, bitter",
    },
    "Neem": {
        "botanical_name": "Azadirachta indica",
        "common_names": ["Indian Lilac", "Margosa"],
        "benefits": [
            "Powerful antibacterial and antifungal agent",
            "Treats skin diseases (acne, eczema, psoriasis)",
            "Purifies blood and detoxifies the body",
            "Controls blood sugar in diabetics",
            "Natural pesticide and insect repellent",
            "Strengthens teeth and gums",
        ],
        "parts_used": "Leaves, bark, seeds, oil",
        "taste": "Bitter",
    },
    "Aloe Vera": {
        "botanical_name": "Aloe barbadensis miller",
        "common_names": ["Ghritkumari", "Burn Plant"],
        "benefits": [
            "Soothes burns, wounds, and skin irritation",
            "Moisturizes and heals dry skin",
            "Aids digestion and relieves constipation",
            "Anti-inflammatory properties",
            "Boosts immune system",
            "Reduces dental plaque and mouth ulcers",
        ],
        "parts_used": "Gel, latex from leaves",
        "taste": "Bitter",
    },
    "Turmeric": {
        "botanical_name": "Curcuma longa",
        "common_names": ["Haldi", "Golden Spice"],
        "benefits": [
            "Powerful anti-inflammatory compound (curcumin)",
            "Strong antioxidant properties",
            "Improves brain function and memory",
            "Reduces risk of heart disease",
            "Helps prevent and treat cancer",
            "Treats arthritis and joint pain",
        ],
        "parts_used": "Rhizome (root)",
        "taste": "Bitter, pungent",
    },
    "Ashwagandha": {
        "botanical_name": "Withania somnifera",
        "common_names": ["Indian Ginseng", "Winter Cherry"],
        "benefits": [
            "Reduces stress and anxiety significantly",
            "Boosts testosterone and fertility in men",
            "Increases muscle mass and strength",
            "Lowers blood sugar and cortisol levels",
            "Improves brain function and memory",
            "Anti-cancer properties",
        ],
        "parts_used": "Roots, leaves",
        "taste": "Bitter, astringent",
    },
    "Amla": {
        "botanical_name": "Phyllanthus emblica",
        "common_names": ["Indian Gooseberry", "Amalaki"],
        "benefits": [
            "Richest natural source of Vitamin C",
            "Improves hair growth and prevents hair fall",
            "Enhances digestion and metabolism",
            "Boosts immunity against infections",
            "Reduces cholesterol and blood pressure",
            "Anti-aging and skin brightening properties",
        ],
        "parts_used": "Fruit, seeds, leaves, bark",
        "taste": "Sour, bitter, astringent",
    },
    "Brahmi": {
        "botanical_name": "Bacopa monnieri",
        "common_names": ["Water Hyssop", "Herb of Grace"],
        "benefits": [
            "Enhances memory and cognitive function",
            "Reduces anxiety and mental fatigue",
            "Treats epilepsy and neurological disorders",
            "Improves concentration and learning",
            "Anti-inflammatory for the brain",
            "Promotes hair growth",
        ],
        "parts_used": "Whole plant",
        "taste": "Bitter, astringent",
    },
    "Giloy": {
        "botanical_name": "Tinospora cordifolia",
        "common_names": ["Guduchi", "Heart-leaved Moonseed"],
        "benefits": [
            "Boosts immunity and fights chronic fever",
            "Manages blood sugar in diabetics",
            "Improves digestion and reduces acidity",
            "Powerful detoxifier for liver and kidney",
            "Anti-arthritic and reduces joint inflammation",
            "Used in dengue and chikungunya recovery",
        ],
        "parts_used": "Stem, roots, leaves",
        "taste": "Bitter, astringent",
    },
}


def get_benefits(plant_name: str) -> dict:
    """Return benefits dict for a plant name (case-insensitive)."""
    for key, value in PLANT_BENEFITS.items():
        if key.lower() == plant_name.lower():
            return {"plant": key, **value}
    return {}


def get_all_plant_names() -> list:
    """Return sorted list of all plant names in the database."""
    return sorted(PLANT_BENEFITS.keys())


if __name__ == '__main__':
    print("Plants in database:")
    for name in get_all_plant_names():
        print(f"  - {name} ({PLANT_BENEFITS[name]['botanical_name']})")
