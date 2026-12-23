"""
BIOSYRON — Wikipedia biological text collector.

Fetches full article text from Wikipedia for a curated list of biological
topics and saves each article as a plain text file. Builds a combined
corpus file for language model training.

Sources  : English Wikipedia (https://en.wikipedia.org)
License  : CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)
Attribution required when redistributing any derived content.

Output layout:
  data/raw/wikipedia/<Title>.txt       one file per article
  data/processed/biology_corpus.txt    all articles joined for training
  data/metadata/wikipedia_manifest.json  per-article metadata
"""

import os
import re
import json
import time
import requests
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR     = os.path.join(ROOT, "data", "raw", "wikipedia")
PROCESSED   = os.path.join(ROOT, "data", "processed", "biology_corpus.txt")
MANIFEST    = os.path.join(ROOT, "data", "metadata", "wikipedia_manifest.json")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(os.path.dirname(PROCESSED), exist_ok=True)
os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)

# ---------------------------------------------------------------------------
# Article list
# ---------------------------------------------------------------------------
# Curated biological topics aligned with BIOSYRON's research domains.
# Organised by domain so the corpus has natural thematic structure.

ARTICLES = [
    # --- Plant physiology ---
    "Photosynthesis",
    "Cellular respiration",
    "Transpiration",
    "Calvin cycle",
    "Chloroplast",
    "Chlorophyll",
    "Stomata",
    "Xylem",
    "Phloem",
    "Plant hormone",
    "Auxin",
    "Gibberellin",
    "Cytokinin",
    "Abscisic acid",

    # --- Plant anatomy ---
    "Plant cell",
    "Cell wall",
    "Root",
    "Plant stem",
    "Leaf",
    "Flower",
    "Fruit",
    "Seed",
    "Germination",
    "Pollen",
    "Pollination",
    "Seed dispersal",

    # --- Plant taxonomy and groups ---
    "Flowering plant",
    "Gymnosperm",
    "Fern",
    "Moss",
    "Liverwort",
    "Monocotyledon",
    "Eudicots",
    "Poaceae",
    "Fabaceae",
    "Asteraceae",
    "Rosaceae",
    "Orchidaceae",
    "Solanaceae",
    "Brassicaceae",
    "Lamiaceae",

    # --- Trees and forests ---
    "Tree",
    "Forest",
    "Tropical rainforest",
    "Temperate deciduous forest",
    "Boreal forest",
    "Canopy (biology)",
    "Deforestation",

    # --- Ecology ---
    "Ecosystem",
    "Food web",
    "Trophic level",
    "Primary production",
    "Biodiversity",
    "Ecological succession",
    "Keystone species",
    "Habitat",
    "Biome",
    "Symbiosis",
    "Mutualism",
    "Parasitism",
    "Commensalism",
    "Invasive species",
    "Conservation biology",

    # --- Soil and cycles ---
    "Soil",
    "Humus",
    "Decomposition",
    "Nitrogen cycle",
    "Carbon cycle",
    "Water cycle",
    "Mycorrhiza",
    "Earthworm",

    # --- Ecosystems ---
    "Grassland",
    "Wetland",
    "Coral reef",
    "Kelp forest",
    "Peatland",
    "Mangrove",
    "Desert",

    # --- Evolution and taxonomy ---
    "Evolution",
    "Natural selection",
    "Adaptation",
    "Speciation",
    "Coevolution",
    "Taxonomy (biology)",
    "Binomial nomenclature",
    "Plant evolution",

    # --- Animal biology (for ecosystem context) ---
    "Herbivore",
    "Carnivore",
    "Omnivore",
    "Pollinator",
    "Bee",
    "Butterfly",

    # --- Fungi and microorganisms ---
    "Fungus",
    "Lichen",
    "Bacteria",
    "Archaea",

    # --- Broader biology ---
    "Cell (biology)",
    "DNA",
    "Gene",
    "Protein",
    "Metabolism",
    "Biodiversity loss",
    "Climate change",
    "Endangered species",

    # --- Agriculture fundamentals ---
    "Agriculture",
    "Sustainable agriculture",
    "Organic farming",
    "Precision agriculture",
    "Agroforestry",
    "Crop rotation",
    "Intercropping",
    "Greenhouse",
    "Irrigation",
    "Drip irrigation",
    "Soil fertility",
    "Fertilizer",
    "Nitrogen fixation",
    "Compost",
    "Green Revolution",
    "Food security",

    # --- Major crop plants ---
    "Wheat",
    "Rice",
    "Maize",
    "Potato",
    "Soybean",
    "Sugarcane",
    "Cotton",
    "Tomato",
    "Cassava",
    "Barley",
    "Sorghum",
    "Sunflower",

    # --- Plant diseases ---
    "Plant pathology",
    "Plant disease resistance",
    "Blight",
    "Powdery mildew",
    "Root rot",
    "Pucciniales",
    "Bacterial wilt",
    "Mosaic virus",
    "Downy mildew",

    # --- Crop pests ---
    "Aphid",
    "Locust",
    "Whitefly",
    "Spider mite",
    "Thrips",
    "Nematode",
    "Pest (organism)",

    # --- Plant breeding and biotechnology ---
    "Plant breeding",
    "Hybrid (biology)",
    "Genetically modified organism",
    "Seed bank",
    "Vegetative reproduction",

    # --- Water and climate stress ---
    "Drought",
    "Soil salinity",
    "Flood",
    "Abiotic stress",
    "Water-use efficiency",

    # -----------------------------------------------------------------------
    # VEGETABLE FOCUS — essential data for a vegetable growing AI
    # -----------------------------------------------------------------------

    # --- Common vegetables ---
    "Vegetable",
    "Carrot",
    "Onion",
    "Garlic",
    "Lettuce",
    "Spinach",
    "Cabbage",
    "Broccoli",
    "Cauliflower",
    "Kale",
    "Green bean",
    "Pea",
    "Cucumber",
    "Zucchini",
    "Eggplant",
    "Bell pepper",
    "Chili pepper",
    "Radish",
    "Beetroot",
    "Celery",
    "Leek",
    "Sweet potato",
    "Pumpkin",
    "Turnip",
    "Asparagus",

    # --- Weather and growing conditions ---
    "Hardiness zone",
    "Growing season",
    "Frost",
    "Growing degree day",
    "Microclimate",
    "Vernalization",
    "Soil temperature",
    "Relative humidity",
    "Sunlight",

    # --- Soil chemistry and amendments ---
    "Soil pH",
    "Potassium in biology",
    "Phosphorus",
    "Nitrogen",
    "Calcium in biology",
    "Magnesium in biology",
    "Raised-bed gardening",
    "Mulch",
    "Peat",
    "Perlite",
    "Vermiculite",
    "Biochar",

    # --- Vegetable diseases ---
    "Phytophthora infestans",
    "Fusarium wilt",
    "Verticillium wilt",
    "Clubroot",
    "Anthracnose",
    "Damping off",
    "Botrytis cinerea",
    "Alternaria",
    "Cercospora",
    "Septoria",

    # --- Pest control and remedies ---
    "Integrated pest management",
    "Biological pest control",
    "Companion planting",
    "Neem oil",
    "Pyrethrin",
    "Diatomaceous earth",
    "Slug",
    "Cutworm",
    "Flea beetle",
    "Cabbage looper",
    "Fungus gnat",

    # --- Chemicals and treatments ---
    "Fungicide",
    "Herbicide",
    "Insecticide",
    "Bordeaux mixture",
    "Copper fungicide",
    "Organic pesticide",
    "Pesticide resistance",

    # --- Growing techniques ---
    "Vegetable garden",
    "Container garden",
    "Hydroponics",
    "Aquaponics",
    "Succession planting",
    "Crop yield",
    "Thinning",
    "Pruning",
    "Plant propagation",
    "Cold frame",

    # -----------------------------------------------------------------------
    # PLANT HYBRIDIZATION AND NEW PLANT CREATION
    # -----------------------------------------------------------------------

    # --- Genetics and breeding ---
    "Plant genetics",
    "Hybridization (biology)",
    "F1 hybrid",
    "Polyploidy",
    "Allopolyploidy",
    "Mutation breeding",
    "Marker-assisted selection",
    "Quantitative genetics",
    "Phenotype",
    "Genotype",

    # --- Grafting and fusion ---
    "Grafting",
    "Graft chimera",
    "Rootstock",
    "Budding",
    "Plant tissue culture",
    "Protoplast fusion",
    "Protoplast",
    "Micropropagation",

    # --- Plant biotechnology ---
    "Plant biotechnology",
    "CRISPR",
    "Transgenic plants",
    "Genetic engineering",
    "Gene editing",
    "Somaclonal variation",
    "Synthetic biology",
    "Bioprospecting",

    # -----------------------------------------------------------------------
    # MEDICINAL PLANTS AND HUMAN HEALTH
    # -----------------------------------------------------------------------

    # --- Foundations ---
    "Medicinal plants",
    "Herbalism",
    "Phytotherapy",
    "Ethnobotany",
    "Pharmacognosy",
    "Traditional medicine",
    "Ayurveda",
    "Traditional Chinese medicine",
    "Folk medicine",

    # --- Specific medicinal plants ---
    "Aloe vera",
    "Turmeric",
    "Ginger",
    "Lavender",
    "Chamomile",
    "Echinacea",
    "Valerian (herb)",
    "St John's wort",
    "Peppermint",
    "Rosemary",
    "Thyme",
    "Sage",
    "Moringa oleifera",
    "Ashwagandha",
    "Neem",
    "Ginseng",
    "Garlic#Health effects",
    "Licorice",
    "Calendula",
    "Elderberry",

    # --- Plant compounds ---
    "Phytochemistry",
    "Alkaloid",
    "Flavonoid",
    "Terpene",
    "Essential oil",
    "Polyphenol",
    "Antioxidant",
    "Glucosinolate",
    "Saponin",
    "Tannin",
    "Carotenoid",
    "Phytoestrogen",
    "Resveratrol",
    "Curcumin",
    "Plant secondary metabolism",

    # --- Drug discovery from plants ---
    "Aspirin",
    "Quinine",
    "Morphine",
    "Paclitaxel",
    "Artemisinin",
    "Atropine",
    "Caffeine",
    "Colchicine",
    "Vincristine",

    # -----------------------------------------------------------------------
    # FRUIT PLANTS
    # -----------------------------------------------------------------------

    "Apple",
    "Citrus",
    "Strawberry",
    "Grape",
    "Banana",
    "Mango",
    "Avocado",
    "Blueberry",
    "Tomato",
    "Watermelon",
    "Peach",
    "Cherry",
    "Lemon",
    "Orange (fruit)",
    "Pineapple",

    # -----------------------------------------------------------------------
    # HERBS AND SPICES
    # -----------------------------------------------------------------------

    "Herb",
    "Spice",
    "Basil",
    "Oregano",
    "Coriander",
    "Parsley",
    "Dill",
    "Fennel",
    "Mint",
    "Lemon balm",
    "Hyssop",
    "Borage",

    # -----------------------------------------------------------------------
    # FUNCTIONAL FOOD AND NUTRITION
    # -----------------------------------------------------------------------

    "Functional food",
    "Nutraceutical",
    "Phytonutrient",
    "Dietary supplement",
    "Superfood",
    "Plant-based diet",
    "Vegetarianism",

    # -----------------------------------------------------------------------
    # PLANT CONSERVATION AND DIVERSITY
    # -----------------------------------------------------------------------

    "Wild plant",
    "Heirloom plant",
    "Landrace",
    "Crop diversity",
    "Agrobiodiversity",
    "Ex situ conservation",
    "In situ conservation",
    "Extinction",
]

# ---------------------------------------------------------------------------
# Wikipedia API
# ---------------------------------------------------------------------------

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": (
        "BIOSYRON/0.1 (open-source biological AI research; "
        "https://github.com/Ranzim/BIOSYRON)"
    )
}
DELAY = 0.5   # seconds between requests — polite rate limiting


def fetch_article(title: str) -> tuple[str | None, str | None]:
    """Return (resolved_title, plain_text) or (None, None) on failure."""
    params = {
        "action":      "query",
        "prop":        "extracts",
        "explaintext": True,
        "titles":      title,
        "format":      "json",
        "redirects":   True,
    }
    try:
        r = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"  [network error] {title}: {e}")
        return None, None

    pages = r.json().get("query", {}).get("pages", {})
    page  = next(iter(pages.values()))

    if page.get("missing") is not None or "extract" not in page:
        return None, None

    return page["title"], page["extract"]


def clean_text(text: str) -> str:
    """Remove Wikipedia section-header markers and normalise whitespace."""
    # Remove === Section === style headers left by explaintext
    text = re.sub(r"={2,}[^=\n]+={2,}", "", text)
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Collection loop
# ---------------------------------------------------------------------------

manifest    = []
corpus_docs = []

total  = len(ARTICLES)
done   = 0
failed = []

print(f"Collecting {total} Wikipedia articles into {RAW_DIR}\n")

for i, title in enumerate(ARTICLES, 1):
    safe_name = title.replace("/", "_").replace(" ", "_")
    out_path  = os.path.join(RAW_DIR, f"{safe_name}.txt")

    # Skip articles already on disk (makes the script resumable)
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = f.read()
        corpus_docs.append(existing)
        manifest.append({
            "title":    title,
            "file":     out_path,
            "chars":    len(existing),
            "source":   f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
            "license":  "CC BY-SA 4.0",
            "fetched":  "cached",
        })
        print(f"[{i:>3}/{total}] skip   {title}")
        done += 1
        continue

    resolved, text = fetch_article(title)

    if text is None:
        print(f"[{i:>3}/{total}] FAILED {title}")
        failed.append(title)
        time.sleep(DELAY)
        continue

    text = clean_text(text)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    corpus_docs.append(text)
    manifest.append({
        "title":   resolved,
        "file":    out_path,
        "chars":   len(text),
        "source":  f"https://en.wikipedia.org/wiki/{resolved.replace(' ', '_')}",
        "license": "CC BY-SA 4.0",
        "fetched": datetime.now(timezone.utc).isoformat(),
    })

    print(f"[{i:>3}/{total}] ok     {resolved}  ({len(text):,} chars)")
    done += 1
    time.sleep(DELAY)

# ---------------------------------------------------------------------------
# Save combined corpus
# ---------------------------------------------------------------------------

corpus = "\n\n".join(corpus_docs)
with open(PROCESSED, "w", encoding="utf-8") as f:
    f.write(corpus)

# ---------------------------------------------------------------------------
# Save manifest
# ---------------------------------------------------------------------------

meta = {
    "created":       datetime.now(timezone.utc).isoformat(),
    "source":        "English Wikipedia",
    "license":       "CC BY-SA 4.0",
    "attribution":   "Wikipedia contributors, via Wikimedia Foundation",
    "total_articles": done,
    "failed_articles": failed,
    "total_chars":   len(corpus),
    "total_mb":      round(len(corpus.encode("utf-8")) / 1_000_000, 2),
    "articles":      manifest,
}
with open(MANIFEST, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

print(f"\n{'─'*50}")
print(f"Articles collected : {done}/{total}")
if failed:
    print(f"Failed             : {len(failed)}  →  {failed}")
print(f"Total characters   : {len(corpus):,}")
print(f"Total size         : {len(corpus.encode('utf-8')) / 1_000_000:.2f} MB")
print(f"Corpus saved to    : {PROCESSED}")
print(f"Manifest saved to  : {MANIFEST}")
print(f"{'─'*50}")
print("License: CC BY-SA 4.0 — attribution required for redistribution.")
