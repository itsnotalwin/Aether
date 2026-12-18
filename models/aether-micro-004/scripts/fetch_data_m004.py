"""Fetch M004 natural-language corpus: new Gutenberg books + Simple Wikipedia.

Frozen before training (see PROTOCOL.md):
- Gutenberg additions (public domain): robinson-crusoe-521, frankenstein-84,
  the-scarlet-pimpernel-170, the-prince-1232, grimms-fairy-tales-2591 (train);
  wuthering-heights-768 (fresh validation); crime-and-punishment-2554
  (fresh test). M003's 12 train books are continued from the M003/M002 caches.
- Simple English Wikipedia (CC BY-SA 4.0): plaintext extracts for a curated
  title list, split by sha256(title) mod 10 (0=validation, 1=test, else
  train). Wiki split ids are frozen in data/manifest.json; validation/test
  articles never enter any training stream.
- Every stored body is asserted free of byte 0x00 (the condition-C
  end-of-answer delimiter shares the 256-byte vocabulary).

Usage (from repo root):
  py -3 models/aether-micro-004/scripts/fetch_data_m004.py [--wiki-only]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
M004_DIR = HERE.parent
SRC = M004_DIR / "src"
sys.path.insert(0, str(SRC))
import stream_data_m004 as sd  # noqa: E402

RAW_DIR = M004_DIR / "data" / "raw"
MANIFEST = M004_DIR / "data" / "manifest.json"
USER_AGENT = "AETHER-M004-research (public-domain/CC-BY-SA text fetch; repo owner contact via GitHub)"

NEW_GUTENBERG = (
    "robinson-crusoe-521", "frankenstein-84", "the-scarlet-pimpernel-170",
    "the-prince-1232", "grimms-fairy-tales-2591", "wuthering-heights-768",
    "crime-and-punishment-2554",
)

# Curated Simple English Wikipedia titles (stable, educational). Missing or
# stub articles are skipped and logged; the surviving set is frozen by hash.
WIKI_TITLES = [
    "Albert Einstein", "Isaac Newton", "Marie Curie", "Charles Darwin",
    "Galileo Galilei", "Leonardo da Vinci", "William Shakespeare",
    "Abraham Lincoln", "George Washington", "Nelson Mandela",
    "Mahatma Gandhi", "Winston Churchill", "Napoleon", "Julius Caesar",
    "Alexander the Great", "Cleopatra", "Joan of Arc", "Queen Victoria",
    "Thomas Edison", "Alexander Graham Bell", "Nikola Tesla",
    "Alan Turing", "Ada Lovelace", "Florence Nightingale",
    "World War I", "World War II", "American Civil War", "Roman Empire",
    "Ancient Egypt", "Middle Ages", "Renaissance", "Industrial Revolution",
    "Cold War", "French Revolution", "United States Declaration of Independence",
    "France", "Germany", "Italy", "Spain", "Portugal", "Poland", "Ukraine",
    "Russia", "United Kingdom", "Ireland", "Netherlands", "Belgium",
    "Sweden", "Norway", "Denmark", "Finland", "Greece", "Turkey", "Egypt",
    "Nigeria", "Kenya", "Ethiopia", "Morocco", "Algeria", "South Africa",
    "China", "Japan", "India", "Pakistan", "Bangladesh", "Thailand",
    "Vietnam", "Indonesia", "Philippines", "South Korea", "Mongolia",
    "Nepal", "Sri Lanka", "Iran", "Iraq", "Israel", "Jordan", "Lebanon",
    "Saudi Arabia", "Yemen", "Afghanistan", "Kazakhstan", "Uzbekistan",
    "Canada", "Mexico", "Brazil", "Argentina", "Chile", "Peru", "Colombia",
    "Venezuela", "Cuba", "Jamaica", "Australia", "New Zealand", "Fiji",
    "Papua New Guinea", "Sun", "Moon", "Earth", "Mars", "Venus", "Mercury",
    "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto", "Asteroid", "Comet",
    "Galaxy", "Milky Way", "Black hole", "Gravity", "Magnetism",
    "Electricity", "Atom", "Molecule", "Oxygen", "Hydrogen", "Carbon",
    "Nitrogen", "Iron", "Gold", "Silver", "Copper", "Water", "Fire",
    "Energy", "Light", "Sound", "Heat", "Photosynthesis", "Evolution",
    "DNA", "Cell (biology)", "Bacteria", "Virus", "Human body", "Brain",
    "Heart", "Blood", "Bone", "Muscle", "Skin", "Eye", "Ear",
    "Dog", "Cat", "Horse", "Cow", "Elephant", "Lion", "Tiger", "Bear",
    "Whale", "Shark", "Eagle", "Penguin", "Bee", "Ant", "Spider",
    "Tree", "Flower", "Grass", "Forest", "Ocean", "River", "Mountain",
    "Volcano", "Earthquake", "Rain", "Snow", "Wind", "Cloud", "Storm",
    "Desert", "Island", "Lake", "Glacier", "Weather", "Climate",
    "Africa", "Asia", "Europe", "North America", "South America",
    "Antarctica", "Oceania", "Sahara", "Amazon rainforest", "Himalayas",
    "Nile", "Danube", "Mississippi River", "Great Wall of China",
    "Eiffel Tower", "Statue of Liberty", "Pyramid", "Colosseum",
    "Stonehenge", "Machu Picchu", "Taj Mahal", "Sydney Opera House",
    "Mona Lisa", "The Starry Night", "Piano", "Guitar", "Violin",
    "Architecture", "Painting", "Sculpture", "Poetry", "Novel",
    "Theatre", "Film", "Photography", "Dance", "Music",
    "Football", "Basketball", "Baseball", "Tennis", "Olympic Games",
    "Cricket", "Rugby", "Golf", "Swimming", "Running", "Boxing",
    "Chess", "Bicycle", "Car", "Aeroplane", "Ship", "Train", "Submarine",
    "Computer", "Internet", "Telephone", "Television", "Radio",
    "Camera", "Clock", "Book", "Newspaper", "Library", "Museum",
    "School", "University", "Language", "English language", "Spanish language",
    "French language", "German language", "Latin", "Writing", "Alphabet",
    "Mathematics", "Addition", "Multiplication", "Geometry", "Algebra",
    "Calculus", "Probability", "Statistics", "Logic", "Philosophy",
    "Religion", "Christianity", "Islam", "Judaism", "Hinduism", "Buddhism",
    "Mythology", "Greek mythology", "Norse mythology", "Fairy tale",
    "Dragon", "Wizard", "Knight", "King", "Queen", "President",
    "Democracy", "Monarchy", "Republic", "Law", "Court", "Police",
    "Army", "Navy", "Money", "Bank", "Trade", "Market", "Agriculture",
    "Farming", "Wheat", "Rice", "Corn", "Potato", "Bread", "Cheese",
    "Coffee", "Tea", "Wine", "Cooking", "Recipe", "Vegetable", "Fruit",
    "Apple", "Banana", "Orange", "Lemon", "Grape", "Strawberry",
    "Medicine", "Doctor", "Nurse", "Hospital", "Disease", "Cancer",
    "Influenza", "Vaccination", "Surgery", "Vitamin",
    "House", "Room", "Door", "Window", "Table", "Chair", "Bed",
    "Clothing", "Dress", "Hat", "Shoe", "Glove",
    "Friendship", "Love", "Family", "Child", "Marriage",
    "Time", "Day", "Night", "Week", "Month", "Year", "Calendar",
    "Number", "Zero", "Hundred", "Million",
    "Color", "Red", "Blue", "Green", "Yellow", "Black", "White",
    "North", "South", "East", "West", "Left", "Right",
    "Introduction", "Science", "History", "Geography", "Biology",
    "Chemistry", "Physics", "Astronomy", "Geology", "Ecology",
    "Environment", "Pollution", "Recycling", "Renewable energy",
    "Solar energy", "Wind power", "Hydroelectricity",
    "How to boil an egg", "How to make tea",
]


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def wiki_split(title: str) -> str:
    h = int.from_bytes(hashlib.sha256(title.encode("utf-8")).digest()[:8], "big")
    r = h % 10
    if r == 0:
        return "validation"
    if r == 1:
        return "test"
    return "train"


def _get_bytes(url: str, timeout_s: float = 60.0, retries: int = 4) -> bytes:
    import urllib.error
    delay = 5.0
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 documented endpoints
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries:
                print(f"429 rate-limited; sleeping {delay}s and retrying")
                time.sleep(delay)
                delay *= 2
                continue
            raise


def fetch_gutenberg(records: list[dict]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for doc_id in NEW_GUTENBERG:
        meta = sd.GUTENBERG_SOURCES[doc_id]
        path = RAW_DIR / f"{doc_id}.txt"
        if not path.exists():
            raw = _get_bytes(meta["url"])
            if len(raw) < 10_000:
                raise RuntimeError(f"{doc_id}: suspiciously small download ({len(raw)} bytes)")
            path.write_bytes(raw)
            print(f"downloaded {doc_id}: {len(raw)} bytes")
            time.sleep(0.2)
        raw = path.read_bytes()
        body = sd.extract_gutenberg_body(raw)
        if b"\x00" in body:
            raise RuntimeError(f"{doc_id}: body contains 0x00 (EOA collision)")
        split = ("validation" if doc_id == "wuthering-heights-768"
                 else "test" if doc_id == "crime-and-punishment-2554" else "train")
        records.append({
            "doc_id": doc_id, "source": "project_gutenberg",
            "url": meta["url"], "split": split,
            "license": "Public domain (Project Gutenberg)",
            "raw_bytes": len(raw), "raw_sha256": sd.sha256_hex(raw),
            "body_bytes": len(body), "body_sha256": sd.sha256_hex(body),
            "cache_location": f"models/aether-micro-004/data/raw/{doc_id}.txt",
        })
        print(f"{doc_id} split={split} body={len(body)} sha={sd.sha256_hex(body)[:12]}")


def fetch_wiki(records: list[dict]) -> None:
    # Whole-article extracts allow exlimit=1 per request, so one title per
    # request (with 429 backoff in _get_bytes) and a short pacing sleep.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api = "https://simple.wikipedia.org/w/api.php"
    kept = 0
    skipped = 0
    for idx, title in enumerate(WIKI_TITLES):
        params = {
            "action": "query", "prop": "extracts", "explaintext": "1",
            "exlimit": "1", "redirects": "1", "format": "json",
            "formatversion": "2", "titles": title,
        }
        url = api + "?" + urllib.parse.urlencode(params)
        data = json.loads(_get_bytes(url).decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"wiki API error: {data['error']}")
        raw_pages = data.get("query", {}).get("pages", [])
        if isinstance(raw_pages, dict):
            raw_pages = list(raw_pages.values())
        page = raw_pages[0] if raw_pages else {}
        text = (page.get("extract") or "").strip()
        body = text.encode("utf-8")
        doc_id = f"wiki_{slug(title)}"
        split = wiki_split(title)
        if page.get("missing") or len(body) < 800:
            skipped += 1
            print(f"skip {title!r} (missing/short: {len(body)}B)")
            continue
        if b"\x00" in body:
            raise RuntimeError(f"{title}: plaintext contains 0x00 (EOA collision)")
        path = RAW_DIR / f"{doc_id}.txt"
        path.write_bytes(body)
        records.append({
            "doc_id": doc_id, "source": "simple_wikipedia",
            "title": page.get("title", title), "split": split,
            "license": "CC BY-SA 4.0 (Wikimedia contributors)",
            "api_url": api, "body_bytes": len(body),
            "body_sha256": sd.sha256_hex(body),
            "cache_location": f"models/aether-micro-004/data/raw/{doc_id}.txt",
        })
        kept += 1
        if kept % 25 == 0:
            print(f"wiki kept={kept} skipped={skipped} (at {title!r})")
        time.sleep(0.35)
    print(f"wiki kept={kept} skipped={skipped}")


def main() -> int:
    records: list[dict] = []
    fetch_gutenberg(records)
    if "--wiki-only" not in sys.argv:
        fetch_wiki(records)
    # Existing continued-train books: record bodies from caches (no download).
    for doc_id in sd.M004_TRAIN_GUTENBERG:
        if any(r["doc_id"] == doc_id for r in records):
            continue
        path = sd.resolve_document_path(doc_id, RAW_DIR)
        if not path.exists():
            print(f"WARNING missing continued doc {doc_id} at {path}")
            continue
        body = sd.extract_gutenberg_body(path.read_bytes())
        if b"\x00" in body:
            raise RuntimeError(f"{doc_id}: body contains 0x00 (EOA collision)")
        records.append({
            "doc_id": doc_id, "source": "project_gutenberg (prior cache)",
            "url": sd.GUTENBERG_SOURCES[doc_id]["url"], "split": "train",
            "license": "Public domain (Project Gutenberg)",
            "body_bytes": len(body), "body_sha256": sd.sha256_hex(body),
            "cache_location": sd.cache_location(doc_id, RAW_DIR),
        })
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "license_note": sd.LICENSE_NOTE,
        "wiki_license_note": sd.WIKI_LICENSE_NOTE,
        "wiki_split_rule": "sha256(title) mod 10: 0=validation, 1=test, else train (frozen pre-training)",
        "eoa_byte": 0,
        "documents": sorted(records, key=lambda r: (r["split"], r["doc_id"])),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    from collections import Counter
    counts = Counter(r["split"] for r in records)
    sizes = {s: sum(r["body_bytes"] for r in records if r["split"] == s) for s in counts}
    print("split article counts:", dict(counts))
    print("split body bytes:", sizes)
    print(f"manifest -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
