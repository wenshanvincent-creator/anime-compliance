from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

GENERIC_TAGS = {
    "1girl",
    "1boy",
    "solo",
    "multiple_girls",
    "highres",
    "absurdres",
    "commentary",
    "commentary_request",
    "translated",
    "bad_id",
    "bad_pixiv_id",
    "photoshop_(medium)",
    "simple_background",
    "white_background",
    "transparent_background",
    "looking_at_viewer",
    "smile",
    "blush",
    "open_mouth",
    "closed_mouth",
    "standing",
    "sitting",
    "upper_body",
    "cowboy_shot",
    "full_body",
    "indoors",
    "outdoors",
    "bad_anatomy",
    "bad_hands",
    "monochrome",
    "greyscale",
    "comic",
    "english_commentary",
    "chinese_commentary",
    "official_art",
    "scan",
    "third-party_edit",
    "sample",
    "watermark",
    "letterboxed",
    "patreon_logo",
    "variant_set",
}

ATTRIBUTE_GROUPS: dict[str, list[str]] = {
    "hair_color": [
        "blonde hair",
        "green hair",
        "silver hair",
        "blue hair",
        "black hair",
        "brown hair",
        "pink hair",
        "purple hair",
        "red hair",
        "white hair",
        "grey hair",
        "aqua hair",
        "light blue hair",
        "light green hair",
        "light brown hair",
        "dark blue hair",
    ],
    "hair_length": [
        "short hair",
        "long hair",
        "very long hair",
        "medium hair",
        "hair bun",
        "twintails",
        "ponytail",
        "braid",
        "single braid",
        "twin braids",
        "double bun",
    ],
    "eye_color": [
        "red eyes",
        "blue eyes",
        "green eyes",
        "brown eyes",
        "purple eyes",
        "yellow eyes",
        "pink eyes",
        "grey eyes",
        "aqua eyes",
    ],
}


def tokenize_tags(raw: str) -> list[str]:
    return [t.strip() for t in raw.split() if t.strip()]


def read_character_tag_corpus(characters_dir: Path, metadata_filename: str) -> dict[str, Counter[str]]:
    corpus: dict[str, Counter[str]] = {}
    for character_dir in sorted(p for p in characters_dir.iterdir() if p.is_dir()):
        counter: Counter[str] = Counter()
        metadata_path = character_dir / metadata_filename
        if not metadata_path.exists():
            continue
        for line in metadata_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tags = tokenize_tags(str(row.get("tags", "")))
            for tag in tags:
                if tag in GENERIC_TAGS:
                    continue
                if tag == character_dir.name:
                    continue
                counter[tag] += 1
        corpus[character_dir.name] = counter
    return corpus


def build_character_profiles(
    characters_dir: Path,
    metadata_filename: str = "metadata.jsonl",
    top_k: int = 15,
) -> dict[str, Any]:
    corpus = read_character_tag_corpus(characters_dir, metadata_filename)
    global_counter: Counter[str] = Counter()
    for counter in corpus.values():
        global_counter.update(counter)

    profiles: dict[str, Any] = {}
    for character_name, counter in corpus.items():
        scored_tags: list[tuple[str, float]] = []
        for tag, count in counter.items():
            other = global_counter[tag] - count
            distinctiveness = count / (other + 5.0)
            scored_tags.append((tag, distinctiveness * math.log1p(count)))

        scored_tags.sort(key=lambda x: x[1], reverse=True)
        distinctive = [tag for tag, _ in scored_tags[:top_k]]

        attribute_tags: dict[str, str] = {}
        for group, candidates in ATTRIBUTE_GROUPS.items():
            best_tag = None
            best_count = 0
            for tag in candidates:
                c = counter.get(tag, 0)
                if c > best_count:
                    best_count = c
                    best_tag = tag
            if best_tag:
                attribute_tags[group] = best_tag

        display_name = character_name.replace("_", " ")
        tag_prompt = f"anime illustration of {display_name}, " + ", ".join(distinctive[:12])

        profiles[character_name] = {
            "display_name": display_name,
            "distinctive_tags": distinctive,
            "attribute_tags": attribute_tags,
            "tag_prompt": tag_prompt,
            "sample_count": int(sum(counter.values())),
        }

    return profiles


def save_profiles(profiles: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")


def load_profiles(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def attribute_consistency(profile: dict[str, Any], detected: dict[str, str]) -> float:
    expected = profile.get("attribute_tags", {})
    if not expected or not detected:
        return 0.5

    hits = 0
    total = 0
    for group, expected_tag in expected.items():
        if group not in detected:
            continue
        total += 1
        if fuzzy_attribute_match(expected_tag, detected[group]):
            hits += 1
    if total == 0:
        return 0.5
    return hits / total


def fuzzy_attribute_match(expected: str, detected: str) -> bool:
    if expected == detected:
        return True

    def tokens(tag: str) -> set[str]:
        return set(tag.replace("_", " ").split())

    exp_t = tokens(expected)
    det_t = tokens(detected)
    if exp_t & det_t:
        return True

    color_words = {
        "green",
        "blonde",
        "silver",
        "blue",
        "black",
        "brown",
        "pink",
        "purple",
        "red",
        "white",
        "grey",
        "aqua",
    }
    exp_colors = exp_t & color_words
    det_colors = det_t & color_words
    if exp_colors and det_colors and (exp_colors & det_colors):
        return True

    braid_words = {"braid", "braids"}
    if (exp_t & braid_words) and (det_t & braid_words):
        return True

    return False
