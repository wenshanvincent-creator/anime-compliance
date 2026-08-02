from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from src.dataset import load_image
from src.preprocess import letterbox_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_HARD_PAIRS = [
    ("kirisame_marisa", "alice_margatroid"),
    ("hatsune_miku", "kochiya_sanae"),
    ("konpaku_youmu", "kochiya_sanae"),
    ("alice_margatroid", "flandre_scarlet"),
    ("alice_margatroid", "izayoi_sakuya"),
    ("alice_margatroid", "artoria_pendragon_(fate)"),
    ("konpaku_youmu", "artoria_pendragon_(fate)"),
    ("konpaku_youmu", "izayoi_sakuya"),
    ("remilia_scarlet", "hatsune_miku"),
    ("remilia_scarlet", "kirisame_marisa"),
    ("remilia_scarlet", "flandre_scarlet"),
    ("kochiya_sanae", "alice_margatroid"),
]


@dataclass
class TrainSample:
    image_path: Path
    character_id: int
    character_name: str
    tags: str
    split: str


def read_manifest(manifest_path: Path) -> list[TrainSample]:
    rows: list[TrainSample] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                TrainSample(
                    image_path=Path(row["image_path"]),
                    character_id=int(row["character_id"]),
                    character_name=row["character_name"],
                    tags=row.get("tags", ""),
                    split=row["split"],
                )
            )
    return rows


def tags_to_prompt(character_name: str, tags: str, max_tags: int = 24) -> str:
    parts = [t for t in tags.split() if t and t != character_name]
    picked = parts[:max_tags]
    display = character_name.replace("_", " ")
    if not picked:
        return f"anime illustration of {display}"
    return f"anime illustration of {display}, " + ", ".join(picked)


def load_hard_pairs(config_path: Path | None = None) -> list[tuple[str, str]]:
    path = config_path or PROJECT_ROOT / "eval" / "hard_pairs.json"
    if not path.exists():
        return list(DEFAULT_HARD_PAIRS)
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = data.get("pairs", [])
    out: list[tuple[str, str]] = []
    for item in pairs:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            out.append((str(item[0]), str(item[1])))
    return out or list(DEFAULT_HARD_PAIRS)


class CharacterFinetuneDataset(Dataset):
    def __init__(
        self,
        samples: list[TrainSample],
        preprocess,
        tokenizer,
        augment: bool = False,
    ):
        self.samples = samples
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.augment = augment
        self.by_character: dict[int, list[int]] = {}
        for idx, sample in enumerate(samples):
            self.by_character.setdefault(sample.character_id, []).append(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = load_image(sample.image_path)
        if self.augment:
            image = letterbox_image(image)
        else:
            image = letterbox_image(image)
        image_tensor = self.preprocess(image)
        text = tags_to_prompt(sample.character_name, sample.tags)
        text_tokens = self.tokenizer([text])[0]
        return {
            "image": image_tensor,
            "text_tokens": text_tokens,
            "label": sample.character_id,
            "character_name": sample.character_name,
        }


def make_hard_pair_batch_indices(
    dataset: CharacterFinetuneDataset,
    batch_size: int,
    hard_pairs: list[tuple[str, str]] | None = None,
) -> list[int]:
    """Mix random samples with hard-pair characters in the same batch."""
    pairs = hard_pairs or DEFAULT_HARD_PAIRS
    indices = random.sample(range(len(dataset)), min(batch_size // 2, len(dataset)))
    name_to_id = {}
    for idx, sample in enumerate(dataset.samples):
        name_to_id[sample.character_name] = sample.character_id

    for a, b in pairs:
        if a in name_to_id and b in name_to_id:
            pool_a = dataset.by_character.get(name_to_id[a], [])
            pool_b = dataset.by_character.get(name_to_id[b], [])
            if pool_a:
                indices.append(random.choice(pool_a))
            if pool_b and len(indices) < batch_size:
                indices.append(random.choice(pool_b))

    while len(indices) < batch_size:
        indices.append(random.randrange(len(dataset)))
    random.shuffle(indices)
    return indices[:batch_size]


class HardPairBatchSampler(Sampler[list[int]]):
    """Each batch contains at least one sample from each side of hard pairs."""

    def __init__(
        self,
        dataset: CharacterFinetuneDataset,
        batch_size: int,
        hard_pairs: list[tuple[str, str]] | None = None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.hard_pairs = hard_pairs or DEFAULT_HARD_PAIRS
        self.num_batches = max(1, len(dataset) // batch_size)

    def __iter__(self):
        for _ in range(self.num_batches):
            yield make_hard_pair_batch_indices(self.dataset, self.batch_size, self.hard_pairs)

    def __len__(self) -> int:
        return self.num_batches
