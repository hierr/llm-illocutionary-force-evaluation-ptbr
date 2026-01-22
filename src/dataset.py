import json
from pathlib import Path
from typing import List

from src.schema import IllocutionCategory, SpeechActItem


def load_dataset(path: str | Path) -> List[SpeechActItem]:
    """Load a JSONL dataset into SpeechActItem objects."""
    dataset_path = Path(path)
    items: List[SpeechActItem] = []

    with dataset_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():  # skip empty lines
                continue
            record = json.loads(line)
            try:
                category = IllocutionCategory(record["illocution_category"])  # validate category
            except KeyError as exc:
                raise KeyError("Missing 'illocution_category' key in dataset line") from exc
            item = SpeechActItem(
                locution=record["locution"],
                context=record["context"],
                illocution_category=category,
            )
            items.append(item)

    return items
