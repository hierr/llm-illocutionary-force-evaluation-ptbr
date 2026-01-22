from pathlib import Path

import json
from typing import Dict

from src.schema import SpeechActItem, IllocutionCategory


def load_prompt(path: str | Path) -> str:
    """Read a prompt template from disk."""
    return Path(path).read_text(encoding="utf-8")


def format_prompt(template: str, item: SpeechActItem) -> str:
    """Fill the prompt template with the example data."""
    return template.format(frase=item.locution, situacao=item.context)


def load_definitions(path: str | Path) -> Dict[str, str]:
    """Load category definitions from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fill_definitions(prompt_template: str, definitions: Dict[str, str]) -> str:
    """Inject category definitions into the prompt template at the ###DEFINICOES### marker."""
    ordered = []
    for cat in [c.value for c in IllocutionCategory]:
        if cat in definitions:
            ordered.append(f"- {cat}: {definitions[cat]}")
    defs_text = "\n".join(ordered)
    return prompt_template.replace("###DEFINICOES###", defs_text)
