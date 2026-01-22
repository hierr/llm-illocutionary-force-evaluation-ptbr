import re
import secrets
from collections import Counter
from typing import Iterable, Optional, Protocol

from src.schema import IllocutionCategory, SpeechActItem
from src.prompting import format_prompt


class ModelProtocol(Protocol):
    """Minimal interface expected by the evaluation code."""

    def set_seed(self, seed: int) -> None: ...

    def reset(self) -> None: ...

    def generate(self, prompt: str) -> str: ...


_RESPONSE_PATTERN = re.compile(r"<resposta>(.*?)</resposta>", flags=re.IGNORECASE | re.DOTALL)
def parse_response(response: str) -> IllocutionCategory:
    """Extract the illocution category from a model response."""
    match = _RESPONSE_PATTERN.search(response)
    if not match:
        raise ValueError("Could not find <resposta>...</resposta> in response.")

    candidate = match.group(1).strip()
    try:
        return IllocutionCategory(candidate)
    except ValueError as exc:
        raise ValueError(f"Invalid illocution category: {candidate!r}") from exc


def majority_vote(categories: Iterable[Optional[IllocutionCategory]]) -> tuple[Optional[IllocutionCategory], int]:
    """Return the majority category and its count; ties yield (None, top_count)."""
    valid = [cat for cat in categories if cat is not None]
    if not valid:
        return None, 0

    counts = Counter(valid).most_common()
    top_count = counts[0][1]
    top_categories = [cat for cat, count in counts if count == top_count]

    if len(top_categories) > 1:
        return None, top_count

    return top_categories[0], top_count


def run_question_trials(
    model_name: str,
    model: ModelProtocol,
    question: SpeechActItem,
    prompt_template: str,
    n_repeats: int = 3,
) -> dict:
    """
    Ask the model the same question multiple times with different seeds and aggregate the result.
    """
    prompt = format_prompt(prompt_template, question)
    parsed_categories: list[Optional[IllocutionCategory]] = []
    raw_responses: list[str] = []
    seeds: list[int] = []

    for _ in range(n_repeats):
        seed = int.from_bytes(secrets.token_bytes(4), "little")
        seeds.append(seed)
        model.set_seed(seed)
        model.reset()

        raw_response = model.generate(prompt)
        raw_responses.append(raw_response)

        try:
            parsed = parse_response(raw_response)
        except ValueError:
            parsed = None
        parsed_categories.append(parsed)

    majority_category, majority_count = majority_vote(parsed_categories)
    correct = majority_category == question.illocution_category if majority_category else False

    return {
        "model_name": model_name,
        "question": {
            "locution": question.locution,
            "context": question.context,
            "illocution_category": question.illocution_category,
        },
        "n_repeats": n_repeats,
        "seeds": seeds,
        "raw_responses": raw_responses,
        "parsed_categories": parsed_categories,
        "majority_category": majority_category,
        "majority_count": majority_count,
        "target_category": question.illocution_category,
        "correct": correct,
    }
