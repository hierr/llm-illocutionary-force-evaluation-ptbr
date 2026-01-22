from dataclasses import dataclass
from enum import Enum
from typing import Dict


class IllocutionCategory(str, Enum):
    """Searle's categories of illocutionary acts."""

    REPRESENTATIVO = "REPRESENTATIVO"
    DIRETIVO = "DIRETIVO"
    COMISSIVO = "COMISSIVO"
    EXPRESSIVO = "EXPRESSIVO"
    DECLARATIVO = "DECLARATIVO"


@dataclass
class SpeechActItem:
    """A single speech act instance with its gold label illocutionary category."""

    locution: str
    context: str
    illocution_category: IllocutionCategory


@dataclass
class ModelConfig:
    """Configuration required to load a GGUF model from Hugging Face."""

    repo_id: str
    filename: str
    meta: Dict[str, str]
