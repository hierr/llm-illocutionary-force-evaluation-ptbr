from pathlib import Path
from typing import Optional, cast

from huggingface_hub import snapshot_download
from llama_cpp import Llama
from llama_cpp.llama_types import (
    ChatCompletionRequestMessage,
    ChatCompletionRequestUserMessage,
    CreateChatCompletionResponse,
)
from loguru import logger

from src.schema import ModelConfig


def _ensure_local_model(repo_id: str, filename: str) -> Path:
    """
    Ensure the GGUF file exists locally; download if missing.
    Returns the resolved local path to the model file.
    """
    logger.info(f"Checking local model for {repo_id}:{filename}")
    local_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=[filename],
        local_files_only=False
    )
    model_path = Path(local_dir) / filename
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found after download attempt: {model_path}")
    logger.info(f"Using local model file: {model_path}")
    return model_path


class Llm:
    """Thin wrapper around llama_cpp to match the evaluation interface."""

    def __init__(
        self,
        model_config: ModelConfig,
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 128,
        model_path: Optional[Path] = None,
    ):
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

        resolved_path = model_path or _ensure_local_model(model_config.repo_id, model_config.filename)

        self.llm = Llama(
            model_path=str(resolved_path),
            verbose=False,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
        )

    def set_seed(self, seed: int) -> None:
        self.llm.set_seed(seed)

    def reset(self) -> None:
        self.llm.reset()

    def generate(self, prompt: str) -> str:
        user_message: ChatCompletionRequestUserMessage = {"role": "user", "content": prompt}
        messages: list[ChatCompletionRequestMessage] = [user_message]
        response = cast(
            CreateChatCompletionResponse,
            self.llm.create_chat_completion(
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                stream=False,
            ),
        )
        content = response["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("llama_cpp returned non-text chat content")
        return content
