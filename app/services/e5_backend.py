"""Local-only CPU adapter for the multilingual-e5-small embedding model."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from app.services.embeddings import (
    EmbeddingBackend,
    EmbeddingError,
    EmbeddingTokenLimitError,
)


def _load_model(directory: str, **kwargs):
    """Import the optional dependency only when a model is actually needed."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(directory, **kwargs)


class E5Backend(EmbeddingBackend):
    """Reuse one lazy CPU model; inputs already contain their E5 prefixes.

    This adapter expects the standard E5 tokenizer and pooling configuration.
    No concurrent initialization guarantee is provided.
    """

    def __init__(self, model_directory: str | Path) -> None:
        message = "Model directory must be an existing local workspace directory."
        if not isinstance(model_directory, (str, Path)):
            raise ValueError(message)
        try:
            directory = Path(model_directory)
            workspace = Path(__file__).resolve().parents[2]
            if not directory.is_absolute():
                raise ValueError(message)
            directory = directory.resolve()
            if not directory.is_relative_to(workspace) or not directory.is_dir():
                raise ValueError(message)
        except (OSError, RuntimeError, ValueError):
            raise ValueError(message) from None
        self._directory = directory
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                model = _load_model(
                    str(self._directory),
                    device="cpu",
                    local_files_only=True,
                    trust_remote_code=False,
                )
                limit = getattr(model, "max_seq_length", None)
                tokenizer = getattr(model, "tokenizer", None)
                tokenizer_limit = getattr(tokenizer, "model_max_length", None)
                if (
                    type(limit) is not int
                    or limit != 512
                    or type(tokenizer_limit) is not int
                    or tokenizer_limit < 512
                    or not callable(tokenizer)
                    or model.get_sentence_embedding_dimension() != 384
                ):
                    raise EmbeddingError("Incompatible E5 model configuration.")
                # Suppress saved defaults as well as passing an explicit empty
                # prompt to encode. Never add or remove input prefixes here.
                model.default_prompt_name = None
            except (ImportError, OSError, RuntimeError, ValueError):
                raise EmbeddingError("Local E5 model loading failed.") from None
            self._model = model
        return self._model

    def count_tokens(self, text: str) -> int:
        """Count the model-input tokens, including special tokens, untruncated.

        Match Transformer.tokenize in Sentence Transformers 5.1.2: strip
        surrounding whitespace, then lowercase only if configured. This is
        model-input preprocessing; original TextChunk text stays unchanged.
        """
        if not isinstance(text, str):
            raise ValueError("Embedding input must be a string.")
        model = self._get_model()
        model_text = text.strip()
        if model[0].do_lower_case:
            model_text = model_text.lower()
        try:
            encoded = model.tokenizer(
                model_text, add_special_tokens=True, truncation=False, padding=False
            )
        except (OSError, RuntimeError, ValueError):
            raise EmbeddingError("E5 token counting failed.") from None
        ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else None
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(token) is not int or token < 0 for token in ids)
        ):
            raise EmbeddingError("E5 tokenizer returned invalid token IDs.")
        if len(ids) > 512:
            raise EmbeddingTokenLimitError(
              "Embedding input exceeds the 512-token limit."
              )
        return len(ids)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return built-in lists in input order, with no added model prompt.

        Sentence Transformers may truncate internally. Preflight counting and
        the validated 512-token configuration ensure accepted inputs fit.
        The concrete library version must preserve this tokenizer agreement.
        Component and unit-norm validation remains in EmbeddingService.
        """
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise ValueError("Embedding batch must be a sequence of strings.")
        batch = list(texts)
        if any(not isinstance(text, str) for text in batch):
            raise ValueError("Embedding batch must contain only strings.")
        if not batch:
            return []
        for text in batch:
            self.count_tokens(text)
        model = self._get_model()
        try:
            output = model.encode(
                batch,
                device="cpu",
                batch_size=8,
                normalize_embeddings=True,
                convert_to_numpy=True,
                convert_to_tensor=False,
                show_progress_bar=False,
                prompt="",
                prompt_name=None,
            )
            if getattr(output, "shape", None) != (len(batch), 384):
                raise EmbeddingError("E5 returned an invalid output shape.")
            if not callable(getattr(output, "tolist", None)):
                raise EmbeddingError("E5 returned an invalid output format.")
            vectors = output.tolist()
        except (OSError, RuntimeError, ValueError):
            raise EmbeddingError("E5 encoding failed.") from None
        if (
            type(vectors) is not list
            or len(vectors) != len(batch)
            or any(
                type(row) is not list
                or len(row) != 384
                or any(type(value) is not float for value in row)
                for row in vectors
            )
        ):
            raise EmbeddingError("E5 returned an invalid output format.")
        return vectors
