import os
import logging
from functools import lru_cache
from typing import List, Optional
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings

logger = logging.getLogger("medical_research_embeddings")

MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def _get_local_embeddings() -> HuggingFaceEmbeddings:
    """Return a process-cached local HuggingFaceEmbeddings instance."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class ResilientEmbeddings(Embeddings):
    """Embeddings wrapper that falls back to local CPU model if remote HF endpoint fails."""

    def __init__(self, remote: HuggingFaceEndpointEmbeddings):
        self._remote = remote
        self._remote_failed = False

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not self._remote_failed:
            try:
                return self._remote.embed_documents(texts)
            except Exception as e:
                logger.warning(f"Remote HuggingFaceEndpoint embed_documents failed ({e}); switching to local embeddings.")
                self._remote_failed = True
        return _get_local_embeddings().embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        if not self._remote_failed:
            try:
                return self._remote.embed_query(text)
            except Exception as e:
                logger.warning(f"Remote HuggingFaceEndpoint embed_query failed ({e}); switching to local embeddings.")
                self._remote_failed = True
        return _get_local_embeddings().embed_query(text)


def get_embedding_model(hf_token: Optional[str] = None) -> Embeddings:
    """Return the Hugging Face embedding model.

    Uses local cached HuggingFaceEmbeddings ('BAAI/bge-small-en-v1.5') by default,
    or wraps HuggingFaceEndpointEmbeddings with automatic local fallback if a token is provided.
    """
    token = (hf_token if hf_token is not None else os.getenv("HUGGINGFACEHUB_API_TOKEN", "")).strip()

    if token:
        try:
            remote = HuggingFaceEndpointEmbeddings(
                model=MODEL_NAME,
                huggingfacehub_api_token=token,
            )
            return ResilientEmbeddings(remote)
        except Exception as e:
            logger.warning(f"Remote HuggingFaceEndpoint initialization failed ({e}), falling back to local HuggingFaceEmbeddings.")

    return _get_local_embeddings()
