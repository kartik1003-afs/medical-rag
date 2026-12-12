import os
import logging
from typing import Any, Optional, Tuple
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception

logger = logging.getLogger("medical_research_llm")

DEFAULT_MODEL_CHAIN = [
    "models/gemini-3-flash-preview",
    "models/gemini-2.5-flash",
    "models/gemini-3.1-flash-lite-preview",
]


def resolve_gemini_key(gemini_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from explicit argument or environment."""
    key = gemini_key if (gemini_key and str(gemini_key).strip()) else os.getenv("GEMINI_API_KEY", "")
    return str(key).strip()


def extract_text_from_response(response: Any) -> str:
    """Safely extract plain text from a LangChain AIMessage or raw content payload.

    Handles str, list of content blocks (e.g. [{'type': 'text', 'text': '...'}]),
    and None without raising AttributeError.
    """
    content = getattr(response, "content", response)
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
            else:
                text_attr = getattr(item, "text", None)
                if isinstance(text_attr, str) and text_attr.strip():
                    parts.append(text_attr)
        return "\n".join(parts).strip()
    return str(content).strip()


def extract_usage_from_response(response: Any) -> dict:
    """Extract normalized token usage metrics from a LangChain AIMessage."""
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict):
        resp_meta = getattr(response, "response_metadata", None) or {}
        usage = resp_meta.get("usage_metadata") or resp_meta.get("token_usage") or {}

    prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _is_model_unavailable_error(exc: BaseException) -> bool:
    msg = str(exc).upper()
    return "NOT_FOUND" in msg or "404" in msg or "NO LONGER AVAILABLE" in msg


def _is_retryable_llm_error(exc: BaseException) -> bool:
    if isinstance(exc, ValueError):
        return False
    if _is_model_unavailable_error(exc):
        return False
    msg = str(exc).upper()
    if "API_KEY_INVALID" in msg or "INVALID_ARGUMENT" in msg or "401" in msg or "403" in msg:
        return False
    return True


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception(_is_retryable_llm_error),
    reraise=True,
)
def _invoke_with_retry(llm: ChatGoogleGenerativeAI, prompt: str) -> Any:
    return llm.invoke(prompt)


def invoke_gemini(
    prompt: str,
    gemini_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    timeout: int = 60,
) -> Tuple[str, dict]:
    """Invoke Gemini LLM with retry logic, model fallback, and safe content/usage extraction."""
    key = resolve_gemini_key(gemini_key)
    if not key:
        raise ValueError("Missing Gemini API key.")

    preferred = model or os.getenv("GEMINI_MODEL", "").strip()
    candidates = ([preferred] if preferred else []) + [m for m in DEFAULT_MODEL_CHAIN if m != preferred]

    last_err: Optional[Exception] = None
    for candidate_model in candidates:
        try:
            llm = ChatGoogleGenerativeAI(
                model=candidate_model,
                temperature=temperature,
                google_api_key=key,
                timeout=timeout,
                max_retries=1,
            )
            response = _invoke_with_retry(llm, prompt)
            text = extract_text_from_response(response)
            usage = extract_usage_from_response(response)
            return text, usage
        except Exception as e:
            last_err = e
            if _is_model_unavailable_error(e):
                logger.warning(f"Model {candidate_model} unavailable ({e}); trying next fallback model.")
                continue
            raise

    if last_err is not None:
        raise last_err
    raise RuntimeError("No Gemini model candidates available.")


def merge_token_usage(base: Optional[dict], addition: Optional[dict]) -> dict:
    """Accumulate token usage dictionaries across pipeline stages."""
    b = base or {}
    a = addition or {}
    return {
        "prompt_tokens": int(b.get("prompt_tokens", 0)) + int(a.get("prompt_tokens", 0)),
        "completion_tokens": int(b.get("completion_tokens", 0)) + int(a.get("completion_tokens", 0)),
        "total_tokens": int(b.get("total_tokens", 0)) + int(a.get("total_tokens", 0)),
    }
