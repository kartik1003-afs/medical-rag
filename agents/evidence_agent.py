import logging
import re
from typing import List, Optional, Tuple
from agents.llm_utils import invoke_gemini

logger = logging.getLogger("medical_research_evidence")

VALID_STUDY_TYPES = [
    "Randomized Clinical Trial",
    "Meta Analysis",
    "Cohort Study",
    "Case Study",
    "Review",
    "Other",
]


def _normalize_study_type(raw: str) -> str:
    """Map raw classification token to a canonical study type."""
    cleaned = re.sub(r"^\s*\d+[\.\):\-]\s*", "", raw or "").strip().lower()
    for canonical in VALID_STUDY_TYPES:
        if canonical.lower() in cleaned:
            return canonical
    # Handle common hyphenated/plural variations
    if "meta-analysis" in cleaned or "meta analysis" in cleaned:
        return "Meta Analysis"
    if "randomized" in cleaned or "rct" in cleaned:
        return "Randomized Clinical Trial"
    if "cohort" in cleaned:
        return "Cohort Study"
    if "case" in cleaned:
        return "Case Study"
    if "review" in cleaned:
        return "Review"
    return "Other"


def classify_study_types_with_usage(
    papers: List[dict], gemini_key: Optional[str] = None
) -> Tuple[List[dict], dict]:
    """Classify the study type of given research papers using Gemini and return (papers, token_usage)."""
    zero_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not papers:
        return papers, zero_usage

    context_lines = []
    for idx, p in enumerate(papers):
        title = p.get("title") or "N/A"
        # Use concise raw_abstract if available so full-text bodies do not blow up the prompt
        abstract = (p.get("raw_abstract") or p.get("abstract") or "N/A")[:1500]
        context_lines.append(f"Index {idx} | Title: {title} | Abstract: {abstract}")
    context = "\n\n".join(context_lines)

    prompt = (
        "You are an Evidence Ranking Agent. Classify each of the following research papers into one of these exact study types:\n"
        "- Randomized Clinical Trial\n"
        "- Meta Analysis\n"
        "- Cohort Study\n"
        "- Case Study\n"
        "- Review\n"
        "- Other\n\n"
        "Output ONLY a comma-separated list of classifications correlating to the Index of each paper.\n"
        "Example output for 3 papers: Randomized Clinical Trial, Cohort Study, Other\n\n"
        f"Papers:\n{context}\n\n"
        "Classifications:"
    )

    try:
        res_text, usage = invoke_gemini(prompt, gemini_key=gemini_key, timeout=60)
        # Strip optional leading label if model repeats it
        res_clean = re.sub(r"^classifications\s*:\s*", "", res_text, flags=re.IGNORECASE).strip()
        # Split on commas or newlines
        raw_types = [t.strip() for t in re.split(r"[,\n]+", res_clean) if t.strip()]

        for i, p in enumerate(papers):
            if i < len(raw_types):
                p["study_type"] = _normalize_study_type(raw_types[i])
            else:
                p["study_type"] = "Other"
        return papers, usage
    except Exception as e:
        logger.warning(f"Study type classification failed, defaulting to 'Other': {e}")
        for p in papers:
            p["study_type"] = "Other"
        return papers, zero_usage


def classify_study_types(papers: List[dict], gemini_key: Optional[str] = None) -> List[dict]:
    """Classify the study type of given research papers using Gemini."""
    classified, _ = classify_study_types_with_usage(papers, gemini_key=gemini_key)
    return classified
