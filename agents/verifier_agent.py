import logging
from typing import Optional, Tuple
from agents.llm_utils import invoke_gemini

logger = logging.getLogger("medical_research_verifier")


def verify_report_with_usage(
    query: str, report: str, papers: list[dict], gemini_key: Optional[str] = None
) -> Tuple[str, dict]:
    """Cross-reference generated report against source papers, returning (verified_report, token_usage)."""
    zero_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not papers:
        seal = (
            "### 🛡️ Medical Verification & Safety Seal\n"
            "No source papers were retrieved above the relevance threshold; no clinical claims were synthesized."
        )
        return f"{report}\n\n{seal}", zero_usage

    context_parts = []
    for idx, paper in enumerate(papers, 1):
        title = paper.get("title") or "Untitled"
        abstract = (paper.get("abstract") or paper.get("raw_abstract") or "No abstract available.")[:6000]
        context_parts.append(f"[{idx}] Title: {title}\nAbstract: {abstract}")
    context = "\n\n".join(context_parts)

    prompt = f"""You are a professional medical safety and verification agent.
Your task is to carefully review the generated medical report and cross-reference all clinical claims against the provided source paper abstracts.

Identify any statements or treatment details in the report that are:
1. Hallucinated or completely unsupported by the provided abstracts.
2. Contradictory to the statements in the abstracts.
3. Exaggerating the results or efficacy compared to the abstracts.

If you find unsupported or contradictory claims, write a bulleted list explaining them clearly under a warning section.
If all claims in the report are fully supported by the provided abstracts, write: "All claims in this report have been successfully verified against the source literature."

Query: {query}

Report to Verify:
{report}

Source Paper Abstracts:
{context}

Format your output exactly as follows:

### 🛡️ Medical Verification & Safety Seal
[Your analysis: either the warning list, or the verification success message]
"""
    try:
        verification_content, usage = invoke_gemini(prompt, gemini_key=gemini_key, timeout=90)
        if not verification_content:
            verification_content = "### 🛡️ Medical Verification & Safety Seal\nVerification returned no output."
        elif "Medical Verification & Safety Seal" not in verification_content:
            verification_content = f"### 🛡️ Medical Verification & Safety Seal\n{verification_content}"
        return f"{report}\n\n{verification_content}", usage
    except Exception as e:
        logger.error(f"Verification failed: {e}")
        return (
            f"{report}\n\n### 🛡️ Medical Verification & Safety Seal\n"
            f"Verification failed to run due to an error: {str(e)}",
            zero_usage,
        )


def verify_report(
    query: str, report: str, papers: list[dict], gemini_key: Optional[str] = None
) -> str:
    """Cross-reference the generated report against original source paper abstracts."""
    verified_report, _ = verify_report_with_usage(query, report, papers, gemini_key=gemini_key)
    return verified_report
