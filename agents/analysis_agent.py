import logging
from typing import Optional, Tuple
from agents.llm_utils import invoke_gemini

logger = logging.getLogger("medical_research_analysis")


def analyze_papers_with_usage(
    query: str, papers: list[dict], gemini_key: Optional[str] = None
) -> Tuple[str, dict]:
    """Analyze retrieved papers and extract structured clinical findings, returning (analysis, token_usage)."""
    zero_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not papers:
        return "No relevant literature found matching the search criteria and relevance threshold.", zero_usage

    context_parts = []
    for idx, paper in enumerate(papers, 1):
        title = paper.get("title") or "Untitled"
        abstract = (paper.get("abstract") or paper.get("raw_abstract") or "No abstract available.")[:6000]
        context_parts.append(f"[{idx}] Title: {title}\nAbstract: {abstract}")
    context = "\n\n".join(context_parts)

    prompt = f"""You are a professional medical research assistant. Based on the following research papers, extract key findings related to the query.
If the query pertains to a disease, you MUST extract and categorize:
1. Common Symptoms (if mentioned)
2. Treatment Details, including:
   - Treatment Names/Methods
   - Efficacy & Results
   - Noted Side Effects (if any)

Query: {query}

Research Papers:
{context}

Format your response exactly as follows:
### Core Findings
[A general structured summary]

### Common Symptoms
[Detailed markdown bullet points listing symptoms of the disease]

### Treatment Details
[Detailed markdown bullet points or tables highlighting treatments, their efficacy, and side effects]
"""
    try:
        text, usage = invoke_gemini(prompt, gemini_key=gemini_key, timeout=90)
        if text:
            return text, usage
        return "Analysis returned an empty response.", usage
    except Exception as e:
        logger.error(f"Error analyzing papers: {e}")
        return f"Error analyzing papers: {str(e)}", zero_usage


def analyze_papers(query: str, papers: list[dict], gemini_key: Optional[str] = None) -> str:
    """Analyze the retrieved papers and extract key findings related to the query."""
    analysis, _ = analyze_papers_with_usage(query, papers, gemini_key=gemini_key)
    return analysis
