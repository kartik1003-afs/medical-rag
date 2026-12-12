def generate_report(query: str, analysis: str, papers: list[dict]) -> str:
    """Generate a structured research summary from the analysis and retrieved papers."""
    report = f"## Topic: {query}\n\n"
    report += "### Key Findings\n"
    report += f"{analysis}\n\n"

    report += "### Sources\n"
    if not papers:
        report += "- No relevant PubMed sources met the similarity threshold.\n"
        return report

    for paper in papers:
        pmid = paper.get("pmid")
        title = paper.get("title") or "Unknown Title"
        pmid_str = str(pmid).strip() if pmid is not None else ""
        if pmid_str and pmid_str.upper() != "N/A":
            report += f"- **PubMed ID:** {pmid_str} - {title}\n"
        else:
            report += f"- {title}\n"

    return report
