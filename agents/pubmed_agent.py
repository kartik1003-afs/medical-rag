import logging
import re
import time
import xml.etree.ElementTree as ET
import requests
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger("medical_research_pubmed")

NCBI_HEADERS = {
    "User-Agent": "MedicalResearchAssistant/1.0 (https://github.com/medical-research-assistant)"
}
MAX_FULLTEXT_CHARS = 5000


def _is_retryable_http_error(exc: BaseException) -> bool:
    """Retry network errors and transient HTTP 429/5xx responses; skip 4xx client errors."""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status = exc.response.status_code
        return status == 429 or status >= 500
    return isinstance(exc, (requests.Timeout, requests.ConnectionError, requests.RequestException))


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception(_is_retryable_http_error),
    reraise=True,
)
def _execute_pubmed_request(url: str, params: dict) -> requests.Response:
    response = requests.get(url, params=params, headers=NCBI_HEADERS, timeout=15)
    response.raise_for_status()
    return response


def fetch_pmc_fulltext(pmcid: str) -> str:
    """Fetch and parse the full-text body paragraphs from PMC with retry/backoff."""
    if not pmcid or not str(pmcid).strip():
        return ""
    try:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        params = {
            "db": "pmc",
            "id": str(pmcid).strip(),
            "retmode": "xml",
        }
        res = _execute_pubmed_request(url, params)
        pmc_root = ET.fromstring(res.content)
        body = pmc_root.find(".//body")
        if body is not None:
            paragraphs = []
            for p in body.findall(".//p"):
                text = " ".join("".join(p.itertext()).split())
                if text:
                    paragraphs.append(text)
            if paragraphs:
                return "\n\n".join(paragraphs)
    except ET.ParseError as e:
        logger.warning(f"Malformed PMC XML for {pmcid}: {e}")
    except Exception as e:
        logger.warning(f"Error fetching full text for {pmcid}: {e}")
    return ""


def _extract_element_text(element: ET.Element | None) -> str:
    """Extract normalized recursive text from an XML element (preserving inline tags)."""
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def search_pubmed(query: str, max_results: int = 5) -> list[dict]:
    """Search PubMed for research papers using the E-utilities API.

    Returns a list of dictionaries containing paper details.
    """
    if not query or not query.strip():
        return []

    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    # 1. Search for IDs
    search_url = f"{base_url}/esearch.fcgi"
    search_params = {
        "db": "pubmed",
        "term": query.strip(),
        "retmax": max_results,
        "retmode": "json",
    }

    response = _execute_pubmed_request(search_url, search_params)
    data = response.json()
    id_list = data.get("esearchresult", {}).get("idlist", [])

    if not id_list:
        return []

    # Polite delay to stay under NCBI 3 req/sec unauthenticated limit
    time.sleep(0.35)

    # 2. Fetch details for these IDs
    fetch_url = f"{base_url}/efetch.fcgi"
    fetch_params = {
        "db": "pubmed",
        "id": ",".join(id_list),
        "retmode": "xml",
    }

    fetch_response = _execute_pubmed_request(fetch_url, fetch_params)

    try:
        root = ET.fromstring(fetch_response.content)
    except ET.ParseError as e:
        raise ValueError(f"Failed to parse PubMed XML response: {e}") from e

    papers = []

    for article in root.findall(".//PubmedArticle"):
        pmid = (article.findtext(".//PMID") or "").strip() or None
        title = _extract_element_text(article.find(".//ArticleTitle")) or "Untitled"

        # Parse PMC ID if available
        pmcid = None
        for article_id in article.findall(".//ArticleIdList/ArticleId"):
            if article_id.get("IdType") == "pmc" and article_id.text:
                pmcid = article_id.text.strip()
                break

        abstract_element = article.find(".//Abstract")
        abstract_parts = []
        if abstract_element is not None:
            for ab_el in abstract_element.findall(".//AbstractText"):
                text = _extract_element_text(ab_el)
                if text:
                    label = (ab_el.get("Label") or "").strip()
                    abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = " ".join(abstract_parts)

        pub_date = article.find(".//PubDate")
        year = ""
        if pub_date is not None:
            year = (pub_date.findtext(".//Year") or "").strip()
            if not year:
                medline_date = pub_date.findtext(".//MedlineDate") or ""
                m = re.search(r"\b(19|20)\d{2}\b", medline_date)
                year = m.group(0) if m else ""

        journal_element = article.find(".//Journal/Title")
        journal = _extract_element_text(journal_element) or "Unknown Journal"

        authors_list = []
        for author in article.findall(".//Author"):
            last_name = (author.findtext("LastName") or "").strip()
            initials = (author.findtext("Initials") or "").strip()
            collective = (author.findtext("CollectiveName") or "").strip()
            if last_name:
                authors_list.append(f"{last_name} {initials}".strip())
            elif collective:
                authors_list.append(collective)

        # Attempt to retrieve PMC full-text if PMC ID is found
        full_text = ""
        if pmcid:
            time.sleep(0.35)
            full_text = fetch_pmc_fulltext(pmcid)

        # Keep concise abstract upfront so 512-token embeddings stay focused,
        # while appending a bounded full-text excerpt for deeper downstream analysis.
        if full_text and abstract:
            combined_text = f"{abstract}\n\n[PMC Full-Text Excerpt]\n{full_text[:MAX_FULLTEXT_CHARS]}"
        elif full_text:
            combined_text = full_text[:MAX_FULLTEXT_CHARS]
        else:
            combined_text = abstract

        papers.append({
            "pmid": pmid,
            "pmcid": pmcid,
            "title": title,
            "abstract": combined_text,
            "raw_abstract": abstract,
            "year": year,
            "journal": journal,
            "authors": ", ".join(authors_list),
            "similarity_score": 0.0,
            "study_type": "Other",
        })

    return papers
