from unittest.mock import patch
from agents.report_agent import generate_report
from agents.evidence_agent import classify_study_types, _normalize_study_type
from agents.verifier_agent import verify_report
from agents.llm_utils import extract_text_from_response, extract_usage_from_response
from agents.pubmed_agent import search_pubmed
from evaluation.local_eval import evaluate_pipeline


def test_generate_report_formatting():
    """Test report generation output formatting including integer/None PMIDs."""
    query = "Alzheimer's Disease"
    analysis = "### Core Findings\nKey findings on memory loss."
    papers = [
        {"pmid": "11111", "title": "Paper One", "journal": "Lancet"},
        {"pmid": 22222, "title": "Paper Two", "journal": "NEJM"},
        {"pmid": None, "title": "Paper Three", "journal": "BMJ"},
    ]

    report = generate_report(query, analysis, papers)
    assert "Topic: Alzheimer's Disease" in report
    assert "Key Findings" in report
    assert "PubMed ID:** 11111" in report
    assert "PubMed ID:** 22222" in report
    assert "- Paper Three" in report


def test_generate_report_empty_papers():
    report = generate_report("Rare Condition", "No literature found.", [])
    assert "No relevant PubMed sources met the similarity threshold." in report


def test_extract_text_from_response_variants():
    class FakeMsg:
        def __init__(self, content, usage_metadata=None):
            self.content = content
            self.usage_metadata = usage_metadata

    assert extract_text_from_response(FakeMsg("  hello  ")) == "hello"
    assert extract_text_from_response(
        FakeMsg([{"type": "text", "text": "Part 1", "extras": {"signature": "abc"}}, {"type": "text", "text": "Part 2"}])
    ) == "Part 1\nPart 2"
    assert extract_text_from_response(FakeMsg(None)) == ""

    usage = extract_usage_from_response(FakeMsg("ok", {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))
    assert usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_study_type_normalization_and_classification():
    assert _normalize_study_type("1. Randomized Clinical Trial") == "Randomized Clinical Trial"
    assert _normalize_study_type("Meta-Analysis") == "Meta Analysis"
    assert _normalize_study_type("gibberish") == "Other"

    papers = [{"title": "Trial A", "raw_abstract": "A randomized trial."}, {"title": "Review B", "raw_abstract": "A review."}]
    with patch("agents.evidence_agent.invoke_gemini", return_value=("Randomized Clinical Trial, Review", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})):
        classified = classify_study_types(papers, gemini_key="fake-key")
    assert classified[0]["study_type"] == "Randomized Clinical Trial"
    assert classified[1]["study_type"] == "Review"


def test_verifier_short_circuits_on_empty_papers():
    res = verify_report("Test Query", "## Topic: Test Query", [], gemini_key="fake-key")
    assert "Medical Verification & Safety Seal" in res
    assert "No source papers were retrieved" in res


def test_pubmed_xml_parsing_inline_tags_and_medline_date():
    esearch_json = {"esearchresult": {"idlist": ["99999"]}}
    efetch_xml = b"""<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>99999</PMID>
          <Article>
            <Journal>
              <JournalIssue><PubDate><MedlineDate>2025 Jan-Feb</MedlineDate></PubDate></JournalIssue>
              <Title>Journal of <i>Medicine</i></Title>
            </Journal>
            <ArticleTitle>Effect of <i>donepezil</i> on memory</ArticleTitle>
            <Abstract>
              <AbstractText Label="METHODS">We tested <sup>14</sup>C labeled drug.</AbstractText>
            </Abstract>
            <AuthorList>
              <Author><CollectiveName>AD Research Group</CollectiveName></Author>
            </AuthorList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""

    class FakeResp:
        def __init__(self, json_data=None, content=b""):
            self._json = json_data
            self.content = content
        def json(self):
            return self._json

    with patch("agents.pubmed_agent._execute_pubmed_request", side_effect=[FakeResp(json_data=esearch_json), FakeResp(content=efetch_xml)]):
        with patch("agents.pubmed_agent.time.sleep"):
            papers = search_pubmed("donepezil", max_results=1)

    assert len(papers) == 1
    assert papers[0]["pmid"] == "99999"
    assert papers[0]["title"] == "Effect of donepezil on memory"
    assert papers[0]["abstract"] == "METHODS: We tested 14C labeled drug."
    assert papers[0]["year"] == "2025"
    assert papers[0]["journal"] == "Journal of Medicine"
    assert papers[0]["authors"] == "AD Research Group"


def test_evaluation_metrics_computation():
    """Test local semantic evaluation metric computation."""
    query = "Alzheimer's treatments"
    answer = "Donepezil and memantine are standard Alzheimer's treatments."
    contexts = ["Donepezil improves cognitive symptoms in mild to moderate Alzheimer's disease."]

    metrics = evaluate_pipeline(query, answer, contexts)
    assert "faithfulness" in metrics
    assert "answer_relevancy" in metrics
    assert "context_precision" in metrics
    assert "context_recall" in metrics
    assert 0.0 <= metrics["faithfulness"] <= 1.0
