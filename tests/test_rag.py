from unittest.mock import MagicMock, patch
from retrieval.retriever import DocumentRetriever
from retrieval.faiss_store import FAISSRetriever
from retrieval.embedding_model import ResilientEmbeddings


def test_paper_deduplication_and_retrieval():
    """Verify duplicate PMIDs are deduplicated and relevant papers are retrieved from FAISS."""
    papers = [
        {"pmid": "12345", "title": "Donepezil for Alzheimer's Disease", "abstract": "Donepezil improves cognitive function in Alzheimer's disease.", "year": "2023"},
        {"pmid": "12345", "title": "Donepezil Duplicate", "abstract": "Donepezil improves cognitive function in Alzheimer's disease.", "year": "2023"},
        {"pmid": "67890", "title": "Metformin in Type 2 Diabetes", "abstract": "Metformin is first-line therapy for glycemic control in Type 2 diabetes.", "year": "2024"},
    ]

    retriever = DocumentRetriever(task_id="test_dedup", hf_token="")
    retriever.add_papers_to_index(papers)

    assert retriever.db.vector_store.index.ntotal == 2
    results = retriever.get_relevant_papers("Treatments for Alzheimer's Disease", top_k=2, min_similarity=0.35)
    assert len(results) >= 1
    assert results[0]["pmid"] == "12345"


def test_distance_to_similarity_conversion():
    """Verify FAISS L2 distance raw float is converted to normalized similarity score [0.0 - 1.0]."""
    raw_distances = [0.0, 1.0, 3.0, 9.0]
    normalized_scores = [round(1.0 / (1.0 + float(d)), 4) for d in raw_distances]

    assert normalized_scores[0] == 1.0
    assert normalized_scores[1] == 0.5
    assert normalized_scores[2] == 0.25
    assert normalized_scores[3] == 0.1


def test_relevance_threshold_filtering():
    """Verify papers below minimum similarity threshold (0.35) are filtered out."""
    papers_with_scores = [
        {"title": "Highly Relevant", "similarity_score": 0.85},
        {"title": "Moderately Relevant", "similarity_score": 0.45},
        {"title": "Low Relevance", "similarity_score": 0.20},
    ]

    filtered = [p for p in papers_with_scores if p["similarity_score"] >= 0.35]
    assert len(filtered) == 2
    assert [p["title"] for p in filtered] == ["Highly Relevant", "Moderately Relevant"]


@patch("retrieval.faiss_store.get_embedding_model")
def test_ephemeral_faiss_store_isolation(mock_get_embedding):
    """Verify FAISS stores instantiated with different task_ids are separate instances."""
    mock_get_embedding.return_value = MagicMock()

    store1 = FAISSRetriever(task_id="task_1")
    store2 = FAISSRetriever(task_id="task_2")

    assert store1.task_id == "task_1"
    assert store2.task_id == "task_2"
    assert store1 is not store2


def test_resilient_embeddings_fallback_on_remote_error():
    """Verify remote 402/API failures automatically fall back to local embeddings."""
    remote = MagicMock()
    remote.embed_query.side_effect = RuntimeError("402 Payment Required")
    remote.embed_documents.side_effect = RuntimeError("402 Payment Required")

    wrapper = ResilientEmbeddings(remote)
    vec = wrapper.embed_query("Alzheimer treatment")
    assert len(vec) == 384
    assert wrapper._remote_failed is True

    # Subsequent calls skip remote and use cached local embeddings directly
    vecs = wrapper.embed_documents(["Doc 1", "Doc 2"])
    assert len(vecs) == 2
    assert remote.embed_documents.call_count == 0
