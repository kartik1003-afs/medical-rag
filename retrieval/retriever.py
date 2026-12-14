from retrieval.faiss_store import FAISSRetriever
from langchain_core.documents import Document


class DocumentRetriever:
    def __init__(self, task_id: str = None, hf_token: str = None):
        self.task_id = task_id
        self.db = FAISSRetriever(task_id=task_id, hf_token=hf_token)

    def add_papers_to_index(self, papers: list):
        """Deduplicate papers by PMID and index them into the ephemeral FAISS store."""
        documents = []
        seen_pmids = set()

        for paper in papers:
            if not isinstance(paper, dict):
                continue
            pmid = paper.get("pmid")
            if pmid and pmid in seen_pmids:
                continue
            if pmid:
                seen_pmids.add(pmid)

            title = paper.get("title") or ""
            authors = paper.get("authors") or ""
            # Index concise abstract (within 512-token window) while preserving full metadata
            index_abstract = (paper.get("raw_abstract") or paper.get("abstract") or "")[:2500]
            year = paper.get("year") or ""

            content = f"Title: {title}\nAuthors: {authors}\nAbstract: {index_abstract}\nYear: {year}".strip()
            if not content:
                continue
            doc = Document(page_content=content, metadata=paper)
            documents.append(doc)

        self.db.add_documents(documents)

    def get_relevant_papers(self, query: str, top_k: int = 3, min_similarity: float = 0.35) -> list[dict]:
        """Retrieve top_k papers matching the query above min_similarity."""
        if not query or not query.strip():
            return []

        results = self.db.search_with_score(query, k=top_k)
        papers = []
        for doc, score in results:
            paper_meta = doc.metadata.copy()
            # FAISS distance metric conversion: raw L2 distance d -> similarity = 1.0 / (1.0 + d)
            raw_dist = float(score)
            normalized_similarity = round(1.0 / (1.0 + raw_dist), 4)

            if normalized_similarity >= min_similarity:
                paper_meta["similarity_score"] = normalized_similarity
                paper_meta["faiss_distance"] = round(raw_dist, 4)
                papers.append(paper_meta)

        return papers
