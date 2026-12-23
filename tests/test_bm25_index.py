from app.models import Chunk
from app.retrieval.bm25_index import BM25Index


def _chunk(chunk_id, document_id, text) -> Chunk:
    return Chunk(chunk_id=chunk_id, document_id=document_id, source=f"{document_id}.md", text=text, chunk_index=0)


def test_finds_keyword_match():
    index = BM25Index()
    index.add_chunks(
        [
            _chunk("c1", "doc1", "Deployments require two approvals before merge."),
            _chunk("c2", "doc2", "Employees accrue PTO monthly throughout the year."),
            _chunk("c3", "doc3", "Security incidents must be reported to the on-call rotation."),
        ]
    )

    results = index.search("approvals for deployment", top_k=3)
    assert results
    assert results[0][0].chunk_id == "c1"


def test_remove_document_drops_its_chunks():
    index = BM25Index()
    index.add_chunks([_chunk("c1", "doc1", "alpha beta gamma"), _chunk("c2", "doc2", "delta epsilon zeta")])
    index.remove_document("doc1")

    assert len(index) == 1
    results = index.search("alpha", top_k=5)
    assert results == []


def test_reingesting_same_chunk_id_does_not_duplicate():
    index = BM25Index()
    index.add_chunks([_chunk("c1", "doc1", "alpha beta gamma")])
    index.add_chunks([_chunk("c1", "doc1", "alpha beta gamma updated")])

    assert len(index) == 1


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "bm25.pkl"
    index = BM25Index()
    index.add_chunks([_chunk("c1", "doc1", "unique keyword zephyr")])
    index.save(str(path))

    reloaded = BM25Index()
    reloaded.load(str(path))
    results = reloaded.search("zephyr", top_k=5)

    assert len(reloaded) == 1
    assert results and results[0][0].chunk_id == "c1"
