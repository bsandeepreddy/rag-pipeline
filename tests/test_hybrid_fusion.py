from app.models import Chunk
from app.retrieval.hybrid_retriever import reciprocal_rank_fusion


def _chunk(chunk_id) -> Chunk:
    return Chunk(chunk_id=chunk_id, document_id="doc1", source="doc1.md", text=f"text {chunk_id}", chunk_index=0)


def test_chunk_in_both_lists_ranks_above_single_list_hits():
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")

    # "a" ranks 1st in both lists; "b" is dense-only rank 2; "c" is bm25-only rank 2
    dense_results = [(a, 0.9), (b, 0.8)]
    bm25_results = [(a, 5.0), (c, 3.0)]

    fused = reciprocal_rank_fusion(dense_results, bm25_results, k=60)

    assert fused[0].chunk.chunk_id == "a"
    assert fused[0].source_signal == "fused"
    ids_after_first = {f.chunk.chunk_id for f in fused[1:]}
    assert ids_after_first == {"b", "c"}


def test_rrf_score_matches_formula():
    a = _chunk("a")
    dense_results = [(a, 0.9)]  # rank 1
    bm25_results = [(a, 5.0)]  # rank 1

    fused = reciprocal_rank_fusion(dense_results, bm25_results, k=60)

    expected = 1 / (60 + 1) + 1 / (60 + 1)
    assert abs(fused[0].score - expected) < 1e-9


def test_single_list_hit_labeled_by_its_source():
    a, b = _chunk("a"), _chunk("b")
    dense_results = [(a, 0.9)]
    bm25_results = [(b, 5.0)]

    fused = reciprocal_rank_fusion(dense_results, bm25_results, k=60)
    labels = {f.chunk.chunk_id: f.source_signal for f in fused}

    assert labels["a"] == "dense"
    assert labels["b"] == "bm25"


def test_empty_inputs_produce_empty_fusion():
    assert reciprocal_rank_fusion([], [], k=60) == []
