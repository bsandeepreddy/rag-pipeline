from app.ingestion.chunker import RawElement, chunk_elements, count_tokens


def test_respects_section_boundaries():
    elements = [
        RawElement(text="Deployment Policy", category="Title"),
        RawElement(text="All deployments need two approvals from reviewers.", category="NarrativeText"),
        RawElement(text="PTO Policy", category="Title"),
        RawElement(text="Employees accrue 21 days of PTO per year.", category="NarrativeText"),
    ]
    chunks = chunk_elements(elements, document_id="doc1", source="doc1.md", max_tokens=100, overlap_tokens=0)

    assert len(chunks) == 2
    assert chunks[0].title == "Deployment Policy"
    assert "two approvals" in chunks[0].text
    assert chunks[1].title == "PTO Policy"
    assert "21 days" in chunks[1].text


def test_chunk_index_increments_across_whole_document():
    elements = [RawElement(text="Title", category="Title")] + [
        RawElement(text=f"Sentence number {i} with some extra words to use up tokens.", category="NarrativeText")
        for i in range(20)
    ]
    chunks = chunk_elements(elements, document_id="doc1", source="doc1.md", max_tokens=30, overlap_tokens=5)

    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_no_chunk_exceeds_max_tokens_for_normal_elements():
    elements = [RawElement(text="Title", category="Title")] + [
        RawElement(text=f"This is sentence {i}.", category="NarrativeText") for i in range(50)
    ]
    max_tokens = 25
    chunks = chunk_elements(elements, document_id="doc1", source="doc1.md", max_tokens=max_tokens, overlap_tokens=5)

    for c in chunks:
        assert count_tokens(c.text) <= max_tokens


def test_oversized_single_element_is_hard_split():
    huge_text = " ".join(f"word{i}" for i in range(2000))  # way more than max_tokens
    elements = [
        RawElement(text="Title", category="Title"),
        RawElement(text=huge_text, category="NarrativeText"),
    ]
    max_tokens = 100
    chunks = chunk_elements(elements, document_id="doc1", source="doc1.md", max_tokens=max_tokens, overlap_tokens=10)

    assert len(chunks) > 1
    for c in chunks:
        assert count_tokens(c.text) <= max_tokens


def test_empty_elements_produce_no_chunks():
    assert chunk_elements([], document_id="doc1", source="doc1.md") == []
