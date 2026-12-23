from app.generation.prompt import extract_used_citations
from app.models import Citation


def _citation(n: int) -> Citation:
    return Citation(marker=f"[{n}]", document_id=f"doc{n}", source=f"doc{n}.md", chunk_index=0, text=f"text {n}", score=1.0)


def test_extracts_only_cited_markers_in_first_used_order():
    citations = [_citation(1), _citation(2), _citation(3)]
    answer = "Deploys need two approvals [2]. Rollback is required on error spikes [1][2]."

    used = extract_used_citations(answer, citations)

    assert [c.marker for c in used] == ["[2]", "[1]"]


def test_falls_back_to_all_citations_when_no_markers_present():
    citations = [_citation(1), _citation(2)]
    answer = "Deploys need two approvals from reviewers."

    used = extract_used_citations(answer, citations)

    assert used == citations


def test_ignores_out_of_range_markers():
    citations = [_citation(1)]
    answer = "This claim cites a nonexistent source [9]."

    used = extract_used_citations(answer, citations)

    assert used == []
