import pytest

from src.assistant import answer_question
from src.retrieval import DocumentIndex, NO_ANSWER, chunk_document, document_signature, load_sections, read_settings


@pytest.fixture(scope="module")
def library():
    settings = read_settings()
    sections, _ = load_sections()
    return DocumentIndex(sections, settings["features"]), settings


@pytest.mark.parametrize("question", ["", "  \t "])
def test_empty_question(library, question):
    with pytest.raises(ValueError, match="Enter"):
        answer_question(question, None, *library)


def test_document_formats_and_bad_files(tmp_path):
    (tmp_path / "good.txt").write_text("A plain policy paragraph.")
    (tmp_path / "empty.md").write_text("# Title only")
    (tmp_path / "invalid.md").write_bytes(b"\xff\xfe\xff")
    (tmp_path / "ignored.html").write_text("ignore")
    sections, warnings = load_sections(tmp_path)
    assert [s.document for s in sections] == ["good.txt"]
    assert sections[0].heading == "Overview"
    assert len(warnings) == 2


def test_chunk_boundaries_and_unique_ids(tmp_path):
    path = tmp_path / "policy.md"
    path.write_text("# Title\n## Hours\nWeekdays.\n### Hours\nWeekends.\n")
    sections = chunk_document(path)
    assert [s.text for s in sections] == ["Weekdays.", "Weekends."]
    assert len({s.section_id for s in sections}) == 2


def test_empty_index_has_actionable_error():
    with pytest.raises(ValueError, match="non-empty"):
        DocumentIndex([])


def test_top_three_sorted(library):
    hits = library[0].rank("Can I download the receipt?")
    assert len({h["section"].section_id for h in hits}) == 3
    assert 1.00001 >= hits[0]["similarity"] >= hits[1]["similarity"] >= hits[2]["similarity"] >= 0


def test_answer_and_citation_are_from_the_same_section(library):
    result = answer_question("How can I download a receipt?", None, *library)
    source = result["source"]
    assert (source.document, source.heading) == ("payment_methods.md", "Download a receipt")
    assert result["answer"] == source.text and result["intent"] is None


@pytest.mark.parametrize("question", ["What is the orbit of Saturn?", "How much does express shipping cost?"])
def test_missing_evidence(library, question):
    result = answer_question(question, None, *library)
    assert result["answer"] == NO_ANSWER
    assert result["source"] is None


def test_rebuild_reads_edited_document(tmp_path):
    path = tmp_path / "support.md"
    path.write_text("## Opening hours\nOpen Mondays.")
    before = document_signature(tmp_path)
    old = DocumentIndex(load_sections(tmp_path)[0])
    path.write_text("## Opening hours\nOpen on Wednesdays only.")
    assert document_signature(tmp_path) != before
    new = DocumentIndex(load_sections(tmp_path)[0])
    assert "Mondays" in old.rank("hours")[0]["section"].text
    assert "Wednesdays" in new.rank("hours")[0]["section"].text
