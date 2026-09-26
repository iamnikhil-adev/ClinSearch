"""Unit tests for BiomedicalChunker execution, title strategies, overlap, and traceability."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from clinsearch.data.chunking import (
    BiomedicalChunker,
    ChunkingConfig,
    ChunkingError,
    ChunkMetadata,
    DocumentChunk,
    SourceSpan,
    TitleContextStrategy,
)
from clinsearch.data.corpus import DocumentCorpus
from clinsearch.data.models import (
    AbstractSection,
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
    SubjectDescriptor,
)

_FIXED_INGESTED_AT = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


def _make_doc(
    doc_id: str = "clinsearch:pmid:1001",
    title: str = "Clinical Efficacy of Drug X in Hypertension",
    abstract_sections: tuple[AbstractSection, ...] = (),
    mesh_terms: tuple[str, ...] = ("Hypertension", "Antihypertensive Agents"),
) -> BiomedicalDocument:
    subjects = tuple(SubjectDescriptor(term=t, descriptor_type="mesh") for t in mesh_terms)
    # Add a non-mesh keyword to verify filtering
    subjects = subjects + (SubjectDescriptor(term="random keyword", descriptor_type="keyword"),)

    pmid_val = doc_id.split(":")[-1] if "pmid:" in doc_id else None
    return BiomedicalDocument(
        document_id=doc_id,
        identifiers=DocumentIdentifiers(pmid=pmid_val),
        title=title,
        abstract=abstract_sections,
        subjects=subjects,
        publication_date=PublicationDate(year=2024),
        provenance=Provenance(
            source="pubmed",
            schema_version="1.0.0",
            ingested_at=_FIXED_INGESTED_AT,
        ),
    )


class TestChunkIdentityAndFingerprint:
    """Tests for collision-resistant chunk_id formatting and fingerprint sensitivity."""

    def test_chunk_id_format(self) -> None:
        chunker = BiomedicalChunker()
        doc = _make_doc()
        chunks = chunker.chunk_document(doc)

        assert len(chunks) == 1
        expected_prefix = f"clinsearch:pmid:1001__v_{chunker.config.fingerprint}__c000"
        assert chunks[0].chunk_id == expected_prefix

    def test_identical_config_produces_identical_chunk_ids(self) -> None:
        chunker1 = BiomedicalChunker(ChunkingConfig(target_chars=800))
        chunker2 = BiomedicalChunker(ChunkingConfig(target_chars=800))
        doc = _make_doc()

        chunks1 = chunker1.chunk_document(doc)
        chunks2 = chunker2.chunk_document(doc)

        assert [c.chunk_id for c in chunks1] == [c.chunk_id for c in chunks2]

    def test_different_config_produces_different_chunk_ids(self) -> None:
        chunker1 = BiomedicalChunker(ChunkingConfig(target_chars=800))
        chunker2 = BiomedicalChunker(ChunkingConfig(target_chars=900))
        doc = _make_doc()

        chunks1 = chunker1.chunk_document(doc)
        chunks2 = chunker2.chunk_document(doc)

        assert chunks1[0].chunk_id != chunks2[0].chunk_id

    def test_different_algorithm_version_produces_different_chunk_ids(self) -> None:
        chunker1 = BiomedicalChunker(ChunkingConfig(algorithm_version="1.0.0"))
        chunker2 = BiomedicalChunker(ChunkingConfig(algorithm_version="1.0.1"))
        doc = _make_doc()

        chunks1 = chunker1.chunk_document(doc)
        chunks2 = chunker2.chunk_document(doc)

        assert chunks1[0].chunk_id != chunks2[0].chunk_id


class TestTitleStrategies:
    """Tests for SEPARATE, PREPEND, and OMIT title strategies."""

    def test_title_strategy_separate(self) -> None:
        chunker = BiomedicalChunker(ChunkingConfig(title_strategy=TitleContextStrategy.SEPARATE))
        sec = AbstractSection(label="BACKGROUND", text="Hypertension affects millions.")
        doc = _make_doc(abstract_sections=(sec,))

        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 2

        # Chunk 0 is title
        assert chunks[0].metadata.is_title_chunk is True
        assert chunks[0].text == doc.title
        assert len(chunks[0].metadata.source_spans) == 1
        assert chunks[0].metadata.source_spans[0].source_type == "title"

        # Chunk 1 is section
        assert chunks[1].metadata.is_title_chunk is False
        assert chunks[1].text == "BACKGROUND: Hypertension affects millions."
        assert chunks[1].metadata.source_spans[0].source_type == "abstract"

    def test_title_strategy_prepend(self) -> None:
        chunker = BiomedicalChunker(ChunkingConfig(title_strategy=TitleContextStrategy.PREPEND))
        sec = AbstractSection(label="BACKGROUND", text="Hypertension affects millions.")
        doc = _make_doc(abstract_sections=(sec,))

        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1

        # Title is prepended as header
        assert chunks[0].text.startswith(doc.title)
        assert "BACKGROUND: Hypertension affects millions." in chunks[0].text
        assert any(s.source_type == "title" for s in chunks[0].metadata.source_spans)
        assert any(s.source_type == "abstract" for s in chunks[0].metadata.source_spans)

    def test_title_strategy_omit(self) -> None:
        chunker = BiomedicalChunker(ChunkingConfig(title_strategy=TitleContextStrategy.OMIT))
        sec = AbstractSection(label="BACKGROUND", text="Hypertension affects millions.")
        doc = _make_doc(abstract_sections=(sec,))

        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert doc.title not in chunks[0].text
        assert all(s.source_type == "abstract" for s in chunks[0].metadata.source_spans)

    def test_title_exactly_at_max_chars(self) -> None:
        """Title exactly equal to max_chars must be emitted as a single chunk."""
        config = ChunkingConfig(max_chars=120, target_chars=100, min_chars=30)
        chunker = BiomedicalChunker(config)
        title_120 = "A" * 120
        doc = _make_doc(title=title_120)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) == 1
        assert len(chunks[0].text) == 120
        assert chunks[0].text == title_120
        assert chunks[0].metadata.source_spans[0].start_char == 0
        assert chunks[0].metadata.source_spans[0].end_char == 120

    def test_title_longer_than_max_chars_preserves_all_text(self) -> None:
        """Title longer than max_chars must be split across chunks without truncation."""
        config = ChunkingConfig(
            max_chars=100,
            target_chars=90,
            min_chars=30,
            title_strategy=TitleContextStrategy.SEPARATE,
        )
        chunker = BiomedicalChunker(config)
        long_title = (
            "A comprehensive evaluation of novel antihypertensive pharmacotherapy "
            "in patients diagnosed with severe resistant cardiovascular hypertension"
        )
        assert len(long_title) > config.max_chars
        doc = _make_doc(title=long_title)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 1
        # No synthesized ellipsis
        assert not any("..." in c.text for c in chunks)
        # Every chunk obeys max_chars
        for c in chunks:
            assert len(c.text) <= config.max_chars

        # All title words preserved across the title chunks
        reconstructed = " ".join(c.text for c in chunks)
        assert reconstructed == long_title

    def test_prepend_with_long_title_falls_back_to_omit_for_abstract(self) -> None:
        """When title exceeds PREPEND budget: emit title chunks, process abstract without title."""
        config = ChunkingConfig(
            max_chars=150,
            target_chars=120,
            min_chars=40,
            title_strategy=TitleContextStrategy.PREPEND,
        )
        chunker = BiomedicalChunker(config)
        long_title = (
            "A comprehensive randomized multicenter clinical evaluation of dual pathway "
            "inhibition in patients with established atherosclerotic vascular disease"
        )
        assert len(long_title) > (config.max_chars - config.min_chars)
        sec = AbstractSection(label="METHODS", text="We randomly assigned 1000 participants.")
        doc = _make_doc(title=long_title, abstract_sections=(sec,))

        chunks = chunker.chunk_document(doc)
        title_chunks = [c for c in chunks if c.metadata.is_title_chunk]
        abstract_chunks = [c for c in chunks if not c.metadata.is_title_chunk]

        assert len(title_chunks) >= 1
        assert len(abstract_chunks) == 1

        # All title text preserved across title chunks (no ellipsis)
        assert not any("..." in tc.text for tc in title_chunks)
        title_reconstructed = " ".join(tc.text for tc in title_chunks)
        assert title_reconstructed == long_title

        # Abstract chunk processed WITHOUT title prepending (fallback to OMIT)
        assert not any(long_title[:20] in ac.text for ac in abstract_chunks)
        assert "METHODS: We randomly assigned 1000 participants." in abstract_chunks[0].text
        assert len(abstract_chunks[0].text) <= config.max_chars
        assert all(s.source_type == "abstract" for s in abstract_chunks[0].metadata.source_spans)


class TestGreedySmallSectionMerging:
    """Tests for small-section merging semantics."""

    def test_small_plus_small_merges(self) -> None:
        """Consecutive small sections (< min_chars) merge when combined <= target_chars."""
        config = ChunkingConfig(
            min_chars=100,
            target_chars=300,
            max_chars=400,
            merge_small_sections=True,
            title_strategy=TitleContextStrategy.OMIT,
        )
        chunker = BiomedicalChunker(config)
        sec1 = AbstractSection(label="OBJ", text="Evaluate Drug X.")
        sec2 = AbstractSection(label="END", text="Primary endpoint met.")
        doc = _make_doc(abstract_sections=(sec1, sec2))

        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert "OBJ: Evaluate Drug X." in chunks[0].text
        assert "END: Primary endpoint met." in chunks[0].text
        assert len(chunks[0].metadata.source_spans) == 2
        assert chunks[0].metadata.section_labels == ("OBJ", "END")

    def test_small_plus_large_does_not_merge(self) -> None:
        """A small section must NOT merge with a following large section."""
        config = ChunkingConfig(
            min_chars=100,
            target_chars=500,
            max_chars=600,
            merge_small_sections=True,
            title_strategy=TitleContextStrategy.OMIT,
        )
        chunker = BiomedicalChunker(config)
        sec_small = AbstractSection(label="OBJ", text="Evaluate Drug X.")
        sec_large = AbstractSection(
            label="METHODS",
            text="We enrolled 1000 participants across 50 international medical centers for "
            "comprehensive trial evaluation under standard protocols.",
        )
        doc = _make_doc(abstract_sections=(sec_small, sec_large))

        chunks = chunker.chunk_document(doc)
        # Even though combined text fits within target_chars=500, large section must retain boundary
        assert len(chunks) == 2
        assert chunks[0].text == "OBJ: Evaluate Drug X."
        assert "METHODS: We enrolled" in chunks[1].text

    def test_large_plus_large_does_not_merge(self) -> None:
        """Two large sections must NOT merge even if their combined text fits in target_chars."""
        config = ChunkingConfig(
            min_chars=100,
            target_chars=500,
            max_chars=600,
            merge_small_sections=True,
            title_strategy=TitleContextStrategy.OMIT,
        )
        chunker = BiomedicalChunker(config)
        sec_large1 = AbstractSection(
            label="BACKGROUND",
            text="Cardiovascular diseases remain the leading cause of global adult mortality "
            "despite advancements in preventive medicine.",
        )
        sec_large2 = AbstractSection(
            label="METHODS",
            text="We enrolled 1000 participants across 50 international medical centers for "
            "comprehensive trial evaluation under standard protocols.",
        )
        doc = _make_doc(abstract_sections=(sec_large1, sec_large2))

        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 2
        assert "BACKGROUND:" in chunks[0].text
        assert "METHODS:" in chunks[1].text

    def test_multiple_consecutive_small_sections_greedy_merge(self) -> None:
        """Multiple consecutive small sections merge greedily while <= target_chars."""
        config = ChunkingConfig(
            min_chars=100,
            target_chars=120,
            max_chars=200,
            merge_small_sections=True,
            title_strategy=TitleContextStrategy.OMIT,
        )
        chunker = BiomedicalChunker(config)
        sec1 = AbstractSection(label="A", text="First point.")
        sec2 = AbstractSection(label="B", text="Second point.")
        sec3 = AbstractSection(label="C", text="Third point with longer detailed content.")
        sec4 = AbstractSection(label="D", text="Fourth point with additional descriptive text.")
        doc = _make_doc(abstract_sections=(sec1, sec2, sec3, sec4))

        chunks = chunker.chunk_document(doc)
        # sec1 + sec2 + sec3 fit within 120 chars; adding sec4 exceeds 120, starting chunk 2
        assert len(chunks) == 2
        assert "A: First point." in chunks[0].text
        assert "B: Second point." in chunks[0].text
        assert "C: Third point" in chunks[0].text
        assert "D: Fourth point" in chunks[1].text

    def test_merged_result_never_exceeds_target_chars(self) -> None:
        """Merged small section chunks must never exceed target_chars."""
        config = ChunkingConfig(
            min_chars=80,
            target_chars=150,
            max_chars=250,
            merge_small_sections=True,
            title_strategy=TitleContextStrategy.OMIT,
        )
        chunker = BiomedicalChunker(config)
        sections = tuple(
            AbstractSection(label=f"S{i}", text=f"Small section text number {i}.")
            for i in range(10)
        )
        doc = _make_doc(abstract_sections=sections)
        chunks = chunker.chunk_document(doc)

        for c in chunks:
            assert len(c.text) <= config.target_chars


class TestSubdividedSectionsAndSentenceOverlap:
    """Tests for large section subdivision, sentence overlap, and hard max_chars ceiling."""

    def test_subdivided_section_sentence_overlap(self) -> None:
        config = ChunkingConfig(
            target_chars=150,
            max_chars=200,
            min_chars=50,
            overlap_sentences=1,
            title_strategy=TitleContextStrategy.OMIT,
        )
        chunker = BiomedicalChunker(config)

        sentences = [f"Sentence number {i} is clinical information." for i in range(1, 8)]
        long_text = " ".join(sentences)
        sec = AbstractSection(label="RESULTS", text=long_text)
        doc = _make_doc(abstract_sections=(sec,))

        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 1

        # Every chunk must strictly satisfy max_chars
        for c in chunks:
            assert len(c.text) <= config.max_chars

        # Continuation chunk must have overlap_chars > 0 and is_continuation=True
        assert chunks[1].metadata.is_continuation is True
        assert chunks[1].metadata.overlap_chars > 0

    def test_overlap_reduced_when_exceeding_max_chars(self) -> None:
        """Verify overlap is omitted or reduced if adding it would exceed max_chars."""
        config = ChunkingConfig(
            target_chars=120,
            max_chars=130,
            min_chars=30,
            overlap_sentences=1,
            title_strategy=TitleContextStrategy.OMIT,
        )
        chunker = BiomedicalChunker(config)

        s1 = "Alpha sentence with detailed biomedical description of clinical findings in study."
        s2 = "Beta sentence with detailed biomedical description of clinical findings in trial."
        sec = AbstractSection(label=None, text=f"{s1} {s2}")
        doc = _make_doc(abstract_sections=(sec,))

        chunks = chunker.chunk_document(doc)
        for c in chunks:
            assert len(c.text) <= config.max_chars


class TestTraceabilityAndMeshMetadata:
    """Tests for exact source span slicing and MeSH term policy."""

    def test_source_span_slices_match_canonical_text(self) -> None:
        chunker = BiomedicalChunker(ChunkingConfig(title_strategy=TitleContextStrategy.SEPARATE))
        sec1 = AbstractSection(label="BACKGROUND", text="Cardiac arrest is a critical emergency.")
        sec2 = AbstractSection(label="METHODS", text="We observed 200 patients.")
        doc = _make_doc(abstract_sections=(sec1, sec2))

        chunks = chunker.chunk_document(doc)

        # Verify title span
        title_chunk = chunks[0]
        title_span = title_chunk.metadata.source_spans[0]
        assert doc.title[title_span.start_char : title_span.end_char] == doc.title

        # Verify abstract spans
        bg_chunk = chunks[1]
        bg_span = [s for s in bg_chunk.metadata.source_spans if s.source_type == "abstract"][0]
        assert bg_span.section_index is not None
        assert (
            doc.abstract[bg_span.section_index].text[bg_span.start_char : bg_span.end_char]
            == sec1.text
        )

    def test_mesh_term_extraction_policy(self) -> None:
        """Verify only descriptor_type == 'mesh' are extracted, preserving order and duplicates."""
        doc = _make_doc(mesh_terms=("Hypertension", "Therapy", "Hypertension"))
        chunker = BiomedicalChunker()
        chunks = chunker.chunk_document(doc)

        assert chunks[0].metadata.mesh_terms == ("Hypertension", "Therapy", "Hypertension")


class TestSourceSpanBoundaries:
    """Tests for source span boundary invariants: 0 <= start <= end <= len(source)."""

    def test_span_end_equals_len_source(self) -> None:
        """Verify boundary condition where span end matches exact length of source text."""
        config = ChunkingConfig(title_strategy=TitleContextStrategy.SEPARATE)
        chunker = BiomedicalChunker(config)
        sec = AbstractSection(label="RESULTS", text="Significant reduction observed.")
        doc = _make_doc(title="Exact Title Text", abstract_sections=(sec,))

        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 2

        # Title chunk span end == len(document.title)
        title_span = chunks[0].metadata.source_spans[0]
        assert title_span.start_char == 0
        assert title_span.end_char == len(doc.title)

        # Abstract chunk span end == len(sec.text)
        abstract_span = chunks[1].metadata.source_spans[0]
        assert abstract_span.start_char == 0
        assert abstract_span.end_char == len(sec.text)

    def test_invalid_title_span_out_of_range_raises(self) -> None:
        """Chunker must reject title spans with end_char > len(document.title)."""
        chunker = BiomedicalChunker()
        doc = _make_doc(title="Short Title")
        invalid_meta = ChunkMetadata(
            source_spans=(
                SourceSpan(
                    source_type="title",
                    section_index=None,
                    start_char=0,
                    end_char=len(doc.title) + 5,
                ),
            ),
            is_title_chunk=True,
        )
        invalid_chunk = DocumentChunk(
            chunk_id=f"{doc.document_id}__v_{chunker.config.fingerprint}__c000",
            document_id=doc.document_id,
            chunk_index=0,
            text="Invalid chunk text",
            metadata=invalid_meta,
            character_count=18,
            word_count=3,
            estimated_token_count=5,
            chunker_version=chunker.config.chunker_version,
        )
        with pytest.raises(ChunkingError, match="violates title span invariant"):
            chunker.validate_chunk_spans(doc, invalid_chunk)

    def test_invalid_abstract_span_out_of_range_raises(self) -> None:
        """Chunker must reject abstract spans with end_char > len(section.text)."""
        chunker = BiomedicalChunker()
        sec = AbstractSection(label="METHODS", text="Short methods text.")
        doc = _make_doc(abstract_sections=(sec,))
        invalid_meta = ChunkMetadata(
            source_spans=(
                SourceSpan(
                    source_type="abstract",
                    section_index=0,
                    start_char=0,
                    end_char=len(sec.text) + 10,
                ),
            )
        )
        invalid_chunk = DocumentChunk(
            chunk_id=f"{doc.document_id}__v_{chunker.config.fingerprint}__c000",
            document_id=doc.document_id,
            chunk_index=0,
            text="Invalid chunk text",
            metadata=invalid_meta,
            character_count=18,
            word_count=3,
            estimated_token_count=5,
            chunker_version=chunker.config.chunker_version,
        )
        with pytest.raises(ChunkingError, match="violates abstract span invariant"):
            chunker.validate_chunk_spans(doc, invalid_chunk)

    def test_invalid_abstract_span_section_index_out_of_bounds(self) -> None:
        """Chunker must reject abstract spans pointing to non-existent section indices."""
        chunker = BiomedicalChunker()
        sec = AbstractSection(label="METHODS", text="Methods text.")
        doc = _make_doc(abstract_sections=(sec,))
        invalid_meta = ChunkMetadata(
            source_spans=(
                SourceSpan(
                    source_type="abstract",
                    section_index=5,
                    start_char=0,
                    end_char=5,
                ),
            )
        )
        invalid_chunk = DocumentChunk(
            chunk_id=f"{doc.document_id}__v_{chunker.config.fingerprint}__c000",
            document_id=doc.document_id,
            chunk_index=0,
            text="Invalid chunk text",
            metadata=invalid_meta,
            character_count=18,
            word_count=3,
            estimated_token_count=5,
            chunker_version=chunker.config.chunker_version,
        )
        with pytest.raises(ChunkingError, match="section_index 5 out of range"):
            chunker.validate_chunk_spans(doc, invalid_chunk)

    def test_invalid_title_span_with_section_index(self) -> None:
        """Chunker must reject title spans with non-None section_index."""
        chunker = BiomedicalChunker()
        doc = _make_doc(title="Some Title")
        span = SourceSpan.model_construct(
            source_type="title",
            section_index=0,
            start_char=0,
            end_char=5,
        )
        invalid_meta = ChunkMetadata.model_construct(source_spans=(span,))
        invalid_chunk = DocumentChunk.model_construct(
            chunk_id=f"{doc.document_id}__v_{chunker.config.fingerprint}__c000",
            document_id=doc.document_id,
            chunk_index=0,
            text="Invalid chunk text",
            metadata=invalid_meta,
            character_count=18,
            word_count=3,
            estimated_token_count=5,
            chunker_version=chunker.config.chunker_version,
        )
        with pytest.raises(ChunkingError, match="has title span with non-None section_index"):
            chunker.validate_chunk_spans(doc, invalid_chunk)

    def test_invalid_abstract_span_without_section_index(self) -> None:
        """Chunker must reject abstract spans with None section_index."""
        chunker = BiomedicalChunker()
        doc = _make_doc(abstract_sections=(AbstractSection(label="A", text="Sample"),))
        span = SourceSpan.model_construct(
            source_type="abstract",
            section_index=None,
            start_char=0,
            end_char=5,
        )
        invalid_meta = ChunkMetadata.model_construct(source_spans=(span,))
        invalid_chunk = DocumentChunk.model_construct(
            chunk_id=f"{doc.document_id}__v_{chunker.config.fingerprint}__c000",
            document_id=doc.document_id,
            chunk_index=0,
            text="Invalid chunk text",
            metadata=invalid_meta,
            character_count=18,
            word_count=3,
            estimated_token_count=5,
            chunker_version=chunker.config.chunker_version,
        )
        with pytest.raises(ChunkingError, match="has abstract span with None section_index"):
            chunker.validate_chunk_spans(doc, invalid_chunk)


class TestStreamingAndEdgeCases:
    """Tests for corpus streaming and boundary edge cases."""

    def test_empty_document(self) -> None:
        doc = _make_doc(title="Title Only", abstract_sections=())
        chunker = BiomedicalChunker(ChunkingConfig(title_strategy=TitleContextStrategy.OMIT))
        assert chunker.chunk_document(doc) == ()

    def test_chunk_corpus_streaming(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc(doc_id="clinsearch:pmid:1")
        doc2 = _make_doc(doc_id="clinsearch:pmid:2")
        corpus.add(doc2)
        corpus.add(doc1)

        chunker = BiomedicalChunker()
        chunks = list(chunker.chunk_corpus(corpus))

        # Must stream in sorted document_id order: pmid:1 then pmid:2
        assert len(chunks) == 2
        assert chunks[0].document_id == "clinsearch:pmid:1"
        assert chunks[1].document_id == "clinsearch:pmid:2"
