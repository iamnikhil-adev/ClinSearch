"""Deterministic, provider-independent biomedical document chunker implementation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from clinsearch.data.chunking._splitter import (
    estimate_tokens,
    snap_word_boundary,
    split_sentences_with_spans,
)
from clinsearch.data.chunking.exceptions import ChunkingError
from clinsearch.data.chunking.models import (
    ChunkingConfig,
    ChunkMetadata,
    DocumentChunk,
    SourceSpan,
    TitleContextStrategy,
)

if TYPE_CHECKING:
    from clinsearch.data.corpus.repository import DocumentCorpus
    from clinsearch.data.models import AbstractSection, BiomedicalDocument


class BiomedicalChunker:
    """Deterministic, provider-independent biomedical document chunker.

    Partitions canonical BiomedicalDocument records into immutable, retrieval-ready
    DocumentChunk instances with collision-resistant identity, exact source span traceability,
    and strict size bounds.
    """

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self._config = config or ChunkingConfig()

    @property
    def config(self) -> ChunkingConfig:
        """The active chunking configuration."""
        return self._config

    def chunk_document(self, document: BiomedicalDocument) -> tuple[DocumentChunk, ...]:
        """Chunk a single canonical BiomedicalDocument into an ordered tuple of DocumentChunk.

        Parameters
        ----------
        document : BiomedicalDocument
            The document to partition.

        Returns
        -------
        tuple[DocumentChunk, ...]
            Ordered tuple of retrieval-ready chunks.
        """
        chunks: list[DocumentChunk] = []
        chunk_index = 0

        # Base document metadata
        pmid = document.identifiers.pmid
        doi = document.identifiers.doi
        pmcid = document.identifiers.pmcid
        journal_title = document.journal.title if document.journal else None
        publication_year = document.publication_date.year
        # MeSH terms: all SubjectDescriptor.term where descriptor_type == "mesh"
        mesh_terms = tuple(s.term for s in document.subjects if s.descriptor_type == "mesh")
        publication_types = document.publication_types

        clean_title = document.title.strip() if document.title else ""

        # 1. Title handling
        title_prefix = ""
        title_spans: tuple[SourceSpan, ...] = ()

        if clean_title:
            title_span = SourceSpan(
                source_type="title",
                section_index=None,
                start_char=0,
                end_char=len(document.title),
            )

            if self._config.title_strategy == TitleContextStrategy.SEPARATE:
                title_chunks = self._chunk_raw_text(
                    text=document.title,
                    source_span=title_span,
                    is_title=True,
                    pmid=pmid,
                    doi=doi,
                    pmcid=pmcid,
                    journal_title=journal_title,
                    publication_year=publication_year,
                    mesh_terms=mesh_terms,
                    publication_types=publication_types,
                    start_chunk_index=chunk_index,
                    doc_id=document.document_id,
                )
                for tc in title_chunks:
                    chunks.append(tc)
                    chunk_index += 1

            elif self._config.title_strategy == TitleContextStrategy.PREPEND:
                raw_prefix = f"{clean_title}\n\n"
                if len(raw_prefix) <= self._config.max_chars - self._config.min_chars:
                    title_prefix = raw_prefix
                    title_spans = (title_span,)
                else:
                    # Title does not fit within PREPEND budget:
                    # Emit complete title as title chunks obeying max_chars,
                    # then process abstract chunks without title prepending (fallback to OMIT).
                    title_chunks = self._chunk_raw_text(
                        text=document.title,
                        source_span=title_span,
                        is_title=True,
                        pmid=pmid,
                        doi=doi,
                        pmcid=pmcid,
                        journal_title=journal_title,
                        publication_year=publication_year,
                        mesh_terms=mesh_terms,
                        publication_types=publication_types,
                        start_chunk_index=chunk_index,
                        doc_id=document.document_id,
                    )
                    for tc in title_chunks:
                        chunks.append(tc)
                        chunk_index += 1
                    title_prefix = ""
                    title_spans = ()

        # 2. Abstract section handling
        abstract = document.abstract
        if not abstract:
            if (
                not chunks
                and clean_title
                and self._config.title_strategy != TitleContextStrategy.OMIT
            ):
                # Prepend strategy had no abstract to prepend to: emit title as standalone chunk
                title_chunks = self._chunk_raw_text(
                    text=document.title,
                    source_span=title_span,
                    is_title=True,
                    pmid=pmid,
                    doi=doi,
                    pmcid=pmcid,
                    journal_title=journal_title,
                    publication_year=publication_year,
                    mesh_terms=mesh_terms,
                    publication_types=publication_types,
                    start_chunk_index=chunk_index,
                    doc_id=document.document_id,
                )
                chunks.extend(title_chunks)
            for c in chunks:
                self.validate_chunk_spans(document, c)
            return tuple(chunks)

        # Build section groups (greedy small-section merging)
        section_groups = self._group_sections(abstract)

        for group in section_groups:
            group_chunks = self._chunk_section_group(
                group=group,
                abstract=abstract,
                title_prefix=title_prefix,
                title_spans=title_spans,
                doc_id=document.document_id,
                start_chunk_index=chunk_index,
                pmid=pmid,
                doi=doi,
                pmcid=pmcid,
                journal_title=journal_title,
                publication_year=publication_year,
                mesh_terms=mesh_terms,
                publication_types=publication_types,
            )
            for gc in group_chunks:
                chunks.append(gc)
                chunk_index += 1

        for c in chunks:
            self.validate_chunk_spans(document, c)

        return tuple(chunks)

    def _chunk_raw_text(
        self,
        text: str,
        source_span: SourceSpan,
        is_title: bool,
        pmid: str | None,
        doi: str | None,
        pmcid: str | None,
        journal_title: str | None,
        publication_year: int | None,
        mesh_terms: tuple[str, ...],
        publication_types: tuple[str, ...],
        start_chunk_index: int,
        doc_id: str,
    ) -> list[DocumentChunk]:
        """Split a single raw text string (e.g. title) respecting max_chars without truncation."""
        result: list[DocumentChunk] = []
        clean = text.strip()
        if not clean:
            return result

        if len(clean) <= self._config.max_chars:
            meta = ChunkMetadata(
                source_spans=(source_span,),
                is_title_chunk=is_title,
                pmid=pmid,
                doi=doi,
                pmcid=pmcid,
                journal_title=journal_title,
                publication_year=publication_year,
                mesh_terms=mesh_terms,
                publication_types=publication_types,
            )
            chunk_id = f"{doc_id}__v_{self._config.fingerprint}__c{start_chunk_index:03d}"
            result.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    chunk_index=start_chunk_index,
                    text=clean,
                    metadata=meta,
                    character_count=len(clean),
                    word_count=len(clean.split()),
                    estimated_token_count=estimate_tokens(clean),
                    chunker_version=self._config.chunker_version,
                )
            )
            return result

        # Split long title across word boundaries without truncating or fabricating ellipsis
        offset = 0
        idx = start_chunk_index
        text_len = len(clean)

        while offset < text_len:
            # Advance past leading whitespace
            while offset < text_len and clean[offset].isspace():
                offset += 1
            if offset >= text_len:
                break

            remaining = clean[offset:]
            split_len = snap_word_boundary(remaining, self._config.max_chars)
            slice_end = offset + split_len
            slice_text = clean[offset:slice_end].rstrip()
            if not slice_text:
                slice_text = clean[offset:slice_end]

            span_start = offset
            # For the last slice, ensure span_end reaches exactly len(clean)
            span_end = min(offset + split_len, text_len)
            span = SourceSpan(
                source_type=source_span.source_type,
                section_index=source_span.section_index,
                start_char=span_start,
                end_char=span_end,
            )
            meta = ChunkMetadata(
                source_spans=(span,),
                is_title_chunk=is_title,
                is_continuation=(offset > 0),
                pmid=pmid,
                doi=doi,
                pmcid=pmcid,
                journal_title=journal_title,
                publication_year=publication_year,
                mesh_terms=mesh_terms,
                publication_types=publication_types,
            )
            chunk_id = f"{doc_id}__v_{self._config.fingerprint}__c{idx:03d}"
            result.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    chunk_index=idx,
                    text=slice_text,
                    metadata=meta,
                    character_count=len(slice_text),
                    word_count=len(slice_text.split()),
                    estimated_token_count=estimate_tokens(slice_text),
                    chunker_version=self._config.chunker_version,
                )
            )
            idx += 1
            offset = slice_end

        return result

    def _format_section(self, section: AbstractSection) -> str:
        """Format section text with optional label prefix."""
        text = section.text.strip()
        if self._config.preserve_section_labels and section.label and section.label.strip():
            return f"{section.label.strip()}: {text}"
        return text

    def _group_sections(self, abstract: tuple[AbstractSection, ...]) -> list[list[int]]:
        """Group abstract section indices using deterministic small-section merging.

        Semantics:
        - A section may initiate merging only when its formatted text length < min_chars.
        - Consecutive small sections may be greedily merged when the combined formatted
          text remains <= target_chars.
        - Large sections (formatted text length >= min_chars) must retain their own
          section boundary.
        - Do not merge large + large.
        - Do not merge large + small or small + large.
        - Preserve all source spans and section labels for legitimately merged small sections.
        """
        if not self._config.merge_small_sections or len(abstract) <= 1:
            return [[i] for i in range(len(abstract))]

        groups: list[list[int]] = []
        current_small_group: list[int] = []
        current_small_len = 0

        for i, sec in enumerate(abstract):
            formatted_len = len(self._format_section(sec))
            is_small = formatted_len < self._config.min_chars

            if not is_small:
                # Large section: flush any active small group and retain own boundary
                if current_small_group:
                    groups.append(current_small_group)
                    current_small_group = []
                    current_small_len = 0
                groups.append([i])
            else:
                # Small section: initiate or extend small group
                if not current_small_group:
                    current_small_group = [i]
                    current_small_len = formatted_len
                else:
                    candidate_len = current_small_len + 2 + formatted_len
                    if candidate_len <= self._config.target_chars:
                        current_small_group.append(i)
                        current_small_len = candidate_len
                    else:
                        groups.append(current_small_group)
                        current_small_group = [i]
                        current_small_len = formatted_len

        if current_small_group:
            groups.append(current_small_group)

        return groups

    def _chunk_section_group(
        self,
        group: list[int],
        abstract: tuple[AbstractSection, ...],
        title_prefix: str,
        title_spans: tuple[SourceSpan, ...],
        doc_id: str,
        start_chunk_index: int,
        pmid: str | None,
        doi: str | None,
        pmcid: str | None,
        journal_title: str | None,
        publication_year: int | None,
        mesh_terms: tuple[str, ...],
        publication_types: tuple[str, ...],
    ) -> list[DocumentChunk]:
        """Chunk a single section group, handling merged sections or subdivided long sections."""
        # Case A: Merged small sections (or single section) fitting within target/max_chars
        formatted_parts: list[str] = []
        spans: list[SourceSpan] = list(title_spans)
        labels: list[str] = []

        for sec_idx in group:
            sec = abstract[sec_idx]
            formatted_parts.append(self._format_section(sec))
            if sec.label and sec.label.strip():
                labels.append(sec.label.strip())
            spans.append(
                SourceSpan(
                    source_type="abstract",
                    section_index=sec_idx,
                    start_char=0,
                    end_char=len(sec.text),
                )
            )

        combined_text = "\n\n".join(formatted_parts)
        full_chunk_text = f"{title_prefix}{combined_text}".strip()

        # If combined fits within max_chars, emit as a single chunk
        if len(full_chunk_text) <= self._config.max_chars:
            chunk_id = f"{doc_id}__v_{self._config.fingerprint}__c{start_chunk_index:03d}"
            meta = ChunkMetadata(
                source_spans=tuple(spans),
                section_labels=tuple(labels),
                pmid=pmid,
                doi=doi,
                pmcid=pmcid,
                journal_title=journal_title,
                publication_year=publication_year,
                mesh_terms=mesh_terms,
                publication_types=publication_types,
            )
            return [
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    chunk_index=start_chunk_index,
                    text=full_chunk_text,
                    metadata=meta,
                    character_count=len(full_chunk_text),
                    word_count=len(full_chunk_text.split()),
                    estimated_token_count=estimate_tokens(full_chunk_text),
                    chunker_version=self._config.chunker_version,
                )
            ]

        # Case B: Section group exceeds max_chars.
        # If group has multiple sections exceeding max_chars, process each independently
        if len(group) > 1:
            result: list[DocumentChunk] = []
            idx = start_chunk_index
            for sec_idx in group:
                sub_chunks = self._chunk_section_group(
                    group=[sec_idx],
                    abstract=abstract,
                    title_prefix=title_prefix,
                    title_spans=title_spans,
                    doc_id=doc_id,
                    start_chunk_index=idx,
                    pmid=pmid,
                    doi=doi,
                    pmcid=pmcid,
                    journal_title=journal_title,
                    publication_year=publication_year,
                    mesh_terms=mesh_terms,
                    publication_types=publication_types,
                )
                result.extend(sub_chunks)
                idx += len(sub_chunks)
            return result

        # Case C: Single oversized section requiring sentence subdivision with overlap
        sec_idx = group[0]
        sec = abstract[sec_idx]
        return self._subdivide_large_section(
            sec_idx=sec_idx,
            sec=sec,
            title_prefix=title_prefix,
            title_spans=title_spans,
            doc_id=doc_id,
            start_chunk_index=start_chunk_index,
            pmid=pmid,
            doi=doi,
            pmcid=pmcid,
            journal_title=journal_title,
            publication_year=publication_year,
            mesh_terms=mesh_terms,
            publication_types=publication_types,
        )

    def _subdivide_large_section(
        self,
        sec_idx: int,
        sec: AbstractSection,
        title_prefix: str,
        title_spans: tuple[SourceSpan, ...],
        doc_id: str,
        start_chunk_index: int,
        pmid: str | None,
        doi: str | None,
        pmcid: str | None,
        journal_title: str | None,
        publication_year: int | None,
        mesh_terms: tuple[str, ...],
        publication_types: tuple[str, ...],
    ) -> list[DocumentChunk]:
        """Subdivide an oversized section into chunks with sentence overlap under max_chars."""
        result: list[DocumentChunk] = []
        raw_text = sec.text
        label = sec.label.strip() if sec.label else None
        label_prefix = f"{label}: " if (self._config.preserve_section_labels and label) else ""

        sentence_spans = split_sentences_with_spans(raw_text)
        if not sentence_spans:
            sentence_spans = [(0, len(raw_text))]

        # Precompute sentences and their spans
        sentences: list[tuple[str, int, int]] = []
        for s, e in sentence_spans:
            sent_str = raw_text[s:e]
            if sent_str.strip():
                sentences.append((sent_str, s, e))

        if not sentences:
            return result

        prefix = f"{title_prefix}{label_prefix}"
        budget = self._config.max_chars - len(prefix)
        if budget < 50:
            # Fallback if prefix is too long: eliminate label prefix to preserve section content
            prefix = title_prefix
            budget = self._config.max_chars - len(prefix)

        idx = start_chunk_index
        sent_i = 0
        last_chunk_sentences: list[tuple[str, int, int]] = []
        had_snapped_cut = False

        while sent_i < len(sentences):
            current_sentences: list[tuple[str, int, int]] = []
            current_len = 0
            is_continuation = sent_i > 0
            overlap_chars = 0

            # Calculate overlap from preceding chunk if continuation and no snapped cut
            if (
                is_continuation
                and self._config.overlap_sentences > 0
                and last_chunk_sentences
                and not had_snapped_cut
            ):
                num_overlap = min(self._config.overlap_sentences, len(last_chunk_sentences))
                candidate_overlap = last_chunk_sentences[-num_overlap:]
                # Check if overlap allows at least one new sentence
                next_sent_len = len(sentences[sent_i][0])
                overlap_text_len = sum(len(s[0]) + 1 for s in candidate_overlap)
                while candidate_overlap and (overlap_text_len + next_sent_len > budget):
                    candidate_overlap.pop(0)
                    overlap_text_len = sum(len(s[0]) + 1 for s in candidate_overlap)

                if candidate_overlap:
                    current_sentences.extend(candidate_overlap)
                    current_len = overlap_text_len
                    overlap_chars = overlap_text_len

            had_snapped_cut = False

            # Add new sentences while within target_chars and max_chars
            while sent_i < len(sentences):
                sent_str, s_start, s_end = sentences[sent_i]
                added_len = len(sent_str) if not current_sentences else (len(sent_str) + 1)

                if current_len + added_len <= budget:
                    current_sentences.append((sent_str, s_start, s_end))
                    current_len += added_len
                    sent_i += 1
                else:
                    # Next sentence exceeds budget
                    if not current_sentences:
                        # Even single sentence exceeds budget: split across words
                        split_len = snap_word_boundary(sent_str, budget)
                        cut_text = sent_str[:split_len].strip()
                        span = SourceSpan(
                            source_type="abstract",
                            section_index=sec_idx,
                            start_char=s_start,
                            end_char=s_start + split_len,
                        )
                        chunk_text = f"{prefix}{cut_text}"
                        meta = ChunkMetadata(
                            source_spans=title_spans + (span,),
                            section_labels=(label,) if label else (),
                            is_continuation=is_continuation,
                            overlap_chars=0,
                            pmid=pmid,
                            doi=doi,
                            pmcid=pmcid,
                            journal_title=journal_title,
                            publication_year=publication_year,
                            mesh_terms=mesh_terms,
                            publication_types=publication_types,
                        )
                        chunk_id = f"{doc_id}__v_{self._config.fingerprint}__c{idx:03d}"
                        result.append(
                            DocumentChunk(
                                chunk_id=chunk_id,
                                document_id=doc_id,
                                chunk_index=idx,
                                text=chunk_text,
                                metadata=meta,
                                character_count=len(chunk_text),
                                word_count=len(chunk_text.split()),
                                estimated_token_count=estimate_tokens(chunk_text),
                                chunker_version=self._config.chunker_version,
                            )
                        )
                        idx += 1
                        # Update remaining sentence part
                        sentences[sent_i] = (
                            sent_str[split_len:].lstrip(),
                            s_start + split_len,
                            s_end,
                        )
                        had_snapped_cut = True
                    break

            if current_sentences:
                # Emit collected sentences
                content_text = " ".join(s[0] for s in current_sentences)
                chunk_text = f"{prefix}{content_text}".strip()
                min_start = min(s[1] for s in current_sentences)
                max_end = max(s[2] for s in current_sentences)
                section_span = SourceSpan(
                    source_type="abstract",
                    section_index=sec_idx,
                    start_char=min_start,
                    end_char=max_end,
                )
                meta = ChunkMetadata(
                    source_spans=title_spans + (section_span,),
                    section_labels=(label,) if label else (),
                    is_continuation=is_continuation,
                    overlap_chars=overlap_chars,
                    pmid=pmid,
                    doi=doi,
                    pmcid=pmcid,
                    journal_title=journal_title,
                    publication_year=publication_year,
                    mesh_terms=mesh_terms,
                    publication_types=publication_types,
                )
                chunk_id = f"{doc_id}__v_{self._config.fingerprint}__c{idx:03d}"
                result.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=doc_id,
                        chunk_index=idx,
                        text=chunk_text,
                        metadata=meta,
                        character_count=len(chunk_text),
                        word_count=len(chunk_text.split()),
                        estimated_token_count=estimate_tokens(chunk_text),
                        chunker_version=self._config.chunker_version,
                    )
                )
                idx += 1
                last_chunk_sentences = current_sentences

        return result

    def chunk_documents(
        self,
        documents: Iterable[BiomedicalDocument],
    ) -> Iterator[DocumentChunk]:
        """Stream chunks across an iterable of documents.

        Yields chunks document-by-document in the exact iteration order provided by the caller.
        """
        for doc in documents:
            yield from self.chunk_document(doc)

    def chunk_corpus(
        self,
        corpus: DocumentCorpus,
    ) -> Iterator[DocumentChunk]:
        """Stream chunks across a DocumentCorpus in guaranteed lexicographical document_id order.

        Uses DocumentCorpus.iter_documents() to achieve O(1) memory streaming while
        enforcing strict deterministic global ordering.
        """
        for doc in corpus.iter_documents():
            yield from self.chunk_document(doc)

    def validate_chunk_spans(
        self,
        document: BiomedicalDocument,
        chunk: DocumentChunk,
    ) -> None:
        """Enforce strict source span boundary invariants against the canonical document.

        Invariants:
        - title span: 0 <= start <= end <= len(document.title)
        - abstract span: 0 <= start <= end <= len(document.abstract[section_index].text)
        """
        for span in chunk.metadata.source_spans:
            if span.source_type == "title":
                title_len = len(document.title)
                if span.section_index is not None:
                    raise ChunkingError(
                        f"Chunk {chunk.chunk_id} has title span with non-None section_index: "
                        f"{span.section_index}"
                    )
                if not (0 <= span.start_char <= span.end_char <= title_len):
                    raise ChunkingError(
                        f"Chunk {chunk.chunk_id} violates title span invariant: "
                        f"0 <= {span.start_char} <= {span.end_char} <= {title_len}"
                    )
            elif span.source_type == "abstract":
                if span.section_index is None:
                    raise ChunkingError(
                        f"Chunk {chunk.chunk_id} has abstract span with None section_index"
                    )
                if not (0 <= span.section_index < len(document.abstract)):
                    raise ChunkingError(
                        f"Chunk {chunk.chunk_id} section_index {span.section_index} "
                        f"out of range [0, {len(document.abstract)})"
                    )
                sec_len = len(document.abstract[span.section_index].text)
                if not (0 <= span.start_char <= span.end_char <= sec_len):
                    raise ChunkingError(
                        f"Chunk {chunk.chunk_id} violates abstract span invariant: "
                        f"0 <= {span.start_char} <= {span.end_char} <= {sec_len}"
                    )

    _validate_chunk_spans = validate_chunk_spans
