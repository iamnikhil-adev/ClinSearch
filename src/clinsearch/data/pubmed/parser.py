"""PubMed XML parser converting raw EFetch payloads to canonical BiomedicalDocument models.

Strictly provider-specific and decoupled from downstream retrieval or storage logic.
Operates completely offline without network, filesystem, or environment dependencies.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from clinsearch.data.models import (
    AbstractSection,
    Author,
    BiomedicalDocument,
    DocumentIdentifiers,
    Journal,
    Provenance,
    PublicationDate,
    SubjectDescriptor,
    generate_document_id,
)
from clinsearch.data.pubmed.exceptions import (
    PubMedParseError,
    PubMedRecordParseError,
)
from clinsearch.data.pubmed.models import RawPubMedResponse

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_YEAR_RE = re.compile(r"\b(1[89]\d\d|20\d\d|2100)\b")


def _extract_text(node: ET.Element | None) -> str:
    """Extract recursive text from an XML element, collapsing whitespace runs.

    Preserves nested markup content (e.g. <b>, <i>, <sub>, <sup>) while avoiding
    unwanted XML indentation and newline characters.
    """
    if node is None:
        return ""
    text = "".join(node.itertext())
    return " ".join(text.split())


class ParsedRecordFailure(BaseModel):
    """Failure details for an individual unparseable PubMed record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pmid: str | None = Field(default=None, description="PMID of the failed record if available.")
    reason: str = Field(description="Safe, concise description of failure reason.")


class ParsedBatch(BaseModel):
    """Result of parsing an XML batch with record-level fault tolerance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: tuple[BiomedicalDocument, ...] = Field(
        default=(), description="Successfully parsed canonical documents."
    )
    failures: tuple[ParsedRecordFailure, ...] = Field(
        default=(), description="Records within this batch that failed parsing."
    )


class PubMedArticleParser:
    """Offline XML parser converting PubMed EFetch responses to BiomedicalDocuments."""

    def parse_batch(self, xml_source: bytes | str | RawPubMedResponse) -> ParsedBatch:
        """Parse raw PubMed XML into a ParsedBatch containing documents and failures.

        Parameters
        ----------
        xml_source : bytes | str | RawPubMedResponse
            Raw XML content as bytes, UTF-8 string, or a RawPubMedResponse value object.

        Returns
        -------
        ParsedBatch
            Validated documents and any record-level parse failures.

        Raises
        ------
        PubMedParseError
            If XML is malformed, root element is unsupported, or type is invalid.
        """
        xml_bytes = self._coerce_to_bytes(xml_source)
        root = self._parse_xml_root(xml_bytes)

        if root.tag == "PubmedArticleSet":
            article_elements = root.findall("PubmedArticle")
        elif root.tag == "PubmedArticle":
            article_elements = [root]
        else:
            raise PubMedParseError(
                f"Unsupported XML root element '<{root.tag}>'. "
                "Expected '<PubmedArticleSet>' or '<PubmedArticle>'."
            )

        documents: list[BiomedicalDocument] = []
        failures: list[ParsedRecordFailure] = []

        for elem in article_elements:
            try:
                doc = self.parse_article_element(elem)
                documents.append(doc)
            except PubMedRecordParseError as exc:
                failures.append(ParsedRecordFailure(pmid=exc.pmid, reason=exc.reason))

        return ParsedBatch(
            documents=tuple(documents),
            failures=tuple(failures),
        )

    def parse(self, xml_source: bytes | str | RawPubMedResponse) -> list[BiomedicalDocument]:
        """Parse raw PubMed XML into a list of canonical BiomedicalDocument models.

        Parameters
        ----------
        xml_source : bytes | str | RawPubMedResponse
            Raw XML content as bytes, UTF-8 string, or a RawPubMedResponse value object.

        Returns
        -------
        list[BiomedicalDocument]
            Sequence of validated, canonical biomedical documents.

        Raises
        ------
        PubMedParseError
            If XML is malformed, root element is unsupported, or type is invalid.
        PubMedRecordParseError
            If an individual article violates required schemas or cannot be parsed.
        """
        batch = self.parse_batch(xml_source)
        if batch.failures:
            first_failure = batch.failures[0]
            raise PubMedRecordParseError(
                reason=first_failure.reason,
                pmid=first_failure.pmid,
            )
        return list(batch.documents)

    def parse_article_element(self, article: ET.Element) -> BiomedicalDocument:
        """Parse a single <PubmedArticle> XML element into a BiomedicalDocument.

        Parameters
        ----------
        article : ET.Element
            The <PubmedArticle> element node.

        Returns
        -------
        BiomedicalDocument
            The validated domain model instance.

        Raises
        ------
        PubMedRecordParseError
            If mandatory fields are missing or domain constraints fail.
        """
        # 1. Extract PMID (Mandatory)
        pmid = self._extract_pmid(article)

        # 2. Extract Document Identifiers & Provider Metadata
        identifiers, id_meta = self._extract_identifiers(article, pmid)

        # 3. Extract Title (ArticleTitle -> VernacularTitle fallback)
        title = self._extract_title(article, pmid)

        # 4. Extract Abstract Sections
        abstract = self._extract_abstract(article)

        # 5. Extract Authors
        authors = self._extract_authors(article, pmid)

        # 6. Extract Journal & Pagination
        journal, journal_meta = self._extract_journal(article)

        # 7. Extract Publication Date & Status
        pub_date, date_meta = self._extract_pub_date(article, pmid)

        # 8. Extract Subject Descriptors (MeSH + Keywords)
        subjects, mesh_meta = self._extract_subjects(article)

        # 9. Extract Language
        language, lang_meta = self._extract_language(article)

        # 10. Extract Publication Types
        publication_types = self._extract_publication_types(article)

        # 11. Assemble Provenance Telemetry
        metadata: dict[str, Any] = {}
        metadata.update(id_meta)
        metadata.update(journal_meta)
        metadata.update(date_meta)
        metadata.update(mesh_meta)
        metadata.update(lang_meta)

        source_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        provenance = Provenance(
            source="pubmed",
            source_url=source_url,
            metadata=metadata,
        )

        # 12. Construct Canonical Aggregate Model
        try:
            document_id = generate_document_id(identifiers, source="pubmed")
            return BiomedicalDocument(
                document_id=document_id,
                identifiers=identifiers,
                title=title,
                abstract=abstract,
                authors=authors,
                journal=journal,
                publication_date=pub_date,
                subjects=subjects,
                language=language,
                publication_types=publication_types,
                provenance=provenance,
            )
        except (ValueError, ValidationError) as exc:
            raise PubMedRecordParseError(
                f"Domain model validation failed: {exc}",
                pmid=pmid,
            ) from exc

    # -------------------------------------------------------------------------
    # Helper Extraction Methods
    # -------------------------------------------------------------------------

    def _coerce_to_bytes(self, xml_source: bytes | str | RawPubMedResponse) -> bytes:
        if isinstance(xml_source, RawPubMedResponse):
            return xml_source.raw_content
        if isinstance(xml_source, str):
            return xml_source.encode("utf-8")
        if isinstance(xml_source, bytes):
            return xml_source
        raise PubMedParseError(
            f"Unsupported XML source type '{type(xml_source).__name__}'. "
            "Expected bytes, str, or RawPubMedResponse."
        )

    def _parse_xml_root(self, xml_bytes: bytes) -> ET.Element:
        try:
            return ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            raise PubMedParseError(f"Malformed XML payload: {exc}") from exc

    def _extract_pmid(self, article: ET.Element) -> str:
        pmid_node = article.find(".//MedlineCitation/PMID")
        raw_pmid = _extract_text(pmid_node)
        if not raw_pmid:
            # Fallback to ArticleIdList
            alt_node = article.find(".//PubmedData/ArticleIdList/ArticleId[@IdType='pubmed']")
            raw_pmid = _extract_text(alt_node)

        if not raw_pmid:
            raise PubMedRecordParseError(
                "Missing mandatory PubMed identifier (PMID).",
                pmid=None,
            )
        return raw_pmid

    def _extract_identifiers(
        self, article: ET.Element, pmid: str
    ) -> tuple[DocumentIdentifiers, dict[str, Any]]:
        meta: dict[str, Any] = {}
        other_ids: dict[str, str] = {}

        candidate_doi: str | None = None
        candidate_pmc: str | None = None
        candidate_pii: str | None = None

        # Generic inspection of ArticleIdList
        for id_elem in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = (id_elem.get("IdType") or "").strip().lower()
            val = _extract_text(id_elem)
            if not val:
                continue

            if id_type == "doi":
                if not candidate_doi:
                    candidate_doi = val
            elif id_type == "pmc":
                if not candidate_pmc:
                    candidate_pmc = val
            elif id_type == "pii":
                if not candidate_pii:
                    candidate_pii = val
            elif id_type != "pubmed":
                other_ids[id_type] = val

        # Fallback for DOI from ELocationID
        if not candidate_doi:
            eloc_doi = article.find(".//MedlineCitation/Article/ELocationID[@EIdType='doi']")
            if eloc_doi is not None:
                candidate_doi = _extract_text(eloc_doi) or None

        # Fallback for PII from ELocationID
        if not candidate_pii:
            eloc_pii = article.find(".//MedlineCitation/Article/ELocationID[@EIdType='pii']")
            if eloc_pii is not None:
                candidate_pii = _extract_text(eloc_pii) or None

        if candidate_pii:
            meta["pii"] = candidate_pii
        if other_ids:
            meta["article_ids"] = other_ids

        try:
            identifiers = DocumentIdentifiers(
                pmid=pmid,
                doi=candidate_doi,
                pmcid=candidate_pmc,
                provider_id=None,
            )
        except (ValueError, ValidationError) as exc:
            raise PubMedRecordParseError(
                f"Failed to validate document identifiers: {exc}",
                pmid=pmid,
            ) from exc

        return identifiers, meta

    def _extract_title(self, article: ET.Element, pmid: str) -> str:
        title_node = article.find(".//MedlineCitation/Article/ArticleTitle")
        title = _extract_text(title_node)

        if not title:
            # Fallback to VernacularTitle
            vernacular_node = article.find(".//MedlineCitation/Article/VernacularTitle")
            title = _extract_text(vernacular_node)

        if not title:
            raise PubMedRecordParseError(
                "Record lacks required title "
                "(both ArticleTitle and VernacularTitle absent or blank).",
                pmid=pmid,
            )
        return title

    def _extract_abstract(self, article: ET.Element) -> tuple[AbstractSection, ...]:
        abstract_node = article.find(".//MedlineCitation/Article/Abstract")
        if abstract_node is None:
            return ()

        sections: list[AbstractSection] = []
        for text_elem in abstract_node.findall("AbstractText"):
            # Label attribute takes precedence over NlmCategory attribute
            raw_label = text_elem.get("Label") or text_elem.get("NlmCategory")
            label = raw_label.strip() if (raw_label and raw_label.strip()) else None

            text = _extract_text(text_elem)
            if text:
                sections.append(AbstractSection(label=label, text=text))

        return tuple(sections)

    def _extract_authors(self, article: ET.Element, pmid: str) -> tuple[Author, ...]:
        author_list_node = article.find(".//MedlineCitation/Article/AuthorList")
        if author_list_node is None:
            return ()

        authors: list[Author] = []
        for author_elem in author_list_node.findall("Author"):
            # Affiliations
            affiliations = tuple(
                _extract_text(aff)
                for aff in author_elem.findall(".//AffiliationInfo/Affiliation")
                if _extract_text(aff)
            )

            # ORCID identifier
            orcid: str | None = None
            for ident in author_elem.findall("Identifier"):
                source = (ident.get("Source") or "").strip().lower()
                ident_val = _extract_text(ident)
                if "orcid" in source or "orcid.org" in ident_val.lower():
                    orcid = ident_val
                    break

            # Collective Name
            collective_elem = author_elem.find("CollectiveName")
            collective_name = _extract_text(collective_elem) or None
            if collective_name:
                try:
                    authors.append(
                        Author(
                            collective_name=collective_name,
                            affiliations=affiliations,
                            orcid=orcid,
                        )
                    )
                except (ValueError, ValidationError) as exc:
                    raise PubMedRecordParseError(
                        f"Failed to validate collective author '{collective_name}': {exc}",
                        pmid=pmid,
                    ) from exc
                continue

            # Individual Author Name Parts
            family_name = _extract_text(author_elem.find("LastName")) or None
            given_name = _extract_text(author_elem.find("ForeName")) or None
            initials = _extract_text(author_elem.find("Initials")) or None

            # Skip empty author element if all name components are missing
            if not any((family_name, given_name, initials)):
                continue

            try:
                authors.append(
                    Author(
                        family_name=family_name,
                        given_name=given_name,
                        initials=initials,
                        affiliations=affiliations,
                        orcid=orcid,
                    )
                )
            except (ValueError, ValidationError) as exc:
                raise PubMedRecordParseError(
                    f"Failed to validate author name parts ({family_name}, {given_name}): {exc}",
                    pmid=pmid,
                ) from exc

        return tuple(authors)

    def _extract_journal(self, article: ET.Element) -> tuple[Journal | None, dict[str, Any]]:
        journal_elem = article.find(".//MedlineCitation/Article/Journal")
        if journal_elem is None:
            return None, {}

        meta: dict[str, Any] = {}

        title = _extract_text(journal_elem.find("Title"))
        iso_abbreviation = _extract_text(journal_elem.find("ISOAbbreviation")) or None

        # Fallback to ISOAbbreviation if Title is absent
        if not title and iso_abbreviation:
            title = iso_abbreviation

        # If journal element contains neither title nor abbreviation, treat as None
        if not title:
            return None, {}

        volume = _extract_text(journal_elem.find(".//JournalIssue/Volume")) or None
        issue = _extract_text(journal_elem.find(".//JournalIssue/Issue")) or None

        # Pagination strictly from MedlinePgn; never ELocationID
        pages = (
            _extract_text(article.find(".//MedlineCitation/Article/Pagination/MedlinePgn")) or None
        )

        # ISSN and ISSNType
        issn_elem = journal_elem.find("ISSN")
        issn = _extract_text(issn_elem) or None
        if issn_elem is not None:
            issn_type = (issn_elem.get("IssnType") or "").strip()
            if issn_type:
                meta["issn_type"] = issn_type

        # Linking ISSN
        issn_linking_elem = article.find(".//MedlineCitation/MedlineJournalInfo/ISSNLinking")
        issn_linking = _extract_text(issn_linking_elem) or None
        if issn_linking:
            meta["issn_linking"] = issn_linking

        journal = Journal(
            title=title,
            iso_abbreviation=iso_abbreviation,
            issn=issn,
            volume=volume,
            issue=issue,
            pages=pages,
        )
        return journal, meta

    def _extract_pub_date(
        self, article: ET.Element, pmid: str
    ) -> tuple[PublicationDate, dict[str, Any]]:
        meta: dict[str, Any] = {}

        # Capture publication status
        pub_status_elem = article.find(".//PubmedData/PublicationStatus")
        pub_status = _extract_text(pub_status_elem) or None
        if pub_status:
            meta["publication_status"] = pub_status

        # Capture history dates
        history: dict[str, str] = {}
        for h_date in article.findall(".//PubmedData/History/PubMedPubDate"):
            status = (h_date.get("PubStatus") or "").strip()
            y = _extract_text(h_date.find("Year"))
            m = _extract_text(h_date.find("Month"))
            d = _extract_text(h_date.find("Day"))
            if status and y:
                history[status] = f"{y}-{m or '01'}-{d or '01'}"
        if history:
            meta["history_dates"] = history

        # Extract primary publication date from JournalIssue/PubDate
        pub_date_node = article.find(".//MedlineCitation/Article/Journal/JournalIssue/PubDate")
        year: int | None = None
        month: int | None = None
        day: int | None = None
        raw_date: str | None = None

        if pub_date_node is not None:
            medline_date_elem = pub_date_node.find("MedlineDate")
            if medline_date_elem is not None:
                raw_medline = _extract_text(medline_date_elem)
                if raw_medline:
                    raw_date = raw_medline
                    match = _YEAR_RE.search(raw_medline)
                    if match:
                        year = int(match.group(1))

            season_elem = pub_date_node.find("Season")
            if season_elem is not None:
                raw_season = _extract_text(season_elem)
                if raw_season:
                    raw_date = raw_season

            year_elem = pub_date_node.find("Year")
            if year_elem is not None and year is None:
                raw_y = _extract_text(year_elem)
                if raw_y and raw_y.isdigit():
                    year = int(raw_y)

            month_elem = pub_date_node.find("Month")
            if month_elem is not None:
                month = self._parse_month_str(_extract_text(month_elem))

            day_elem = pub_date_node.find("Day")
            if day_elem is not None:
                raw_d = _extract_text(day_elem)
                if raw_d and raw_d.isdigit():
                    day = int(raw_d)

        # Fallback: ArticleDate (Electronic)
        if year is None:
            art_date = article.find(".//MedlineCitation/Article/ArticleDate")
            if art_date is not None:
                raw_y = _extract_text(art_date.find("Year"))
                if raw_y and raw_y.isdigit():
                    year = int(raw_y)
                    month = self._parse_month_str(_extract_text(art_date.find("Month")))
                    raw_d = _extract_text(art_date.find("Day"))
                    day = int(raw_d) if (raw_d and raw_d.isdigit()) else None

        if year is None:
            raise PubMedRecordParseError(
                "Unable to extract valid publication year from record.",
                pmid=pmid,
            )

        # Enforce canonical rule: day cannot exist without month
        if month is None and day is not None:
            day = None

        try:
            publication_date = PublicationDate(
                year=year,
                month=month,
                day=day,
                raw_date=raw_date,
            )
        except (ValueError, ValidationError) as exc:
            raise PubMedRecordParseError(
                f"Invalid publication calendar date (year={year}, month={month}, day={day}): {exc}",
                pmid=pmid,
            ) from exc

        return publication_date, meta

    def _parse_month_str(self, month_text: str | None) -> int | None:
        if not month_text:
            return None
        clean = month_text.strip().lower()
        if clean.isdigit():
            val = int(clean)
            return val if 1 <= val <= 12 else None
        return _MONTH_MAP.get(clean)

    def _extract_subjects(
        self, article: ET.Element
    ) -> tuple[tuple[SubjectDescriptor, ...], dict[str, Any]]:
        meta: dict[str, Any] = {}
        subjects: list[SubjectDescriptor] = []
        qualifier_major_topics: dict[str, list[str]] = {}

        # 1. MeSH Headings
        for heading in article.findall(".//MedlineCitation/MeshHeadingList/MeshHeading"):
            desc_elem = heading.find("DescriptorName")
            if desc_elem is None:
                continue
            term = _extract_text(desc_elem)
            if not term:
                continue

            # Major topic is based ONLY on DescriptorName MajorTopicYN == "Y"
            is_major = (desc_elem.get("MajorTopicYN") or "N").strip().upper() == "Y"

            qualifiers: list[str] = []
            qual_majors: list[str] = []
            for qual_elem in heading.findall("QualifierName"):
                q_text = _extract_text(qual_elem)
                if not q_text:
                    continue
                qualifiers.append(q_text)
                if (qual_elem.get("MajorTopicYN") or "N").strip().upper() == "Y":
                    qual_majors.append(q_text)

            if qual_majors:
                qualifier_major_topics[term] = qual_majors

            subjects.append(
                SubjectDescriptor(
                    term=term,
                    qualifiers=tuple(qualifiers),
                    is_major_topic=is_major,
                    descriptor_type="mesh",
                )
            )

        if qualifier_major_topics:
            meta["mesh_qualifier_major_topics"] = qualifier_major_topics

        # 2. Author Keywords
        for kw_elem in article.findall(".//MedlineCitation/KeywordList/Keyword"):
            kw_text = _extract_text(kw_elem)
            if not kw_text:
                continue
            is_major = (kw_elem.get("MajorTopicYN") or "N").strip().upper() == "Y"
            subjects.append(
                SubjectDescriptor(
                    term=kw_text,
                    is_major_topic=is_major,
                    descriptor_type="keyword",
                )
            )

        return tuple(subjects), meta

    def _extract_language(self, article: ET.Element) -> tuple[str | None, dict[str, Any]]:
        meta: dict[str, Any] = {}
        langs: list[str] = []

        for lang_elem in article.findall(".//MedlineCitation/Article/Language"):
            text = _extract_text(lang_elem)
            if text:
                langs.append(text.lower())

        if not langs:
            return None, meta

        if len(langs) == 1:
            return langs[0], meta

        # Deterministic first-language policy; preserve all in metadata
        meta["languages"] = langs
        return langs[0], meta

    def _extract_publication_types(self, article: ET.Element) -> tuple[str, ...]:
        types: list[str] = []
        for pt_elem in article.findall(
            ".//MedlineCitation/Article/PublicationTypeList/PublicationType"
        ):
            pt = _extract_text(pt_elem)
            if pt:
                types.append(pt)
        return tuple(types)
