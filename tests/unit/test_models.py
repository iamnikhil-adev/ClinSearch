"""Unit tests for biomedical document domain models."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from clinsearch.data import (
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

# =====================================================================
# 1 & 2. Complete and Minimal Valid Documents
# =====================================================================


def test_complete_valid_document() -> None:
    """Verify instantiation of a fully-populated BiomedicalDocument."""
    identifiers = DocumentIdentifiers(
        pmid="34123456",
        pmcid="PMC8123456",
        doi="10.1056/nejmoa2100000",
    )
    doc_id = generate_document_id(identifiers, source="pubmed")

    doc = BiomedicalDocument(
        document_id=doc_id,
        identifiers=identifiers,
        title="Genomic Landscape of Pediatric Leukemia",
        abstract=(
            AbstractSection(label="BACKGROUND", text="Pediatric leukemias have distinct drivers."),
            AbstractSection(label="METHODS", text="Whole genome sequencing was performed."),
            AbstractSection(label="RESULTS", text="Novel actionable fusions were identified."),
        ),
        authors=(
            Author(
                family_name="Smith", given_name="Jane", affiliations=("Harvard Medical School",)
            ),
            Author(collective_name="Pediatric Oncology Consortium"),
        ),
        journal=Journal(
            title="New England Journal of Medicine",
            iso_abbreviation="N Engl J Med",
            issn="0028-4793",
            volume="385",
            issue="12",
            pages="1101-1110",
        ),
        publication_date=PublicationDate(year=2021, month=9, day=16),
        subjects=(
            SubjectDescriptor(
                term="Precursor Cell Lymphoblastic Leukemia-Lymphoma",
                qualifiers=("genetics", "mortality"),
                is_major_topic=True,
                descriptor_type="mesh",
            ),
        ),
        language="en",
        publication_types=("Journal Article", "Clinical Trial"),
        provenance=Provenance(
            source="pubmed",
            source_url="https://pubmed.ncbi.nlm.nih.gov/34123456/",
            metadata={"fetch_batch": 1},
        ),
    )

    assert doc.document_id == "clinsearch:pmid:34123456"
    assert doc.title == "Genomic Landscape of Pediatric Leukemia"
    assert len(doc.abstract) == 3
    assert len(doc.authors) == 2
    assert doc.journal is not None
    assert doc.journal.title == "New England Journal of Medicine"
    assert doc.publication_date.iso_date == "2021-09-16"
    assert doc.language == "en"
    assert doc.publication_types == ("Journal Article", "Clinical Trial")
    assert doc.provenance.source == "pubmed"


def test_minimal_valid_document() -> None:
    """Verify minimal valid document with only required fields and empty defaults."""
    identifiers = DocumentIdentifiers(provider_id="doc-xyz")
    doc_id = generate_document_id(identifiers, source="internal")

    doc = BiomedicalDocument(
        document_id=doc_id,
        identifiers=identifiers,
        title="Case Study in Clinical Practice",
        publication_date=PublicationDate(year=2023),
        provenance=Provenance(source="internal"),
    )

    assert doc.document_id == "clinsearch:provider:internal:doc-xyz"
    assert doc.title == "Case Study in Clinical Practice"
    assert doc.abstract == ()
    assert doc.authors == ()
    assert doc.journal is None
    assert doc.subjects == ()
    assert doc.language is None
    assert doc.publication_types == ()


# =====================================================================
# 3. PMID Validation and Normalization
# =====================================================================


def test_pmid_standard_and_long_digits() -> None:
    """Verify standard, >8-digit, and >10-digit PMIDs without artificial digit ceiling."""
    id1 = DocumentIdentifiers(pmid="12345678")
    assert id1.pmid == "12345678"

    id2 = DocumentIdentifiers(pmid="3987654321")
    assert id2.pmid == "3987654321"

    id3 = DocumentIdentifiers(pmid="1234567890123")
    assert id3.pmid == "1234567890123"


def test_pmid_prefix_and_whitespace_stripping() -> None:
    """Verify case-insensitive prefix removal and whitespace handling."""
    id1 = DocumentIdentifiers(pmid="  PMID: 34123456  ")
    assert id1.pmid == "34123456"

    id2 = DocumentIdentifiers(pmid="pmid:9876")
    assert id2.pmid == "9876"


@pytest.mark.parametrize(
    "invalid_pmid",
    [
        "0",
        "-123",
        "abc",
        "PMID:0",
        "01234",  # Leading zero
        "123.45",
        "123-456",
    ],
)
def test_pmid_rejections(invalid_pmid: str) -> None:
    """Verify rejection of zero, negative, alphabetic, leading-zero, or malformed PMIDs."""
    with pytest.raises(ValidationError):
        DocumentIdentifiers(pmid=invalid_pmid)


def test_pmid_empty_becomes_none() -> None:
    """Verify empty or whitespace-only PMID string coerces to None."""
    ids = DocumentIdentifiers(pmid="   ", doi="10.1000/182")
    assert ids.pmid is None


# =====================================================================
# 4. PMCID Validation and Normalization
# =====================================================================


def test_pmcid_valid_and_case_normalization() -> None:
    """Verify PMCID normalization to uppercase PMC and arbitrary digit length."""
    id1 = DocumentIdentifiers(pmcid="pmc12345")
    assert id1.pmcid == "PMC12345"

    id2 = DocumentIdentifiers(pmcid="PMC9876543210")
    assert id2.pmcid == "PMC9876543210"

    id3 = DocumentIdentifiers(pmcid="  pmc001234  ")
    assert id3.pmcid == "PMC001234"


@pytest.mark.parametrize(
    "invalid_pmcid",
    [
        "PMC",  # Missing numeric suffix
        "PMX12345",  # Malformed prefix
        "PMC-12345",  # Hyphenated
        "12345",  # Missing PMC prefix
    ],
)
def test_pmcid_rejections(invalid_pmcid: str) -> None:
    """Verify rejection of malformed PMCIDs."""
    with pytest.raises(ValidationError):
        DocumentIdentifiers(pmcid=invalid_pmcid)


# =====================================================================
# 5. DOI Validation and Normalization
# =====================================================================


def test_doi_valid_and_url_prefix_removal() -> None:
    """Verify DOI normalization, lowercase conversion, and URL stripping."""
    id1 = DocumentIdentifiers(doi="10.1056/NEJMoa2100000")
    assert id1.doi == "10.1056/nejmoa2100000"

    id2 = DocumentIdentifiers(doi="https://doi.org/10.1016/S0140-6736(20)30183-5")
    assert id2.doi == "10.1016/s0140-6736(20)30183-5"

    id3 = DocumentIdentifiers(doi="http://dx.doi.org/10.1186/s13059-020-02133-w")
    assert id3.doi == "10.1186/s13059-020-02133-w"

    id4 = DocumentIdentifiers(doi="doi:10.1038/s41586-020-2003-8")
    assert id4.doi == "10.1038/s41586-020-2003-8"


@pytest.mark.parametrize(
    "invalid_doi",
    [
        "not_a_doi",
        "11.1000/182",
        "http://invalid.url/test",
    ],
)
def test_doi_rejections(invalid_doi: str) -> None:
    """Verify rejection of malformed DOI strings."""
    with pytest.raises(ValidationError):
        DocumentIdentifiers(doi=invalid_doi)


# =====================================================================
# 6. Compound Identifier Requirement
# =====================================================================


def test_document_identifiers_requires_at_least_one() -> None:
    """Verify DocumentIdentifiers raises ValidationError when all values are None."""
    with pytest.raises(ValidationError):
        DocumentIdentifiers()

    with pytest.raises(ValidationError):
        DocumentIdentifiers(pmid="  ", pmcid="", doi=None, provider_id="  ")


# =====================================================================
# 7. Document Identity Semantics and Precedence
# =====================================================================


def test_document_id_precedence() -> None:
    """Verify deterministic precedence rule for document_id generation."""
    # 1. PMID takes precedence
    ids_all = DocumentIdentifiers(
        pmid="12345", pmcid="PMC67890", doi="10.1000/182", provider_id="prov-1"
    )
    assert generate_document_id(ids_all, source="pubmed") == "clinsearch:pmid:12345"

    # 2. PMCID takes precedence when PMID is absent
    ids_no_pmid = DocumentIdentifiers(pmcid="PMC67890", doi="10.1000/182", provider_id="prov-1")
    assert generate_document_id(ids_no_pmid, source="pmc") == "clinsearch:pmcid:PMC67890"

    # 3. DOI takes precedence when PMID and PMCID are absent
    ids_doi_only = DocumentIdentifiers(doi="10.1000/182", provider_id="prov-1")
    assert generate_document_id(ids_doi_only, source="crossref") == "clinsearch:doi:10.1000/182"

    # 4. Fallback to provider_id
    ids_provider_only = DocumentIdentifiers(provider_id="prov-1")
    assert (
        generate_document_id(ids_provider_only, source="biorxiv")
        == "clinsearch:provider:biorxiv:prov-1"
    )


def test_document_id_determinism_and_boundaries() -> None:
    """Verify deterministic reproducibility and M1.1 entity resolution boundary."""
    ids_a = DocumentIdentifiers(pmid="55555", doi="10.1000/abc")
    ids_b = DocumentIdentifiers(pmid="55555", doi="10.1000/abc")

    # Identical inputs yield identical IDs
    assert generate_document_id(ids_a, "pubmed") == generate_document_id(ids_b, "pubmed")

    # Different inputs yield different IDs
    ids_diff = DocumentIdentifiers(pmid="99999")
    assert generate_document_id(ids_a, "pubmed") != generate_document_id(ids_diff, "pubmed")

    # Distinct records (PMID+DOI vs DOI-only) produce different IDs at M1.1
    # Illustrates that cross-source reconciliation is reserved for M1.6
    rec_with_pmid = DocumentIdentifiers(pmid="55555", doi="10.1000/shared")
    rec_doi_only = DocumentIdentifiers(doi="10.1000/shared")

    id_pmid = generate_document_id(rec_with_pmid, "pubmed")
    id_doi = generate_document_id(rec_doi_only, "publisher")

    assert id_pmid == "clinsearch:pmid:55555"
    assert id_doi == "clinsearch:doi:10.1000/shared"
    assert id_pmid != id_doi


# =====================================================================
# 8. Author Validation and Display Name
# =====================================================================


def test_author_variations() -> None:
    """Verify author validity with partial names, mononyms, and collective groups."""
    # Surname only
    a1 = Author(family_name="Watson")
    assert a1.display_name == "Watson"

    # Given name only
    a2 = Author(given_name="Galen")
    assert a2.display_name == "Galen"

    # Initials only
    a3 = Author(initials="J.K.")
    assert a3.display_name == "J.K."

    # Collective name only
    a4 = Author(collective_name="RECOVERY Collaborative Group")
    assert a4.display_name == "RECOVERY Collaborative Group"

    # Complete individual
    a5 = Author(
        family_name="Turing",
        given_name="Alan",
        initials="A.M.",
        affiliations=("University of Manchester",),
        orcid="0000-0002-1825-0097",
    )
    assert a5.display_name == "Turing, Alan"
    assert a5.affiliations == ("University of Manchester",)


def test_author_missing_all_names_rejected() -> None:
    """Verify rejection when all four name components are absent."""
    with pytest.raises(ValidationError):
        Author(orcid="0000-0002-1825-0097")

    with pytest.raises(ValidationError):
        Author(family_name="  ", given_name=None, collective_name="")


# =====================================================================
# 9. ORCID Validation
# =====================================================================


def test_orcid_normalization_and_checksum_x() -> None:
    """Verify URL prefix stripping, standard formatting, and X checksum."""
    a1 = Author(family_name="Doe", orcid="https://orcid.org/0000-0002-1825-0097")
    assert a1.orcid == "0000-0002-1825-0097"

    a2 = Author(family_name="Doe", orcid="0000-0001-2345-678X")
    assert a2.orcid == "0000-0001-2345-678X"


@pytest.mark.parametrize(
    "invalid_orcid",
    [
        "0000-0002-1825-009",  # Too short
        "0000000218250097",  # Missing hyphens
        "0000-0002-1825-009Y",  # Invalid checksum letter
        "not_an_orcid",
    ],
)
def test_orcid_rejections(invalid_orcid: str) -> None:
    """Verify rejection of malformed ORCID strings."""
    with pytest.raises(ValidationError):
        Author(family_name="Doe", orcid=invalid_orcid)


# =====================================================================
# 10. Publication Date and Calendar Validation
# =====================================================================


def test_publication_date_components_and_iso() -> None:
    """Verify normalized date components, raw fallback, and iso_date string."""
    d1 = PublicationDate(year=2024)
    assert d1.iso_date == "2024"
    assert d1.month is None
    assert d1.day is None

    d2 = PublicationDate(year=2024, month=5)
    assert d2.iso_date == "2024-05"

    d3 = PublicationDate(year=2024, month=5, day=15)
    assert d3.iso_date == "2024-05-15"

    # Raw date preserves unparsed text without fabrication
    d4 = PublicationDate(year=2023, raw_date="Summer 2023")
    assert d4.year == 2023
    assert d4.month is None
    assert d4.raw_date == "Summer 2023"


def test_publication_date_calendar_validation() -> None:
    """Verify real calendar limits and leap year handling."""
    # Leap year: Feb 29 2024 is valid
    d_leap = PublicationDate(year=2024, month=2, day=29)
    assert d_leap.iso_date == "2024-02-29"

    # Non-leap year: Feb 29 2023 is invalid
    with pytest.raises(ValidationError):
        PublicationDate(year=2023, month=2, day=29)

    # April 31 is invalid (April has 30 days)
    with pytest.raises(ValidationError):
        PublicationDate(year=2024, month=4, day=31)

    # Day without month is invalid
    with pytest.raises(ValidationError):
        PublicationDate(year=2024, day=15)

    # Month out of range (13)
    with pytest.raises(ValidationError):
        PublicationDate(year=2024, month=13)


# =====================================================================
# 11. Abstract Sections and Formatting
# =====================================================================


def test_abstract_unstructured_and_structured() -> None:
    """Verify unstructured, structured, and empty abstracts."""
    # Empty abstract
    doc_no_abs = BiomedicalDocument(
        document_id="clinsearch:pmid:1",
        identifiers=DocumentIdentifiers(pmid="1"),
        title="Title",
        publication_date=PublicationDate(year=2020),
        provenance=Provenance(source="pubmed"),
    )
    assert doc_no_abs.full_abstract == ""

    # Unstructured abstract
    doc_unstructured = BiomedicalDocument(
        document_id="clinsearch:pmid:2",
        identifiers=DocumentIdentifiers(pmid="2"),
        title="Title",
        abstract=(AbstractSection(label=None, text="Single continuous text paragraph."),),
        publication_date=PublicationDate(year=2020),
        provenance=Provenance(source="pubmed"),
    )
    assert doc_unstructured.full_abstract == "Single continuous text paragraph."

    # Structured multi-section abstract
    doc_structured = BiomedicalDocument(
        document_id="clinsearch:pmid:3",
        identifiers=DocumentIdentifiers(pmid="3"),
        title="Title",
        abstract=(
            AbstractSection(label="OBJECTIVE", text="Define parameters."),
            AbstractSection(label="METHODS", text="Cohort study."),
            AbstractSection(label="RESULTS", text="Primary endpoint met."),
        ),
        publication_date=PublicationDate(year=2020),
        provenance=Provenance(source="pubmed"),
    )
    expected_abstract = (
        "OBJECTIVE: Define parameters.\n\nMETHODS: Cohort study.\n\nRESULTS: Primary endpoint met."
    )
    assert doc_structured.full_abstract == expected_abstract


def test_abstract_section_empty_text_rejected() -> None:
    """Verify AbstractSection rejects empty or whitespace-only text."""
    with pytest.raises(ValidationError):
        AbstractSection(text="   ")


# =====================================================================
# 12. Language Semantics (Never Inferred)
# =====================================================================


def test_language_normalization_and_non_inference() -> None:
    """Verify source-provided languages are normalized and absent languages remain None."""
    # When omitted, remains None (never defaulted to 'en')
    doc_none = BiomedicalDocument(
        document_id="clinsearch:pmid:10",
        identifiers=DocumentIdentifiers(pmid="10"),
        title="Title",
        publication_date=PublicationDate(year=2020),
        provenance=Provenance(source="pubmed"),
    )
    assert doc_none.language is None

    # Normalization of provided language
    doc_en = BiomedicalDocument(
        document_id="clinsearch:pmid:11",
        identifiers=DocumentIdentifiers(pmid="11"),
        title="Title",
        language="EN",
        publication_date=PublicationDate(year=2020),
        provenance=Provenance(source="pubmed"),
    )
    assert doc_en.language == "en"

    doc_fre = BiomedicalDocument(
        document_id="clinsearch:pmid:12",
        identifiers=DocumentIdentifiers(pmid="12"),
        title="Title",
        language="FRE",
        publication_date=PublicationDate(year=2020),
        provenance=Provenance(source="pubmed"),
    )
    assert doc_fre.language == "fre"


# =====================================================================
# 13. Immutability & Tuples
# =====================================================================


def test_model_immutability_and_tuples() -> None:
    """Verify direct attribute mutation is rejected and sequences are stored as tuples."""
    author = Author(family_name="Curie", affiliations=("Sorbonne",))
    assert isinstance(author.affiliations, tuple)

    with pytest.raises(ValidationError):
        author.family_name = "Noether"

    doc = BiomedicalDocument(
        document_id="clinsearch:pmid:20",
        identifiers=DocumentIdentifiers(pmid="20"),
        title="Original Title",
        authors=(author,),
        publication_date=PublicationDate(year=2020),
        provenance=Provenance(source="pubmed", metadata={"key": "val"}),
    )

    assert isinstance(doc.authors, tuple)
    with pytest.raises(ValidationError):
        doc.title = "Changed Title"

    # Verify metadata dictionary remains accessible as documented
    assert doc.provenance.metadata["key"] == "val"


# =====================================================================
# 14. Unexpected Fields Rejection (extra='forbid')
# =====================================================================


def test_extra_fields_forbidden() -> None:
    """Verify extra='forbid' catches unexpected or misspelled fields."""
    with pytest.raises(ValidationError):
        DocumentIdentifiers(pmid="12345", MedlineCitation="unexpected")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Journal(title="Lancet", impact_factor=50.0)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        BiomedicalDocument(
            document_id="clinsearch:pmid:30",
            identifiers=DocumentIdentifiers(pmid="30"),
            title="Title",
            publication_date=PublicationDate(year=2020),
            provenance=Provenance(source="pubmed"),
            embeddings=[0.1, 0.2],  # type: ignore[call-arg]
        )


# =====================================================================
# 15. Serialization and Deserialization Round-trip
# =====================================================================


def test_serialization_round_trip() -> None:
    """Verify model_dump, model_dump_json, and model_validate_json equality."""
    doc = BiomedicalDocument(
        document_id="clinsearch:pmid:40",
        identifiers=DocumentIdentifiers(pmid="40", doi="10.1000/roundtrip"),
        title="Roundtrip Document",
        abstract=(AbstractSection(label="SUMMARY", text="Testing round-trip."),),
        authors=(Author(family_name="Franklin", given_name="Rosalind"),),
        journal=Journal(title="Nature", volume="171", pages="740"),
        publication_date=PublicationDate(year=1953, month=4, day=25),
        subjects=(SubjectDescriptor(term="DNA", is_major_topic=True),),
        language="en",
        publication_types=("Journal Article",),
        provenance=Provenance(
            source="pubmed",
            ingested_at=datetime(2026, 9, 26, 12, 0, tzinfo=UTC),
            metadata={"batch": 42},
        ),
    )

    # 1. model_dump dictionary
    data_dict = doc.model_dump()
    assert data_dict["document_id"] == "clinsearch:pmid:40"
    assert data_dict["identifiers"]["pmid"] == "40"

    # 2. JSON round-trip
    json_str = doc.model_dump_json()
    reconstructed = BiomedicalDocument.model_validate_json(json_str)

    assert reconstructed == doc
    assert reconstructed.document_id == doc.document_id
    assert reconstructed.identifiers == doc.identifiers
    assert reconstructed.publication_date.iso_date == doc.publication_date.iso_date
    assert reconstructed.full_abstract == doc.full_abstract


# =====================================================================
# 16. Additional Component Edge Cases & Coercion
# =====================================================================


def test_document_title_empty_rejected() -> None:
    """Verify document title must contain non-whitespace characters."""
    with pytest.raises(ValidationError):
        BiomedicalDocument(
            document_id="clinsearch:pmid:1",
            identifiers=DocumentIdentifiers(pmid="1"),
            title="   ",
            publication_date=PublicationDate(year=2020),
            provenance=Provenance(source="pubmed"),
        )


def test_journal_title_empty_rejected() -> None:
    """Verify journal title must contain non-whitespace characters."""
    with pytest.raises(ValidationError):
        Journal(title="   ")


def test_subject_term_empty_rejected() -> None:
    """Verify SubjectDescriptor term must contain non-whitespace characters."""
    with pytest.raises(ValidationError):
        SubjectDescriptor(term="   ")


def test_provenance_source_empty_rejected() -> None:
    """Verify Provenance source must contain non-whitespace characters."""
    with pytest.raises(ValidationError):
        Provenance(source="   ")


def test_provenance_naive_datetime_converted_to_utc() -> None:
    """Verify naive datetime passed to Provenance is converted to timezone-aware UTC."""
    naive_dt = datetime(2026, 9, 26, 10, 0, 0)
    p = Provenance(source="pubmed", ingested_at=naive_dt)
    assert p.ingested_at.tzinfo == UTC


def test_affiliations_and_qualifiers_string_coercion() -> None:
    """Verify single string input for affiliations and qualifiers is coerced to tuple."""
    author = Author(family_name="Watson", initials="J.D.", affiliations="Harvard")  # type: ignore[arg-type]
    assert author.affiliations == ("Harvard",)
    assert author.display_name == "Watson J.D."

    sub = SubjectDescriptor(term="Cancer", qualifiers="genetics")  # type: ignore[arg-type]
    assert sub.qualifiers == ("genetics",)
