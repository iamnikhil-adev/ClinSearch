"""Unit tests for offline PubMed XML parser and canonical model translation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clinsearch.data.models import BiomedicalDocument
from clinsearch.data.pubmed.exceptions import (
    PubMedParseError,
    PubMedRecordParseError,
)
from clinsearch.data.pubmed.models import RawPubMedResponse
from clinsearch.data.pubmed.parser import PubMedArticleParser

FIXTURE_PATH = Path("tests/fixtures/pubmed/m1_3_smoke_test.xml")


@pytest.fixture
def parser() -> PubMedArticleParser:
    return PubMedArticleParser()


# -----------------------------------------------------------------------------
# Input Types & XML Roots
# -----------------------------------------------------------------------------


def test_parse_bytes_input(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>12345</PMID>
                <Article>
                    <ArticleTitle>Test Article</ArticleTitle>
                    <Journal>
                        <Title>Test Journal</Title>
                        <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                    </Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>"""
    docs = parser.parse(xml)
    assert len(docs) == 1
    assert docs[0].identifiers.pmid == "12345"
    assert docs[0].title == "Test Article"


def test_parse_str_input(parser: PubMedArticleParser) -> None:
    xml = """<PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>12345</PMID>
                <Article>
                    <ArticleTitle>String Input Title</ArticleTitle>
                    <Journal>
                        <Title>Test Journal</Title>
                        <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                    </Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>"""
    docs = parser.parse(xml)
    assert len(docs) == 1
    assert docs[0].title == "String Input Title"


def test_parse_raw_pubmed_response_input(parser: PubMedArticleParser) -> None:
    xml_bytes = b"""<PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>998877</PMID>
                <Article>
                    <ArticleTitle>Response Title</ArticleTitle>
                    <Journal>
                        <Title>Test Journal</Title>
                        <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                    </Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>"""
    resp = RawPubMedResponse(
        raw_content=xml_bytes,
        content_type="text/xml",
        response_size_bytes=len(xml_bytes),
    )
    docs = parser.parse(resp)
    assert len(docs) == 1
    assert docs[0].identifiers.pmid == "998877"


def test_parse_unsupported_input_type_raises(parser: PubMedArticleParser) -> None:
    with pytest.raises(PubMedParseError, match="Unsupported XML source type"):
        parser.parse(12345)  # type: ignore[arg-type]


def test_parse_empty_article_set_returns_empty_list(parser: PubMedArticleParser) -> None:
    xml = b"<PubmedArticleSet></PubmedArticleSet>"
    docs = parser.parse(xml)
    assert docs == []


def test_parse_single_pubmed_article_root(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>54321</PMID>
            <Article>
                <ArticleTitle>Single Article Root Title</ArticleTitle>
                <Journal>
                    <Title>Journal One</Title>
                    <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert len(docs) == 1
    assert docs[0].identifiers.pmid == "54321"


def test_parse_malformed_xml_raises_parse_error(parser: PubMedArticleParser) -> None:
    xml = b"<PubmedArticleSet><PubmedArticle><broken"
    with pytest.raises(PubMedParseError, match="Malformed XML payload"):
        parser.parse(xml)


def test_parse_unsupported_root_raises_parse_error(parser: PubMedArticleParser) -> None:
    xml = b"<eSearchResult><Count>1</Count></eSearchResult>"
    with pytest.raises(PubMedParseError, match="Unsupported XML root element '<eSearchResult>'"):
        parser.parse(xml)


# -----------------------------------------------------------------------------
# Identifiers & Fallbacks
# -----------------------------------------------------------------------------


def test_missing_pmid_raises_record_parse_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <Article>
                <ArticleTitle>No PMID Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Missing mandatory PubMed identifier"):
        parser.parse(xml)


def test_invalid_pmid_raises_record_parse_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>INVALID_012</PMID>
            <Article>
                <ArticleTitle>Invalid PMID Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Failed to validate document identifiers"):
        parser.parse(xml)


def test_pmid_fallback_from_article_id_list(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <Article>
                <ArticleTitle>Fallback PMID Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <ArticleIdList>
                <ArticleId IdType="pubmed">778899</ArticleId>
            </ArticleIdList>
        </PubmedData>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].identifiers.pmid == "778899"


def test_doi_from_article_id_list_and_pmcid(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>112233</PMID>
            <Article>
                <ArticleTitle>DOI and PMC Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <ArticleIdList>
                <ArticleId IdType="doi">10.1000/182</ArticleId>
                <ArticleId IdType="pmc">PMC1234567</ArticleId>
            </ArticleIdList>
        </PubmedData>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].identifiers.doi == "10.1000/182"
    assert docs[0].identifiers.pmcid == "PMC1234567"


def test_doi_fallback_from_elocation_id(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>112233</PMID>
            <Article>
                <ArticleTitle>ELocationID Fallback Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <ELocationID EIdType="doi">10.1016/j.clinbiochem.2024.01.001</ELocationID>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].identifiers.doi == "10.1016/j.clinbiochem.2024.01.001"


def test_pii_stored_in_provenance_metadata_never_provider_id(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>112233</PMID>
            <Article>
                <ArticleTitle>PII Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <ArticleIdList>
                <ArticleId IdType="pii">S0001-2092(24)00012-3</ArticleId>
            </ArticleIdList>
        </PubmedData>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].identifiers.provider_id is None
    assert docs[0].provenance.metadata["pii"] == "S0001-2092(24)00012-3"


def test_unknown_article_id_types_preserved_in_metadata(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>112233</PMID>
            <Article>
                <ArticleTitle>Custom ID Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <ArticleIdList>
                <ArticleId IdType="mid">NIHMS12345</ArticleId>
                <ArticleId IdType="custom_repo">REPO-999</ArticleId>
            </ArticleIdList>
        </PubmedData>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    article_ids = docs[0].provenance.metadata["article_ids"]
    assert article_ids["mid"] == "NIHMS12345"
    assert article_ids["custom_repo"] == "REPO-999"


def test_invalid_doi_format_raises_record_parse_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>112233</PMID>
            <Article>
                <ArticleTitle>Bad DOI Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <ArticleIdList>
                <ArticleId IdType="doi">invalid-doi-format</ArticleId>
            </ArticleIdList>
        </PubmedData>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Failed to validate document identifiers"):
        parser.parse(xml)


# -----------------------------------------------------------------------------
# Titles
# -----------------------------------------------------------------------------


def test_article_title_primary(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>101</PMID>
            <Article>
                <ArticleTitle>Primary Article Title</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].title == "Primary Article Title"


def test_vernacular_title_fallback(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>102</PMID>
            <Article>
                <VernacularTitle>Titre Francais de l'Article</VernacularTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].title == "Titre Francais de l'Article"


def test_missing_both_titles_raises_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>103</PMID>
            <Article>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Record lacks required title"):
        parser.parse(xml)


def test_empty_or_whitespace_title_raises_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>104</PMID>
            <Article>
                <ArticleTitle>   \n   \t  </ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Record lacks required title"):
        parser.parse(xml)


def test_mixed_content_title_preserves_nested_tags(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>105</PMID>
            <Article>
                <ArticleTitle>
                    Effect of <b>CRISPR-Cas9</b> on <i>TP53</i>
                    in H<sub>2</sub>O and 10<sup>6</sup> cells.
                </ArticleTitle>

                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].title == "Effect of CRISPR-Cas9 on TP53 in H2O and 106 cells."


# -----------------------------------------------------------------------------
# Abstracts
# -----------------------------------------------------------------------------


def test_missing_abstract_returns_empty_tuple(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>201</PMID>
            <Article>
                <ArticleTitle>No Abstract Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].abstract == ()
    assert docs[0].full_abstract == ""


def test_unstructured_abstract(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>202</PMID>
            <Article>
                <ArticleTitle>Unstructured Abstract Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <Abstract>
                    <AbstractText>
                        This is a single narrative paragraph without formal sections.
                    </AbstractText>
                </Abstract>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert len(docs[0].abstract) == 1
    assert docs[0].abstract[0].label is None
    assert (
        docs[0].abstract[0].text == "This is a single narrative paragraph without formal sections."
    )
    assert docs[0].full_abstract == "This is a single narrative paragraph without formal sections."


def test_structured_abstract_with_label_and_nlm_precedence(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>203</PMID>
            <Article>
                <ArticleTitle>Structured Abstract Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <Abstract>
                    <AbstractText Label="BACKGROUND">Background details here.</AbstractText>
                    <AbstractText NlmCategory="METHODS">Methods details here.</AbstractText>
                    <AbstractText Label="PRIMARY RESULTS" NlmCategory="RESULTS">
                        Results details here.
                    </AbstractText>
                    <AbstractText Label="CONCLUSION">Conclusion details here.</AbstractText>
                </Abstract>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    sections = docs[0].abstract
    assert len(sections) == 4
    assert sections[0].label == "BACKGROUND"
    assert sections[0].text == "Background details here."
    assert sections[1].label == "METHODS"
    assert sections[1].text == "Methods details here."
    assert sections[2].label == "PRIMARY RESULTS"  # Label takes precedence over NlmCategory
    assert sections[2].text == "Results details here."
    assert sections[3].label == "CONCLUSION"

    expected_full = (
        "BACKGROUND: Background details here.\n\n"
        "METHODS: Methods details here.\n\n"
        "PRIMARY RESULTS: Results details here.\n\n"
        "CONCLUSION: Conclusion details here."
    )
    assert docs[0].full_abstract == expected_full


def test_abstract_mixed_content_nested_tags_preserved(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>204</PMID>
            <Article>
                <ArticleTitle>Mixed Content Abstract Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <Abstract>
                    <AbstractText>
                        The study evaluated <i>in vitro</i> efficacy of compound
                        <b>A-12</b> against <i>E. coli</i>.
                    </AbstractText>
                </Abstract>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert (
        docs[0].abstract[0].text
        == "The study evaluated in vitro efficacy of compound A-12 against E. coli."
    )


def test_abstract_inline_bold_heading_preserved_as_text_not_label(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>205</PMID>
            <Article>
                <ArticleTitle>Inline Heading Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <Abstract>
                    <AbstractText>
                        <b>Background and Objectives:</b> Delayed cerebral ischemia is
                        a severe complication.
                    </AbstractText>
                </Abstract>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    # When no Label or NlmCategory attribute exists, label remains None and full text is preserved
    assert docs[0].abstract[0].label is None
    assert (
        docs[0].abstract[0].text
        == "Background and Objectives: Delayed cerebral ischemia is a severe complication."
    )


# -----------------------------------------------------------------------------
# Authors
# -----------------------------------------------------------------------------


def test_missing_author_list_returns_empty_tuple(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>301</PMID>
            <Article>
                <ArticleTitle>No Authors Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].authors == ()


def test_standard_individual_authors_with_order(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>302</PMID>
            <Article>
                <ArticleTitle>Standard Authors Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <AuthorList>
                    <Author>
                        <LastName>Doe</LastName>
                        <ForeName>John A</ForeName>
                        <Initials>JA</Initials>
                        <AffiliationInfo>
                            <Affiliation>Department of Radiology, Hospital A</Affiliation>
                        </AffiliationInfo>
                    </Author>
                    <Author>
                        <LastName>Smith</LastName>
                        <ForeName>Jane</ForeName>
                        <Initials>J</Initials>
                    </Author>
                </AuthorList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    authors = docs[0].authors
    assert len(authors) == 2
    assert authors[0].family_name == "Doe"
    assert authors[0].given_name == "John A"
    assert authors[0].initials == "JA"
    assert authors[0].affiliations == ("Department of Radiology, Hospital A",)
    assert authors[0].display_name == "Doe, John A"

    assert authors[1].family_name == "Smith"
    assert authors[1].given_name == "Jane"
    assert authors[1].initials == "J"
    assert authors[1].affiliations == ()


def test_family_only_and_given_only_authors(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>303</PMID>
            <Article>
                <ArticleTitle>Partial Name Authors Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <AuthorList>
                    <Author><LastName>Plato</LastName></Author>
                    <Author><ForeName>Aristotle</ForeName></Author>
                    <Author><Initials>XY</Initials></Author>
                </AuthorList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    authors = docs[0].authors
    assert len(authors) == 3
    assert authors[0].family_name == "Plato"
    assert authors[0].display_name == "Plato"
    assert authors[1].given_name == "Aristotle"
    assert authors[1].display_name == "Aristotle"
    assert authors[2].initials == "XY"
    assert authors[2].display_name == "XY"


def test_collective_author_takes_precedence(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>304</PMID>
            <Article>
                <ArticleTitle>Collective Author Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <AuthorList>
                    <Author>
                        <CollectiveName>International Brain Tumor Consortium</CollectiveName>
                        <AffiliationInfo>
                            <Affiliation>Geneva, Switzerland</Affiliation>
                        </AffiliationInfo>
                    </Author>
                </AuthorList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    authors = docs[0].authors
    assert len(authors) == 1
    assert authors[0].collective_name == "International Brain Tumor Consortium"
    assert authors[0].family_name is None
    assert authors[0].display_name == "International Brain Tumor Consortium"
    assert authors[0].affiliations == ("Geneva, Switzerland",)


def test_author_orcid_normalization(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>305</PMID>
            <Article>
                <ArticleTitle>ORCID Author Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <AuthorList>
                    <Author>
                        <LastName>Curie</LastName>
                        <ForeName>Marie</ForeName>
                        <Identifier Source="ORCID">https://orcid.org/0000-0002-1825-0097</Identifier>
                    </Author>
                </AuthorList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].authors[0].orcid == "0000-0002-1825-0097"


def test_author_invalid_orcid_raises_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>306</PMID>
            <Article>
                <ArticleTitle>Bad ORCID Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <AuthorList>
                    <Author>
                        <LastName>Curie</LastName>
                        <ForeName>Marie</ForeName>
                        <Identifier Source="ORCID">invalid-orcid</Identifier>
                    </Author>
                </AuthorList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Failed to validate author"):
        parser.parse(xml)


# -----------------------------------------------------------------------------
# Journal & Pagination
# -----------------------------------------------------------------------------


def test_missing_journal_returns_none(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>401</PMID>
            <Article>
                <ArticleTitle>No Journal Article</ArticleTitle>
                <ArticleDate><Year>2024</Year><Month>05</Month><Day>10</Day></ArticleDate>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].journal is None


def test_journal_iso_abbreviation_fallback_and_issn(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>402</PMID>
            <Article>
                <ArticleTitle>Journal Abbrev Fallback Article</ArticleTitle>
                <Journal>
                    <ISOAbbreviation>Clin. Biochem.</ISOAbbreviation>
                    <ISSN IssnType="Electronic">1873-2933</ISSN>
                    <JournalIssue>
                        <Volume>58</Volume>
                        <Issue>3</Issue>
                        <PubDate><Year>2024</Year></PubDate>
                    </JournalIssue>
                </Journal>
                <Pagination><MedlinePgn>112-120</MedlinePgn></Pagination>
            </Article>
            <MedlineJournalInfo>
                <ISSNLinking>0009-9120</ISSNLinking>
            </MedlineJournalInfo>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    journal = docs[0].journal
    assert journal is not None
    assert journal.title == "Clin. Biochem."
    assert journal.iso_abbreviation == "Clin. Biochem."
    assert journal.issn == "1873-2933"
    assert journal.volume == "58"
    assert journal.issue == "3"
    assert journal.pages == "112-120"
    assert docs[0].provenance.metadata["issn_type"] == "Electronic"
    assert docs[0].provenance.metadata["issn_linking"] == "0009-9120"


def test_elocation_id_never_pollutes_pages(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>403</PMID>
            <Article>
                <ArticleTitle>ELocationID Isolation Article</ArticleTitle>
                <Journal>
                    <Title>Journal of Digital Imaging</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <ELocationID EIdType="doi">10.1007/s10278-024-00123-x</ELocationID>
                <ELocationID EIdType="pii">12345</ELocationID>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].journal is not None
    assert docs[0].journal.pages is None
    assert docs[0].identifiers.doi == "10.1007/s10278-024-00123-x"
    assert docs[0].provenance.metadata["pii"] == "12345"


# -----------------------------------------------------------------------------
# Publication Date
# -----------------------------------------------------------------------------


def test_pubdate_numeric_month_and_day(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>501</PMID>
            <Article>
                <ArticleTitle>Numeric Date Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue>
                        <PubDate>
                            <Year>2024</Year>
                            <Month>04</Month>
                            <Day>15</Day>
                        </PubDate>
                    </JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    pub_date = docs[0].publication_date
    assert pub_date.year == 2024
    assert pub_date.month == 4
    assert pub_date.day == 15
    assert pub_date.iso_date == "2024-04-15"


def test_pubdate_textual_month_abbreviations_and_full_names(
    parser: PubMedArticleParser,
) -> None:
    for month_str, expected_num in (("Jan", 1), ("Sep", 9), ("December", 12)):
        xml = f"""<PubmedArticle>
            <MedlineCitation>
                <PMID>502</PMID>
                <Article>
                    <ArticleTitle>Month Test</ArticleTitle>
                    <Journal>
                        <Title>Journal</Title>
                        <JournalIssue>
                            <PubDate>
                                <Year>2024</Year>
                                <Month>{month_str}</Month>
                                <Day>10</Day>
                            </PubDate>
                        </JournalIssue>
                    </Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>""".encode()
        docs = parser.parse(xml)
        assert docs[0].publication_date.month == expected_num


def test_pubdate_season_stores_raw_date(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>503</PMID>
            <Article>
                <ArticleTitle>Seasonal Date Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue>
                        <PubDate>
                            <Year>2023</Year>
                            <Season>Winter</Season>
                        </PubDate>
                    </JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    pub_date = docs[0].publication_date
    assert pub_date.year == 2023
    assert pub_date.month is None
    assert pub_date.day is None
    assert pub_date.raw_date == "Winter"


def test_pubdate_medline_date_free_text(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>504</PMID>
            <Article>
                <ArticleTitle>MedlineDate Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue>
                        <PubDate>
                            <MedlineDate>2022 Sep-Oct</MedlineDate>
                        </PubDate>
                    </JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    pub_date = docs[0].publication_date
    assert pub_date.year == 2022
    assert pub_date.month is None
    assert pub_date.day is None
    assert pub_date.raw_date == "2022 Sep-Oct"


def test_pubdate_fallback_to_article_date(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>505</PMID>
            <Article>
                <ArticleTitle>ArticleDate Fallback Article</ArticleTitle>
                <ArticleDate DateType="Electronic">
                    <Year>2025</Year>
                    <Month>02</Month>
                    <Day>28</Day>
                </ArticleDate>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    pub_date = docs[0].publication_date
    assert pub_date.year == 2025
    assert pub_date.month == 2
    assert pub_date.day == 28


def test_history_dates_never_populate_publication_date(parser: PubMedArticleParser) -> None:
    """PubmedData/History/PubMedPubDate must never populate canonical publication_date."""
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>506</PMID>
            <Article>
                <ArticleTitle>History Only Date Article</ArticleTitle>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <History>
                <PubMedPubDate PubStatus="pubmed">
                    <Year>2023</Year>
                    <Month>11</Month>
                    <Day>01</Day>
                </PubMedPubDate>
            </History>
        </PubmedData>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Unable to extract valid publication year"):
        parser.parse(xml)


def test_pubdate_preferred_over_history_and_history_preserved_in_metadata(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>5061</PMID>
            <Article>
                <ArticleTitle>PubDate vs History Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue>
                        <PubDate>
                            <Year>2024</Year>
                            <Month>05</Month>
                            <Day>10</Day>
                        </PubDate>
                    </JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <History>
                <PubMedPubDate PubStatus="received">
                    <Year>2023</Year><Month>12</Month><Day>01</Day>
                </PubMedPubDate>
                <PubMedPubDate PubStatus="accepted">
                    <Year>2024</Year><Month>04</Month><Day>01</Day>
                </PubMedPubDate>
                <PubMedPubDate PubStatus="pubmed">
                    <Year>2024</Year><Month>06</Month><Day>15</Day>
                </PubMedPubDate>
            </History>
        </PubmedData>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    doc = docs[0]
    # Primary publication_date must come from JournalIssue/PubDate
    assert doc.publication_date.year == 2024
    assert doc.publication_date.month == 5
    assert doc.publication_date.day == 10
    # History dates must be independently preserved in provenance metadata
    history = doc.provenance.metadata["history_dates"]
    assert history["received"] == "2023-12-01"
    assert history["accepted"] == "2024-04-01"
    assert history["pubmed"] == "2024-06-15"


def test_articledate_used_when_pubdate_absent_and_history_preserved_independently(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>5062</PMID>
            <Article>
                <ArticleTitle>ArticleDate vs History Article</ArticleTitle>
                <ArticleDate DateType="Electronic">
                    <Year>2025</Year>
                    <Month>02</Month>
                    <Day>28</Day>
                </ArticleDate>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <History>
                <PubMedPubDate PubStatus="received">
                    <Year>2024</Year><Month>10</Month><Day>15</Day>
                </PubMedPubDate>
                <PubMedPubDate PubStatus="accepted">
                    <Year>2025</Year><Month>01</Month><Day>20</Day>
                </PubMedPubDate>
            </History>
        </PubmedData>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    doc = docs[0]
    # Publication date comes from ArticleDate fallback
    assert doc.publication_date.year == 2025
    assert doc.publication_date.month == 2
    assert doc.publication_date.day == 28
    # History dates preserved in metadata
    history = doc.provenance.metadata["history_dates"]
    assert history["received"] == "2024-10-15"
    assert history["accepted"] == "2025-01-20"


def test_pubdate_missing_year_raises_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>507</PMID>
            <Article>
                <ArticleTitle>No Year Article</ArticleTitle>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Unable to extract valid publication year"):
        parser.parse(xml)


def test_pubdate_invalid_calendar_date_raises_error(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>508</PMID>
            <Article>
                <ArticleTitle>Invalid Leap Day Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue>
                        <PubDate>
                            <Year>2023</Year>
                            <Month>02</Month>
                            <Day>29</Day>
                        </PubDate>
                    </JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    with pytest.raises(PubMedRecordParseError, match="Invalid publication calendar date"):
        parser.parse(xml)


def test_pubdate_publication_status_and_history_in_metadata(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>509</PMID>
            <Article>
                <ArticleTitle>PubStatus Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
        <PubmedData>
            <PublicationStatus>ppublish</PublicationStatus>
            <History>
                <PubMedPubDate PubStatus="received">
                    <Year>2023</Year><Month>12</Month><Day>01</Day>
                </PubMedPubDate>
                <PubMedPubDate PubStatus="accepted">
                    <Year>2024</Year><Month>01</Month><Day>15</Day>
                </PubMedPubDate>
            </History>
        </PubmedData>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].provenance.metadata["publication_status"] == "ppublish"
    history = docs[0].provenance.metadata["history_dates"]
    assert history["received"] == "2023-12-01"
    assert history["accepted"] == "2024-01-15"


# -----------------------------------------------------------------------------
# MeSH Headings & Keywords
# -----------------------------------------------------------------------------


def test_mesh_descriptor_major_topic_true_vs_false(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>601</PMID>
            <Article>
                <ArticleTitle>MeSH Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
            <MeshHeadingList>
                <MeshHeading>
                    <DescriptorName MajorTopicYN="Y">Artificial Intelligence</DescriptorName>
                </MeshHeading>
                <MeshHeading>
                    <DescriptorName MajorTopicYN="N">Radiology</DescriptorName>
                </MeshHeading>
            </MeshHeadingList>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    subjects = docs[0].subjects
    assert len(subjects) == 2
    assert subjects[0].term == "Artificial Intelligence"
    assert subjects[0].is_major_topic is True
    assert subjects[0].descriptor_type == "mesh"

    assert subjects[1].term == "Radiology"
    assert subjects[1].is_major_topic is False
    assert subjects[1].descriptor_type == "mesh"


def test_mesh_qualifier_major_never_conflated_with_descriptor(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>602</PMID>
            <Article>
                <ArticleTitle>MeSH Qualifiers Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
            <MeshHeadingList>
                <MeshHeading>
                    <DescriptorName MajorTopicYN="N">Magnetic Resonance Imaging</DescriptorName>
                    <QualifierName MajorTopicYN="Y">methods</QualifierName>
                    <QualifierName MajorTopicYN="N">standards</QualifierName>
                </MeshHeading>
            </MeshHeadingList>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    subject = docs[0].subjects[0]
    # Descriptor is NOT major topic, despite qualifier having MajorTopicYN="Y"
    assert subject.term == "Magnetic Resonance Imaging"
    assert subject.is_major_topic is False
    assert subject.qualifiers == ("methods", "standards")

    # Qualifier major topic is preserved in provenance metadata
    qual_major = docs[0].provenance.metadata["mesh_qualifier_major_topics"]
    assert qual_major["Magnetic Resonance Imaging"] == ["methods"]


def test_keyword_list_descriptors(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>603</PMID>
            <Article>
                <ArticleTitle>Keywords Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
            <KeywordList>
                <Keyword MajorTopicYN="Y">deep learning</Keyword>
                <Keyword MajorTopicYN="N">radiomics</Keyword>
            </KeywordList>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    kws = docs[0].subjects
    assert len(kws) == 2
    assert kws[0].term == "deep learning"
    assert kws[0].is_major_topic is True
    assert kws[0].descriptor_type == "keyword"

    assert kws[1].term == "radiomics"
    assert kws[1].is_major_topic is False
    assert kws[1].descriptor_type == "keyword"


def test_missing_mesh_and_keywords_returns_empty_tuple(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>604</PMID>
            <Article>
                <ArticleTitle>No MeSH Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].subjects == ()


# -----------------------------------------------------------------------------
# Language
# -----------------------------------------------------------------------------


def test_missing_language_returns_none(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>701</PMID>
            <Article>
                <ArticleTitle>No Language Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].language is None


def test_single_language_normalized_lowercase(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>702</PMID>
            <Article>
                <ArticleTitle>English Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <Language>ENG</Language>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].language == "eng"


def test_multiple_languages_deterministic_first_and_metadata_preserved(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>703</PMID>
            <Article>
                <ArticleTitle>Multi-language Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <Language>fre</Language>
                <Language>eng</Language>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].language == "fre"
    assert docs[0].provenance.metadata["languages"] == ["fre", "eng"]


# -----------------------------------------------------------------------------
# Publication Types
# -----------------------------------------------------------------------------


def test_publication_types_extracted(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>801</PMID>
            <Article>
                <ArticleTitle>Pub Types Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
                <PublicationTypeList>
                    <PublicationType>Journal Article</PublicationType>
                    <PublicationType>Review</PublicationType>
                </PublicationTypeList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].publication_types == ("Journal Article", "Review")


def test_missing_publication_types_returns_empty_tuple(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>802</PMID>
            <Article>
                <ArticleTitle>No Pub Types Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    assert docs[0].publication_types == ()


# -----------------------------------------------------------------------------
# Provenance & Document Identity
# -----------------------------------------------------------------------------


def test_provenance_source_and_url_and_doc_id(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticle>
        <MedlineCitation>
            <PMID>901</PMID>
            <Article>
                <ArticleTitle>Provenance Article</ArticleTitle>
                <Journal>
                    <Title>Journal</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>"""
    docs = parser.parse(xml)
    doc = docs[0]
    assert doc.document_id == "clinsearch:pmid:901"
    assert doc.provenance.source == "pubmed"
    assert doc.provenance.source_url == "https://pubmed.ncbi.nlm.nih.gov/901/"
    assert doc.provenance.schema_version == "1.0.0"


# -----------------------------------------------------------------------------
# Real M1.3 Regression Fixture (5 Records)
# -----------------------------------------------------------------------------


def test_real_m1_3_fixture_parses_all_five_valid_records(
    parser: PubMedArticleParser,
) -> None:
    assert FIXTURE_PATH.exists(), f"Regression fixture not found at {FIXTURE_PATH}"
    data = FIXTURE_PATH.read_bytes()
    docs = parser.parse(data)

    assert len(docs) == 5

    # Check PMIDs match reconnaissance
    expected_pmids = ["42796321", "42796287", "42794995", "42794984", "42794930"]
    actual_pmids = [d.identifiers.pmid for d in docs]
    assert actual_pmids == expected_pmids

    # Check DOIs extracted correctly
    expected_dois = [
        "10.3390/medicina62091714",
        "10.3390/medicina62091680",
        "10.3390/cancers18183030",
        "10.3390/cancers18183020",
        "10.3390/cancers18182962",
    ]
    actual_dois = [d.identifiers.doi for d in docs]
    assert actual_dois == expected_dois

    # Verification: NEVER contaminate journal.pages with DOI or PII
    for d in docs:
        assert d.journal is not None
        assert d.journal.pages is None, (
            f"Pages contaminated in {d.identifiers.pmid}: {d.journal.pages}"
        )

    # Verification: PII stored strictly in provenance metadata
    expected_piis = [
        "medicina62091714",
        "medicina62091680",
        "cancers18183030",
        "cancers18183020",
        "cancers18182962",
    ]
    for d, expected_pii in zip(docs, expected_piis, strict=True):
        assert d.provenance.metadata.get("pii") == expected_pii

    # Verification: Publication dates are valid calendar dates
    for d in docs:
        assert d.publication_date.year == 2026
        assert d.publication_date.month == 9
        assert d.publication_date.day in (2, 6, 14, 17, 18)

    # Verification: No abstract truncation and all text preserved
    for d in docs:
        assert len(d.abstract) >= 1
        assert len(d.full_abstract) > 100
        # Inline bold heading text is preserved
        assert any(
            phrase in d.full_abstract
            for phrase in ("Background and Objectives:", "Objectives:", "Background/Objectives:")
        )

    # Verification: MeSH headings and keyword counts correspond to real data
    # Docs 1 and 2 have MeSH; Docs 3, 4, 5 do not have MeSH but have keywords
    assert len([s for s in docs[0].subjects if s.descriptor_type == "mesh"]) == 7
    assert len([s for s in docs[1].subjects if s.descriptor_type == "mesh"]) == 15
    assert len([s for s in docs[2].subjects if s.descriptor_type == "mesh"]) == 0
    assert len([s for s in docs[2].subjects if s.descriptor_type == "keyword"]) == 7


def test_real_m1_3_fixture_serialization_round_trip(parser: PubMedArticleParser) -> None:
    data = FIXTURE_PATH.read_bytes()
    docs = parser.parse(data)

    for doc in docs:
        dumped_json = doc.model_dump_json()
        reconstructed = BiomedicalDocument.model_validate_json(dumped_json)
        assert reconstructed == doc
        # Validate JSON is parseable by standard library
        parsed_dict = json.loads(dumped_json)
        assert parsed_dict["document_id"] == doc.document_id
        assert parsed_dict["title"] == doc.title


def test_parse_batch_partial_failures(parser: PubMedArticleParser) -> None:
    xml = b"""<PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>8801</PMID>
                <Article>
                    <ArticleTitle>Valid Title</ArticleTitle>
                    <Journal><Title>J</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>8802</PMID>
                <Article>
                    <Journal><Title>J</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>"""
    batch = parser.parse_batch(xml)
    assert len(batch.documents) == 1
    assert batch.documents[0].identifiers.pmid == "8801"
    assert len(batch.failures) == 1
    assert batch.failures[0].pmid == "8802"
    assert "Record lacks required title" in batch.failures[0].reason


def test_parse_backward_compatibility_raises_on_failure(
    parser: PubMedArticleParser,
) -> None:
    xml = b"""<PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>8801</PMID>
                <Article>
                    <ArticleTitle>Valid Title</ArticleTitle>
                    <Journal><Title>J</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>8802</PMID>
                <Article>
                    <Journal><Title>J</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>"""
    with pytest.raises(PubMedRecordParseError, match="Record lacks required title"):
        parser.parse(xml)
