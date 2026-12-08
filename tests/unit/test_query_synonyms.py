"""Unit tests for brand-name to generic-name query expansion."""

from __future__ import annotations

from clinsearch.retrieval.synonyms import expand_query


def test_expands_brand_name_with_generic() -> None:
    assert (
        expand_query("Paxlovid efficacy in outpatients")
        == "Paxlovid efficacy in outpatients (nirmatrelvir ritonavir)"
    )


def test_case_insensitive_and_multiple_brands_in_order() -> None:
    assert expand_query("veklury vs OLUMIANT") == "veklury vs OLUMIANT (remdesivir; baricitinib)"


def test_skips_when_generic_already_present() -> None:
    query = "Paxlovid (nirmatrelvir plus ritonavir) hospitalization"
    assert expand_query(query) == query


def test_unchanged_without_brand_names() -> None:
    query = "remdesivir time to recovery"
    assert expand_query(query) == query


def test_brand_repeated_is_expanded_once() -> None:
    assert expand_query("Lagevrio and lagevrio") == "Lagevrio and lagevrio (molnupiravir)"
