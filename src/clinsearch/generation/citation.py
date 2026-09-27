"""Deterministic citation validation, syntax verification, and phantom citation detection."""

from __future__ import annotations

import re
from collections.abc import Sequence

from clinsearch.generation.models import (
    CitationValidationResult,
    EvidenceItem,
    GeneratedAnswer,
)


class CitationValidator:
    """Verifies that all citations strictly resolve to supplied evidence."""

    @staticmethod
    def validate(
        answer: GeneratedAnswer,
        evidence: Sequence[EvidenceItem],
    ) -> CitationValidationResult:
        """Validate citation integrity against supplied generation evidence.

        Args:
            answer: Parsed and schema-validated GeneratedAnswer.
            evidence: Sequence of EvidenceItems supplied in prompt context.

        Returns:
            CitationValidationResult with validity flags and discrepancy details.
        """
        supplied_ids = {e.evidence_id for e in evidence}
        errors: list[str] = []
        valid_citations: set[str] = set()
        invalid_citations: set[str] = set()
        uncited_claims: list[str] = []

        all_claim_citations: set[str] = set()

        # 1. Validate claims and their cited evidence IDs
        for claim in answer.claims:
            if not claim.citations and not answer.insufficient_evidence:
                uncited_claims.append(claim.claim_id)
                errors.append(f"Claim '{claim.claim_id}' lacks required evidence citations.")

            for cid in claim.citations:
                all_claim_citations.add(cid)
                if not re.match(r"^E[1-9]\d*$", cid):
                    invalid_citations.add(cid)
                    errors.append(
                        f"Citation '{cid}' in claim '{claim.claim_id}' "
                        f"violates format '^E[1-9]\\d*$'."
                    )
                elif cid not in supplied_ids:
                    invalid_citations.add(cid)
                    errors.append(
                        f"Citation '{cid}' in claim '{claim.claim_id}' does not exist in evidence."
                    )
                else:
                    valid_citations.add(cid)

        # 2. Validate citations_used field
        citations_used_set = set(answer.citations_used)
        for cid in citations_used_set:
            if not re.match(r"^E[1-9]\d*$", cid):
                invalid_citations.add(cid)
                errors.append(f"Citation '{cid}' in citations_used violates format '^E[1-9]\\d*$'.")
            elif cid not in supplied_ids:
                invalid_citations.add(cid)
                errors.append(
                    f"Citation '{cid}' in citations_used does not exist in supplied evidence."
                )
            else:
                valid_citations.add(cid)

        # 3. Consistency between claims.citations and citations_used
        if all_claim_citations != citations_used_set:
            missing_in_used = all_claim_citations - citations_used_set
            missing_in_claims = citations_used_set - all_claim_citations
            if missing_in_used:
                errors.append(
                    f"Citations in claims missing from citations_used: {sorted(missing_in_used)}."
                )
            if missing_in_claims:
                errors.append(
                    "Citations in citations_used never cited by any claim: "
                    f"{sorted(missing_in_claims)}."
                )

        # 4. Defensive text sanity scan: catch any phantom [E#] in raw answer_text
        inline_citations = re.findall(r"\[(E\d+)\]", answer.answer_text)
        for inline_cid in inline_citations:
            if inline_cid not in supplied_ids:
                invalid_citations.add(inline_cid)
                errors.append(
                    f"Phantom inline citation '[{inline_cid}]' in answer_text not in evidence."
                )
            elif inline_cid not in citations_used_set:
                errors.append(
                    f"Inline citation '[{inline_cid}]' in answer_text missing from citations_used."
                )

        is_valid = len(errors) == 0 and len(invalid_citations) == 0 and len(uncited_claims) == 0

        return CitationValidationResult(
            is_valid=is_valid,
            valid_citations=tuple(sorted(valid_citations)),
            invalid_citations=tuple(sorted(invalid_citations)),
            uncited_claims=tuple(uncited_claims),
            validation_errors=tuple(errors),
        )
