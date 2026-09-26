"""PubMed / NCBI E-utilities client configuration and constants."""

from typing import Annotated, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PUBMED_DATABASE: str = "pubmed"
NCBI_UNAUTHENTICATED_RPS_CEILING: float = 3.0
NCBI_AUTHENTICATED_RPS_CEILING: float = 10.0


class PubMedConfig(BaseSettings):
    """Configuration for NCBI E-utilities / PubMed API client.

    Loads from environment variables prefixed with CLINSEARCH_PUBMED_
    or from constructor arguments.
    """

    model_config = SettingsConfigDict(
        env_prefix="CLINSEARCH_PUBMED_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    base_url: str = Field(
        default="https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        description="Base URL for NCBI E-utilities endpoints.",
    )
    tool: str = Field(
        default="clinsearch",
        description="NCBI tool identifier parameter for request tracking.",
    )
    email: str = Field(
        description="Operator/developer email required by NCBI guidelines.",
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="NCBI API key granting up to 10 requests/second ceiling.",
    )
    timeout_seconds: Annotated[float, Field(gt=0)] = Field(
        default=10.0,
        description="HTTP request timeout in seconds.",
    )
    max_retries: Annotated[int, Field(ge=0)] = Field(
        default=3,
        description="Maximum number of retry attempts for retryable errors.",
    )
    backoff_factor: Annotated[float, Field(gt=0)] = Field(
        default=0.5,
        description="Initial delay factor for exponential backoff in seconds.",
    )
    max_backoff_seconds: Annotated[float, Field(gt=0)] = Field(
        default=10.0,
        description="Upper bound for exponential backoff delay in seconds.",
    )
    requests_per_second: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description=(
            "Optional rate limit override. May only lower the effective rate below "
            "the supported NCBI ceiling (3 RPS without API key, 10 RPS with API key)."
        ),
    )

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        """Validate that email is non-empty, contains no spaces, and is plausibly email-shaped."""
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("NCBI developer email must not be empty.")
        if " " in cleaned:
            raise ValueError("NCBI developer email must not contain whitespace.")
        if "@" not in cleaned:
            raise ValueError("NCBI developer email must contain '@'.")
        parts = cleaned.split("@")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError("NCBI developer email must be a valid email format.")
        domain = parts[1]
        if "." not in domain or domain.startswith(".") or domain.endswith("."):
            raise ValueError("NCBI developer email domain must contain a valid top-level domain.")
        return cleaned

    @model_validator(mode="after")
    def validate_rate_limit_and_backoff(self) -> Self:
        """Enforce NCBI rate limits and backoff boundaries."""
        if self.max_backoff_seconds < self.backoff_factor:
            raise ValueError(
                f"max_backoff_seconds ({self.max_backoff_seconds}) must be greater than "
                f"or equal to backoff_factor ({self.backoff_factor})."
            )

        has_api_key = self.api_key is not None and bool(self.api_key.get_secret_value().strip())
        ceiling = (
            NCBI_AUTHENTICATED_RPS_CEILING if has_api_key else NCBI_UNAUTHENTICATED_RPS_CEILING
        )

        if self.requests_per_second is not None and self.requests_per_second > ceiling:
            auth_desc = "with API key" if has_api_key else "without API key"
            raise ValueError(
                f"Configured requests_per_second ({self.requests_per_second}) exceeds NCBI "
                f"supported ceiling ({ceiling} RPS) {auth_desc}. Rate overrides may only lower "
                f"the rate."
            )

        return self

    @property
    def effective_requests_per_second(self) -> float:
        """Return the effective rate limit in requests per second."""
        if self.requests_per_second is not None:
            return self.requests_per_second
        has_api_key = self.api_key is not None and bool(self.api_key.get_secret_value().strip())
        return NCBI_AUTHENTICATED_RPS_CEILING if has_api_key else NCBI_UNAUTHENTICATED_RPS_CEILING
