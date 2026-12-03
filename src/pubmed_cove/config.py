"""Central configuration, read from environment variables / a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Secrets
    openai_api_key: str | None = None
    hf_token: str | None = None

    # Models
    embedding_model: str = "text-embedding-3-small"
    draft_model: str = "gpt-4o-mini"
    claims_model: str = "gpt-4o"
    verify_model: str = "gpt-4o-mini"
    revise_model: str = "gpt-4o-mini"

    # LLM client behaviour
    llm_timeout: float = 60.0
    llm_max_retries: int = 2

    # Verification loop
    max_revisions: int = 2

    # Retrieval / data
    retrieval_k: int = 3
    sample_size: int = 100
    dataset: str = "qiaojin/PubMedQA"
    dataset_config: str = "pqa_labeled"
    persist_directory: str = "data/chroma_store"
    collection_name: str = "pubmed_abstracts"

    def require_keys(self) -> tuple[str, str]:
        """Return (openai_api_key, hf_token) or raise a clear error if either is missing."""
        missing = [
            name
            for name, value in (
                ("OPENAI_API_KEY", self.openai_api_key),
                ("HF_TOKEN", self.hf_token),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                f"Missing required environment variable(s): {', '.join(missing)}. "
                "Set them in your environment or in a .env file (see .env.example)."
            )
        return self.openai_api_key, self.hf_token  # type: ignore[return-value]


@lru_cache
def get_settings() -> Settings:
    return Settings()
