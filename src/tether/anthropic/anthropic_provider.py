import anthropic

from ..config import ClientConfig
from ..model import Provider


class AnthropicProvider(Provider[anthropic.Anthropic]):
    """The Anthropic client. Credentials as the SDK resolves them (ANTHROPIC_API_KEY, …)."""

    _client: anthropic.Anthropic

    def __init__(self, config: ClientConfig) -> None:
        super().__init__(config)
        # No SDK retries: the adapter's @retry owns backoff (docs/anthropic_adapter.md, section 4).
        self._client = anthropic.Anthropic(max_retries=0, timeout=config.timeout_s)

    @property
    def client(self) -> anthropic.Anthropic:
        return self._client
