import httpx
from openai import OpenAI

from ..config import ClientConfig
from ..model import Provider
from .utils import log_request, log_response


class OpenAIProvider(Provider[OpenAI]):
    _client: OpenAI

    def __init__(self, config: ClientConfig, log_http: bool = False) -> None:
        super().__init__(config)
        # No SDK retries: the adapter's @retry owns backoff.
        hooks = (
            {"request": [log_request], "response": [log_response]} if log_http else {}
        )
        self._client = OpenAI(
            http_client=httpx.Client(event_hooks=hooks),
            max_retries=0,
            timeout=config.timeout_s,
        )

    @property
    def client(self) -> OpenAI:
        return self._client
