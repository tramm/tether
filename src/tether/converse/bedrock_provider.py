from typing import TYPE_CHECKING

import boto3
from botocore.config import Config

from ..config import ClientConfig
from ..errors import AgentError
from ..model import Provider

if TYPE_CHECKING:
    from types_boto3_bedrock_runtime import BedrockRuntimeClient

else:
    BedrockRuntimeClient = object


class BedrockProvider(Provider[BedrockRuntimeClient]):
    _client: BedrockRuntimeClient

    def __init__(self, config: ClientConfig):
        super().__init__(config)
        if not self.config or not self.config.model or not self.config.region:
            raise AgentError("Invalid Bedrock Provider configuration")
        # No SDK retries: the adapter's @retry owns backoff.
        bedrock_config = Config(
            retries={
                "mode": "standard",
                "total_max_attempts": 1,
            },
            region_name=self.config.region,
            connect_timeout=self.config.timeout_s,
            read_timeout=self.config.timeout_s,
        )
        # types-boto3 declares an overload per AWS service; those not installed are
        # unknown, so the overloaded function is "partially unknown" under strict.
        self._client = boto3.client("bedrock-runtime", config=bedrock_config)  # pyright: ignore[reportUnknownMemberType]

    @property
    def client(self) -> BedrockRuntimeClient:
        return self._client
