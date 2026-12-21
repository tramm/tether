"""OpenAI 429s: a quota that is used up is permanent; a rate limit is transient."""

import httpx
import openai
import pytest
from builders import make_fake_client

from tether import ApiType
from tether.errors import ApiError, ApiRateLimitError, ApiTransientError

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def rate_limit_error(code: str | None) -> openai.RateLimitError:
    # The SDK passes the inner "error" object as body; .code comes from it.
    body = {"message": "429 from the API", "type": code or "requests", "code": code}
    return openai.RateLimitError("429 from the API", response=httpx.Response(429, request=REQUEST), body=body)


@pytest.mark.parametrize("api_type", [ApiType.COMPLETIONS, ApiType.RESPONSES])
def test_insufficient_quota_is_permanent(api_type: ApiType):
    model = make_fake_client(api_type, exception=rate_limit_error("insufficient_quota")).api
    with pytest.raises(ApiError) as raised:
        model.send({"model": "gpt-5.6", "messages": []})
    assert not isinstance(raised.value, ApiTransientError)
    assert raised.value.code == "insufficient_quota"


@pytest.mark.parametrize("api_type", [ApiType.COMPLETIONS, ApiType.RESPONSES])
def test_other_429s_stay_transient(api_type: ApiType):
    model = make_fake_client(api_type, exception=rate_limit_error(None)).api
    with pytest.raises(ApiRateLimitError):
        model.send({"model": "gpt-5.6", "messages": []})
