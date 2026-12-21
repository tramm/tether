import json

import httpx

from ..logs import get_logger

# Opt-in HTTP debugging (OpenAIProvider(log_http=True)): full request bodies,
# so only at DEBUG and only when asked for.
logger = get_logger("tether.openai.http")


def log_request(req: httpx.Request):
    logger.debug("──▶ %s %s", req.method, req.url)
    if req.content:
        logger.debug("%s", json.dumps(json.loads(req.content), indent=2))


def log_response(res: httpx.Response):
    h = res.headers
    logger.debug(
        "◀── %s  id=%s  tok_remaining=%s  req_remaining=%s",
        res.status_code,
        h.get("x-request-id"),
        h.get("x-ratelimit-remaining-tokens"),
        h.get("x-ratelimit-remaining-requests"),
    )
