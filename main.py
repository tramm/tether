"""The HTTP API for the horoscope example: uvicorn main:api --factory"""

import os

from fastapi import FastAPI

from examples.horoscope.main import build_app
from tether.api.http import create_api


def approver_tokens() -> dict[str, str]:
    """Token -> approver, from APPROVER_TOKENS="ram:<token>,sam:<token>"."""
    tokens: dict[str, str] = {}
    for pair in os.environ.get("APPROVER_TOKENS", "").split(","):
        name, _, token = pair.strip().partition(":")
        if name and token:
            tokens[token] = name
    return tokens


def api() -> FastAPI:
    """The HTTP API for the horoscope app: uvicorn main:api --factory"""
    return create_api(build_app(), approver_tokens())
