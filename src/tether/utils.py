import hashlib
import json
import uuid
from typing import Any


def create_id() -> str:
    return str(uuid.uuid4())


def hash(item: dict[str, Any] | list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(item).encode("utf-8")).hexdigest()
