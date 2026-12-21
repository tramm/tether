import logging
from typing import Any

from tether import (
    Agent,
    AgentApp,
    AgentConfig,
    ClientConfig,
    Model,
    OpenAIProvider,
    ResponsesModel,
    ToolRegistry,
)
from tether.event_repo import FileEventRepository

from .tools import get_horoscope

logger = logging.getLogger(__name__)

AGENT_NAME = "horoscope"


def build_app() -> AgentApp:
    """The horoscope application: one named agent and its run log folder.
    A function, so importing this module creates no clients."""
    registry = ToolRegistry()
    registry.add(get_horoscope)
    client_config = ClientConfig(model="gpt-5.6")
    model: Model[Any] = ResponsesModel(client_config, OpenAIProvider(client_config))
    config = AgentConfig(max_turns=2, input_token_budget=2000, output_token_budget=2000)
    agent = Agent(model, registry, config, name=AGENT_NAME)
    return AgentApp(agents=[agent], repo=FileEventRepository("./runs"))


def get_my_horoscope() -> None:
    input_text = "what does my horoscope look like , im a sagitarrius"
    logger.debug(f"Goal for the agent - {input_text}")
    response = build_app().execute(AGENT_NAME, goal=input_text)
    print(response)


if __name__ == "__main__":
    get_my_horoscope()
