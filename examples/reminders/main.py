import logging

from tether import (
    Agent,
    AgentApp,
    AgentConfig,
    ClientConfig,
    CompletionsModel,
    OpenAIProvider,
)
from tether.event_repo import FileEventRepository

# ResponsesModel
from .tools import get_registry

logger = logging.getLogger(__name__)

AGENT_NAME = "reminders"


def build_app() -> AgentApp:
    """The vendor reminders application: one named agent and its run log
    folder. A function, so importing this module creates no clients."""
    client_config = ClientConfig(model="gpt-5.6")
    model = CompletionsModel(client_config, OpenAIProvider(client_config))
    config = AgentConfig(max_turns=2, input_token_budget=20, output_token_budget=20)
    agent = Agent(model, get_registry(), config, name=AGENT_NAME)
    return AgentApp(agents=[agent], repo=FileEventRepository("./runs"))


def vendor_reminder():
    input_text = "Which active SaaS vendors auto-renew in the next 90 days? Set a reminder 30 days before each renewal"
    logger.debug(f"Goal for the agent - {input_text}")
    response = build_app().execute(AGENT_NAME, goal=input_text)
    print(response)


if __name__ == "__main__":
    vendor_reminder()
