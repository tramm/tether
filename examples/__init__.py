from .horoscope.main import get_my_horoscope as get_my_horoscope
from .reminders.main import vendor_reminder as vendor_reminder
from .reminders.tools import get_registry as get_registry
from .reminders.tools import tool_list as tool_list

APP_TOOLS = {"reminders": tool_list}
