from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass


@dataclass
class Person:
    name: str
    email_id: str | None = None
    mobile: str | None = None

    def __str__(self) -> str:
        return str(asdict(self))


@dataclass
class Group:
    name: str
    approvers: list[Person]


class Channel(ABC):
    listeners: list[Callable[..., str]]

    def __init__(self) -> None:
        pass

    @abstractmethod
    def send(self, recepients: list[Person]) -> bool:
        raise NotImplementedError()

    @abstractmethod
    def receive(self, message: str) -> None:
        raise NotImplementedError()

    def register_listener(self, callback: Callable[..., str]):
        self.listeners.append(callback)
