"""Adapter registry for dataset plugins."""

from typing import Any, TypeVar

from robo_train.data.adapters.base_adapter import BaseAdapter


AdapterT = TypeVar("AdapterT", bound=BaseAdapter)


class AdapterRegistry:
    """Name-to-adapter registry for dataset plugins."""

    def __init__(self) -> None:
        self._registry: dict[str, type[BaseAdapter]] = {}

    def register(self, name: str, adapter_cls: type[AdapterT]) -> None:
        """Register an adapter class by name."""
        if name in self._registry:
            raise ValueError(f"adapter already registered: {name!r}")
        self._registry[name] = adapter_cls

    def create(self, name: str, **kwargs: Any) -> BaseAdapter:
        """Instantiate a registered adapter by name."""
        if name not in self._registry:
            known = ", ".join(sorted(self._registry)) or "<none>"
            raise KeyError(f"unknown adapter {name!r}; known: {known}")
        return self._registry[name](**kwargs)

    def names(self) -> list[str]:
        """Return registered adapter names."""
        return sorted(self._registry)


ADAPTER_REGISTRY = AdapterRegistry()
