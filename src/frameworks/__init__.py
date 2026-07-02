"""Framework plugin interfaces and registry."""

from frameworks.framework_plugin_contract import FrameworkPlugin
from frameworks.framework_plugin_registry import FRAMEWORK_REGISTRY, FrameworkRegistry
from frameworks import kai0 as kai0

__all__ = ["FRAMEWORK_REGISTRY", "FrameworkPlugin", "FrameworkRegistry"]
