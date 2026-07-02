"""Framework plugin interfaces and registry."""

from frameworks.framework_plugin_contract import FrameworkPlugin
from frameworks.framework_plugin_registry import FRAMEWORK_REGISTRY, FrameworkRegistry
from frameworks.kai0.framework_adapter import KAI0_PLUGIN as KAI0_PLUGIN  # registers kai0 on import

__all__ = ["FRAMEWORK_REGISTRY", "FrameworkPlugin", "FrameworkRegistry", "KAI0_PLUGIN"]
