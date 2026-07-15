"""Azure Foundry provider exports."""

from providers.defaults import AZURE_FOUNDRY_DEFAULT_BASE

from .client import AzureFoundryProvider

__all__ = [
    "AZURE_FOUNDRY_DEFAULT_BASE",
    "AzureFoundryProvider",
]
