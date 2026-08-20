from .improved_mixin import ImprovedHarnessMixin
from .anthropic import VLM as AnthropicVLM


class VLM(ImprovedHarnessMixin, AnthropicVLM):
    """Claude + improved harness (all methods come from ImprovedHarnessMixin)."""
    pass
