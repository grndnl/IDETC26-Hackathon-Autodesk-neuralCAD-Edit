from .improved_mixin import ImprovedHarnessMixin
from .gemini import VLM as GeminiVLM


class VLM(ImprovedHarnessMixin, GeminiVLM):
    """Gemini + improved harness (methods come from the mixin)."""
    pass