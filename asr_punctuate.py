"""
ASR punctuation pass-through.

The live translator should preserve ASR text as-is after dictionary/rule
correction. Spaces are meaningful and must not be collapsed, removed, or used
as pause markers. Punctuation is not converted, inserted, or stripped here.
"""


class Punctuator:
    """Compatibility wrapper: keep the old API, but do not mutate text."""

    def __init__(self, sample_rate=16000, energy_threshold=0.008):
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold

    def punctuate(self, text, final=False, audio=None, part_audios=None):
        return text
