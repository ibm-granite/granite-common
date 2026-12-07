# SPDX-License-Identifier: Apache-2.0

__doc__ = """
Tests for helper functions in granite_common.util
"""

# Standard
import types

# Third Party
import pytest
import torch

# First Party
from granite_common.util import generate_with_transformers

_EOS = 0


class _FakeTokenizer:
    """Minimal stand-in for a Hugging Face tokenizer whose pad token is the same as
    its EOS token, as with the Granite 3.x tokenizers. Token ``n`` decodes to the
    letter ``chr(ord('a') + n - 1)``."""

    eos_token_id = _EOS

    def decode(self, tokens):
        return "".join(
            "" if int(t) == _EOS else chr(ord("a") + int(t) - 1) for t in tokens
        )

    def batch_decode(self, token_lists):
        return [self.decode(t) for t in token_lists]


class _FakeModel:
    """Returns canned ``generate()`` output: one prompt token followed by the
    sequences passed to the constructor."""

    def __init__(self, generated: list[list[int]], vocab_size: int = 8):
        self.generated = generated
        self.vocab_size = vocab_size

    def generate(self, input_tokens, **kwargs):
        prompt = input_tokens.repeat(len(self.generated), 1)
        sequences = torch.cat([prompt, torch.tensor(self.generated)], dim=1)
        scores = None
        if kwargs.get("output_scores"):
            scores = tuple(
                torch.zeros(len(self.generated), self.vocab_size)
                for _ in range(len(self.generated[0]))
            )
        return types.SimpleNamespace(sequences=sequences, scores=scores)


@pytest.mark.parametrize("output_scores", [False, True])
def test_generate_with_transformers_padded_and_empty(output_scores):
    """
    With n > 1, sequences that finish early are padded out to the length of the
    longest one. When the pad token is the EOS token, a shorter sequence contains
    several EOS tokens. A sequence can also contain nothing but EOS. Neither case
    should crash, and the padding must not leak into the result.
    """
    model = _FakeModel(
        [
            [1, 2, 3, 4],  # Ran to max length, no EOS
            [1, 2, _EOS, _EOS],  # Finished early, then padded with EOS
            [_EOS, _EOS, _EOS, _EOS],  # Empty completion
        ]
    )
    generate_input = {"input_tokens": torch.tensor([[5]])}
    if output_scores:
        generate_input["output_scores"] = True

    result = generate_with_transformers(_FakeTokenizer(), model, generate_input, {})

    assert [c.message.content for c in result.choices] == ["abcd", "ab", ""]
    if output_scores:
        assert [len(c.logprobs.content) for c in result.choices] == [4, 2, 0]
        assert [t.token for t in result.choices[1].logprobs.content] == ["a", "b"]
