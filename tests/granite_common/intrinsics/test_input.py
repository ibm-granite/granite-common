# SPDX-License-Identifier: Apache-2.0

__doc__ = """
Tests for input processing of intrinsics that do not require a model or access
to Hugging Face Hub.
"""

# Third Party
import pytest

# First Party
from granite_common import ChatCompletion, IntrinsicsRewriter

pytest.importorskip("nltk")


def _make_rewriter(**overrides) -> IntrinsicsRewriter:
    config = {
        "model": None,
        "response_format": None,
        "transformations": None,
        "instruction": None,
        "parameters": None,
        "sentence_boundaries": {"last_message": "i", "documents": "c"},
    }
    config.update(overrides)
    return IntrinsicsRewriter(config_dict=config)


def _make_request() -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "messages": [
                {"role": "user", "content": "Do pets make noise?"},
                {"role": "assistant", "content": "Dogs bark. Cats meow."},
            ],
            "extra_body": {
                "documents": [{"doc_id": "1", "text": "Dogs bark at night. Cats meow."}]
            },
        }
    )


@pytest.mark.parametrize("instruction", [None, "Check: {last_message}"])
def test_sentence_boundaries_do_not_modify_input(instruction):
    """
    Marking sentence boundaries must not modify the caller's request, so the same
    request can be passed through several intrinsics or the same intrinsic twice.
    """
    rewriter = _make_rewriter(instruction=instruction)
    request = _make_request()
    original = request.model_dump()

    first = rewriter.transform(request)
    assert request.model_dump() == original

    # Rewriting the same request again must give the same result, not text with
    # sentence boundaries marked twice.
    second = rewriter.transform(request)
    assert second.model_dump() == first.model_dump()

    message_ix = -1 if instruction is None else -2
    assert first.messages[message_ix].content == "<i0> Dogs bark. <i1> Cats meow."
