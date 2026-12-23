# SPDX-License-Identifier: Apache-2.0

"""
Tests that the sentence offsets produced by the ``decode_sentences`` rule point at
the right characters of the caller's original strings, including when sentences are
separated by newlines or by more than one space.
"""

# Standard
import json

# Third Party
import pytest

# First Party
from granite_common import ChatCompletion
from granite_common.base.types import ChatCompletionResponse
from granite_common.intrinsics.input import IntrinsicsRewriter, mark_sentence_spans
from granite_common.intrinsics.output import IntrinsicsResultProcessor

# Same transformations and sentence boundary settings as the io.yaml of the
# citations intrinsic, minus the instruction and response format.
_CITATIONS_CONFIG = {
    "model": None,
    "response_format": None,
    "instruction": None,
    "parameters": None,
    "sentence_boundaries": {"last_message": "r", "documents": "c"},
    "transformations": [
        {"type": "explode", "input_path": [], "target_field": "c"},
        {
            "type": "decode_sentences",
            "source": "last_message",
            "input_path": [None, "r"],
            "output_names": {
                "begin": "response_begin",
                "end": "response_end",
                "text": "response_text",
            },
        },
        {
            "type": "decode_sentences",
            "source": "documents",
            "input_path": [None, "c"],
            "output_names": {
                "document_id": "citation_doc_id",
                "begin": "citation_begin",
                "end": "citation_end",
                "text": "citation_text",
            },
        },
    ],
}

_DOCS = [
    "Paris is the capital of France.\n\nIt has about two million residents.  "
    "The Seine flows through it.",
    "\nLyon is a city in France.\nIt is known for its food.",
]
_RESPONSE = (
    "Paris is the French capital.\nAbout two million people live there.\n\n"
    "Lyon is known for food."
)


def _run_citations(model_output: list[dict]) -> list[dict]:
    request = ChatCompletion.model_validate(
        {
            "messages": [
                {"role": "user", "content": "Tell me about French cities."},
                {"role": "assistant", "content": _RESPONSE},
            ],
            "extra_body": {
                "documents": [
                    {"doc_id": str(i), "text": text} for i, text in enumerate(_DOCS)
                ]
            },
        }
    )
    rewritten = IntrinsicsRewriter(config_dict=_CITATIONS_CONFIG).transform(request)
    response = ChatCompletionResponse.model_validate(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(model_output),
                    },
                }
            ]
        }
    )
    result = IntrinsicsResultProcessor(config_dict=_CITATIONS_CONFIG).transform(
        response, rewritten
    )
    return json.loads(result.choices[0].message.content)


def test_citation_offsets_match_original_strings():
    """Offsets must index into the original response and document text, even when
    sentences are separated by newlines or double spaces."""
    records = _run_citations(
        [{"r": 0, "c": [0]}, {"r": 1, "c": [1]}, {"r": 2, "c": [4]}]
    )
    assert len(records) == 3
    for record in records:
        doc = _DOCS[int(record["citation_doc_id"])]
        assert (
            _RESPONSE[record["response_begin"] : record["response_end"]]
            == record["response_text"]
        )
        assert (
            doc[record["citation_begin"] : record["citation_end"]]
            == (record["citation_text"])
        )

    second = records[1]
    assert _RESPONSE[second["response_begin"] :].startswith("About two million")
    assert _DOCS[0][second["citation_begin"] :].startswith("It has about")

    third = records[2]
    assert _RESPONSE[third["response_begin"] :].startswith("Lyon is known")
    assert third["citation_doc_id"] == "1"
    assert _DOCS[1][third["citation_begin"] :].startswith("It is known")


@pytest.mark.parametrize(
    "text",
    [
        "One. Two. Three.",
        "One.\n\nTwo.  Three.\n",
        "  Leading space. And a second sentence.",
        "",
    ],
)
def test_mark_sentence_spans_round_trip(text):
    """Removing the tags gives back the original text, and single-space separated
    text is tagged exactly as before."""
    # Third Party
    import nltk

    splitter = nltk.tokenize.punkt.PunktSentenceTokenizer()
    spans = list(splitter.span_tokenize(text))
    tagged, next_index = mark_sentence_spans(text, spans, "c", 3)
    assert next_index == 3 + len(spans)
    untagged = tagged
    for i in range(3, next_index):
        untagged = untagged.replace(f"<c{i}> ", "", 1)
    assert untagged == text


def test_mark_sentence_spans_single_space_unchanged():
    """Text whose sentences are separated by single spaces gets the same tagging
    that the model has always seen."""
    text = "One. Two. Three."
    tagged, _ = mark_sentence_spans(text, [(0, 4), (5, 9), (10, 16)], "c")
    assert tagged == "<c0> One. <c1> Two. <c2> Three."
