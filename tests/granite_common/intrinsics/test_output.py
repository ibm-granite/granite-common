# SPDX-License-Identifier: Apache-2.0

"""
Tests of intrinsics output processing that need no model and no Hugging Face Hub
access.
"""

# Standard
import json

# Third Party
import pytest

# First Party
from granite_common import ChatCompletion, IntrinsicsResultProcessor
from granite_common.base.types import ChatCompletionResponse
from granite_common.intrinsics.output import DropDuplicates

# Transformation rules of the citations intrinsic, without the instruction and
# response format, which output processing doesn't use.
_CITATIONS_CONFIG = {
    "model": None,
    "response_format": None,
    "instruction": None,
    "parameters": None,
    "sentence_boundaries": {"last_message": "r", "documents": "c"},
    "transformations": [
        {"type": "explode", "input_path": [], "target_field": "c"},
        {"type": "drop_duplicates", "input_path": [], "target_fields": ["r", "c"]},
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
        {
            "type": "project",
            "input_path": [],
            "retained_fields": [
                "response_begin",
                "response_end",
                "response_text",
                "citation_doc_id",
                "citation_begin",
                "citation_end",
                "citation_text",
            ],
        },
        {
            "type": "merge_spans",
            "input_path": [],
            "group_fields": [
                "response_begin",
                "response_end",
                "response_text",
                "citation_doc_id",
            ],
            "begin_field": "citation_begin",
            "end_field": "citation_end",
            "text_field": "citation_text",
        },
    ],
}

# Request after input processing, i.e. with sentence boundaries already marked.
_CITATIONS_REQUEST = {
    "messages": [
        {"role": "user", "content": "What do pets do?"},
        {"role": "assistant", "content": "<r0> Dogs bark. <r1> Cats meow."},
    ],
    "extra_body": {
        "documents": [
            {"doc_id": "1", "text": "<c0> Dogs bark at night. <c1> Cats meow."}
        ]
    },
}


def _run_citations(model_output: str) -> list[dict]:
    processor = IntrinsicsResultProcessor(config_dict=_CITATIONS_CONFIG)
    response = ChatCompletionResponse.model_validate(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": model_output},
                }
            ]
        }
    )
    result = processor.transform(
        response, ChatCompletion.model_validate(_CITATIONS_REQUEST)
    )
    return json.loads(result.choices[0].message.content)


@pytest.mark.parametrize(
    "model_output",
    [
        # Model repeats a whole citation record
        '[{"r": 0, "c": [0]}, {"r": 0, "c": [0]}, {"r": 1, "c": [1]}]',
        # Model repeats a document sentence within one record
        '[{"r": 0, "c": [0, 0]}, {"r": 1, "c": [1]}]',
    ],
)
def test_citations_repeated_output_is_deduplicated(model_output):
    """A citation that the model repeats should come back once, not crash the
    ``merge_spans`` step that runs after ``drop_duplicates``."""
    expected = _run_citations('[{"r": 0, "c": [0]}, {"r": 1, "c": [1]}]')
    assert len(expected) == 2
    assert _run_citations(model_output) == expected


def test_drop_duplicates_rule():
    rule = DropDuplicates({}, [], target_fields=["a", "b"])
    records = [
        {"a": 1, "b": "x", "n": 0},
        {"a": 1, "b": "y", "n": 1},
        {"a": 1, "b": "x", "n": 2},
        {"a": True, "b": "x", "n": 3},
        {"a": [1, 2], "b": {"k": 1}, "n": 4},
        {"a": [1, 2], "b": {"k": 1}, "n": 5},
    ]
    result = rule.apply(records, None, None, None)
    # One record per distinct key, in order of first appearance, last record wins.
    assert result == [
        {"a": 1, "b": "x", "n": 2},
        {"a": 1, "b": "y", "n": 1},
        {"a": True, "b": "x", "n": 3},
        {"a": [1, 2], "b": {"k": 1}, "n": 5},
    ]
    # Input is not modified
    assert len(records) == 6
