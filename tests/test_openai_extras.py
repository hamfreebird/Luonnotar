"""Fast tests for OpenAI-facing helpers added for the extended service."""

import json
import math

import numpy as np

from luonnotar.response_format import validate_response_format
from luonnotar.sampling import token_logprob_entry


def test_token_logprob_entry_matches_log_softmax():
    logits = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    entry = token_logprob_entry(logits, 1, top_n=2)
    lse = math.log(sum(math.exp(float(v)) for v in logits))
    assert entry["token_id"] == 1
    assert abs(entry["logprob"] - (1.0 - lse)) < 1e-6
    assert [i for i, _ in entry["top"]] == [2, 1]
    assert abs(entry["top"][0][1] - (2.0 - lse)) < 1e-6


def test_json_object_validation_normalizes_content():
    ok, normalized, err = validate_response_format('```json\n{"b": 2, "a": 1}\n```', {"type": "json_object"})
    assert ok and not err
    assert json.loads(normalized) == {"a": 1, "b": 2}
    ok, _, err = validate_response_format("not json", {"type": "json_object"})
    assert not ok and "valid JSON" in err


def test_json_schema_validation():
    rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "person",
            "schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    }
    assert validate_response_format('{"name":"Ada","age":36}', rf)[0]
    assert not validate_response_format('{"name":"Ada","extra":1}', rf)[0]
    assert not validate_response_format('{"name":"Ada","age":-1}', rf)[0]
    assert not validate_response_format('[1,2]', rf)[0]
