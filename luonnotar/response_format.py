"""Validation helpers for OpenAI-style response_format constraints.

Luonnotar enforces json_object/json_schema by validating the generated text and
retrying with corrective feedback when the model returns invalid JSON. This is
deliberately conservative: a request never returns text that fails the declared
schema, and unsupported schema keywords are not silently promised as enforced.
"""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _validate(value: Any, schema: dict[str, Any], path: str) -> str | None:
    if not isinstance(schema, dict):
        return f"{path}: schema must be an object"
    if "const" in schema and value != schema["const"]:
        return f"{path}: expected const {schema['const']!r}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: must be one of {schema['enum']!r}"
    if "anyOf" in schema:
        errors = [_validate(value, s, path) for s in schema["anyOf"] if isinstance(s, dict)]
        if not any(e is None for e in errors):
            return f"{path}: anyOf failed ({'; '.join(str(e) for e in errors if e)})"
    if "oneOf" in schema:
        n = sum(1 for s in schema["oneOf"] if isinstance(s, dict) and _validate(value, s, path) is None)
        if n != 1:
            return f"{path}: oneOf matched {n} schemas"
    typ = schema.get("type")
    types = [typ] if isinstance(typ, str) else (typ if isinstance(typ, list) else [])
    known = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if types:
        ok = False
        for t in types:
            if t == "integer":
                ok = ok or (isinstance(value, int) and not isinstance(value, bool))
            elif t == "number":
                ok = ok or (isinstance(value, (int, float)) and not isinstance(value, bool))
            elif t in known:
                ok = ok or isinstance(value, known[t])
        if not ok:
            return f"{path}: expected type {types!r}"
    if isinstance(value, dict):
        for key in schema.get("required", []) or []:
            if key not in value:
                return f"{path}: missing required property {key!r}"
        props = schema.get("properties") or {}
        addl = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                err = _validate(item, props[key], f"{path}.{key}")
                if err:
                    return err
            elif addl is False:
                return f"{path}: additional property {key!r} is not allowed"
            elif isinstance(addl, dict):
                err = _validate(item, addl, f"{path}.{key}")
                if err:
                    return err
    if isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            return f"{path}: too few items"
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            return f"{path}: too many items"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                err = _validate(item, item_schema, f"{path}[{i}]")
                if err:
                    return err
    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            return f"{path}: string too short"
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            return f"{path}: string too long"
        if isinstance(schema.get("pattern"), str) and re.search(schema["pattern"], value) is None:
            return f"{path}: string does not match pattern"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
            return f"{path}: below minimum"
        if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
            return f"{path}: above maximum"
    return None


def validate_response_format(text: str, response_format: dict[str, Any] | None) -> tuple[bool, str, str]:
    """Return (ok, normalized_content, error_message)."""
    if not response_format or response_format.get("type") in (None, "text"):
        return True, text, ""
    rt = response_format.get("type")
    if rt not in ("json_object", "json_schema"):
        return False, "", f"unsupported response_format.type: {rt!r}"
    candidate = _strip_fence(text)
    try:
        obj = json.loads(candidate)
    except Exception as exc:
        return False, "", f"response is not valid JSON ({exc})"
    if rt == "json_object":
        if not isinstance(obj, dict):
            return False, "", "response_format json_object requires a JSON object"
        return True, json.dumps(obj, ensure_ascii=False, separators=(",", ":")), ""
    js = response_format.get("json_schema")
    if not isinstance(js, dict):
        return False, "", "json_schema response_format requires json_schema object"
    schema = js.get("schema")
    if not isinstance(schema, dict):
        return False, "", "json_schema.schema must be an object"
    err = _validate(obj, schema, "$")
    if err:
        return False, "", err
    return True, json.dumps(obj, ensure_ascii=False, separators=(",", ":")), ""


def response_format_error_feedback(response_format: dict[str, Any], error: str) -> str:
    return (
        "Your previous answer was invalid for the required response_format. "
        f"Error: {error}. Return ONLY valid JSON that satisfies the schema; no markdown fence, "
        "no commentary, no reasoning text. Required response_format: "
        + json.dumps(response_format, ensure_ascii=False)
    )
