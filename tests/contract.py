"""Contract helpers: validators for docs/contract/openapi.yaml components.

Loads the YAML once, registers it as a `referencing` resource under a URN,
and resolves "#/components/..." pointers inside the same document only —
no network. Used by tests/test_contract.py (TC-C1..C7, C9) and
tests/test_analyze.py.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

CONTRACT_PATH = Path(__file__).resolve().parent.parent / "docs" / "contract" / "openapi.yaml"
CONTRACT_URI = "urn:vai:contract"

_SCHEMA_KEYS = (
    "$ref",
    "type",
    "properties",
    "enum",
    "pattern",
    "const",
    "items",
    "allOf",
    "oneOf",
    "if",
)


@lru_cache(maxsize=1)
def contract_document() -> dict[str, Any]:
    """The parsed openapi.yaml (cached; tests must not mutate it)."""
    with CONTRACT_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def _registry() -> Registry:
    resource = Resource.from_contents(
        contract_document(), default_specification=DRAFT202012
    )
    return Registry().with_resource(CONTRACT_URI, resource)


def component_validator(component: str) -> Draft202012Validator:
    """Validator for a `#/components/<section>/<name>` component."""
    if not component.startswith("#/components/"):
        raise ValueError(f"not a contract component pointer: {component!r}")
    return Draft202012Validator(
        {"$ref": f"{CONTRACT_URI}{component}"}, registry=_registry()
    )


def validate_component(component: str, instance: Any) -> None:
    """Raise jsonschema.ValidationError when `instance` violates the component."""
    component_validator(component).validate(instance)


def schema_validator(schema: dict[str, Any]) -> Draft202012Validator:
    """Validator for an in-document schema, resolving local $refs."""
    resolved = dict(schema)
    ref = resolved.get("$ref")
    if isinstance(ref, str) and ref.startswith("#"):
        resolved["$ref"] = CONTRACT_URI + ref
    return Draft202012Validator(resolved, registry=_registry())


def _is_schema(node: dict[str, Any]) -> bool:
    return any(key in node for key in _SCHEMA_KEYS)


def iter_examples(
    node: Any | None = None, prefix: str = ""
) -> Iterator[tuple[str, dict[str, Any], Any]]:
    """Yield (where, schema, value) for every example in the document.

    Covers OpenAPI media types (`example`, or `examples: {name: {value}}`
    next to a `schema`) and JSON-Schema `examples` arrays (the schema itself
    carries the examples). `where` is a slash path for failure messages.
    """
    if node is None:
        node = contract_document()
    if isinstance(node, dict):
        schema = node.get("schema")
        if "example" in node and schema is not None:
            yield f"{prefix}/example", schema, node["example"]
        if "examples" in node:
            examples = node["examples"]
            if isinstance(examples, dict):
                for name, item in examples.items():
                    if (
                        isinstance(item, dict)
                        and "value" in item
                        and schema is not None
                    ):
                        yield f"{prefix}/examples/{name}", schema, item["value"]
            elif isinstance(examples, list) and schema is None and _is_schema(node):
                for index, item in enumerate(examples):
                    yield f"{prefix}/examples/{index}", node, item
        for key, value in node.items():
            if key in ("example", "examples", "schema"):
                continue
            yield from iter_examples(value, f"{prefix}/{key}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from iter_examples(item, f"{prefix}/{index}")
