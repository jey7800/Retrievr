"""Host taxonomies (ADR 0017): a host's own document types replace the investor-relations
ones in every prompt and LLM schema; without one, nothing changes."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from retrievr import Retrievr
from retrievr.classify import FALLBACK_SYSTEM, fallback_system, label_batch_model
from retrievr.config import Settings, StateSettings
from retrievr.learn import (
    ENDPOINTS_ADDENDUM,
    FILTER_SYSTEM,
    STRUCTURE_SYSTEM,
    Filter,
    compile_request,
    endpoints_addendum,
    filter_model,
    filter_system,
    rules_reply_model,
    structure_system,
)
from retrievr.llm import Message
from retrievr.taxonomy import DOCUMENT_TYPES, INVESTOR_RELATIONS, Taxonomy

PRODUCTS = Taxonomy.custom(
    types={
        "general_conditions": "General terms and conditions of an insurance product",
        "product_information": "Insurance product information document (IPID)",
    },
    collects="insurance product documents of bank websites",
    leave_out="documents of other products than the one requested",
)


def test_default_taxonomy_keeps_every_prompt_as_written() -> None:
    assert INVESTOR_RELATIONS.is_default
    assert structure_system(INVESTOR_RELATIONS) == STRUCTURE_SYSTEM
    assert endpoints_addendum(INVESTOR_RELATIONS) == ENDPOINTS_ADDENDUM
    assert filter_system(INVESTOR_RELATIONS) == FILTER_SYSTEM
    assert fallback_system(INVESTOR_RELATIONS) == FALLBACK_SYSTEM
    assert filter_model(tuple(DOCUMENT_TYPES)) is Filter


def test_custom_taxonomy_replaces_investor_relations_wording() -> None:
    prompts = [
        structure_system(PRODUCTS),
        endpoints_addendum(PRODUCTS),
        filter_system(PRODUCTS),
        fallback_system(PRODUCTS),
    ]
    for prompt in prompts:
        assert "investor-relations" not in prompt
        assert "debt investors" not in prompt
    assert "insurance product documents of bank websites" in prompts[0]
    assert "General terms and conditions" in prompts[0]
    assert "documents of other products" in prompts[0]
    assert "legal or cookie documents" not in prompts[0]  # terms are legal documents
    assert "results_presentation" not in prompts[2]
    assert PRODUCTS.ids == ("general_conditions", "product_information", "other")


def test_custom_taxonomy_schemas_only_accept_its_types() -> None:
    model = filter_model(PRODUCTS.ids)
    assert model.model_validate({"types": ["general_conditions"]}).types == ["general_conditions"]
    with pytest.raises(ValidationError):
        model.model_validate({"types": ["annual_report"]})
    schema = str(label_batch_model(PRODUCTS.ids).model_json_schema())
    assert "product_information" in schema and "annual_report" not in schema
    rules = str(rules_reply_model(PRODUCTS.ids).model_json_schema())
    assert "general_conditions" in rules and "pillar3" not in rules


def test_type_ids_must_be_snake_case() -> None:
    with pytest.raises(ValueError, match="snake_case"):
        Taxonomy.custom({"General Conditions": "x"}, collects="x")


class _FilterLLM:
    def __init__(self) -> None:
        self.system = ""

    def structured(
        self, messages: Sequence[Message], schema: type[Any], *, step: str, **_: object
    ) -> Any:
        self.system = str(messages[0]["content"])
        return schema.model_validate({"types": ["general_conditions", "product_information"]})


def test_request_is_compiled_with_the_custom_types() -> None:
    llm = _FilterLLM()
    # "press releases" would add press_release with the investor-relations taxonomy
    request = "conditions générales et fiche IPID, pas de press releases"
    compiled = compile_request(llm, request, today=date(2026, 12, 10), taxonomy=PRODUCTS)
    assert compiled.types == ["general_conditions", "product_information"]
    assert "- product_information: Insurance product information document" in llm.system


def test_settings_give_the_taxonomy(tmp_path: Path) -> None:
    config = tmp_path / "retrievr.toml"
    config.write_text(
        f'[state]\nstate_dir = "{(tmp_path / "state").as_posix()}"\n\n[taxonomy]\n'
        'collects = "insurance product documents of bank websites"\n'
        'types = { general_conditions = "General terms and conditions" }\n',
        encoding="utf-8",
    )
    assert Retrievr(config).taxonomy.ids == ("general_conditions", "other")
    default = Settings(state=StateSettings(state_dir=tmp_path / "default"))
    assert Retrievr(settings=default).taxonomy is INVESTOR_RELATIONS
