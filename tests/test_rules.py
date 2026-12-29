"""Tests for the public rule and operation `StrEnum` vocabularies (`shaperules.rules`)."""
from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _dialect, adapters, dtypes, rules
from shaperules.adapters import AdapterOp, AdapterStep
from shaperules.chains import _SHAPE_RULES, Chain, Ref, Step
from shaperules.rules import Product, Reduction, Rule


def test_exports_and_identity() -> None:
    assert sr.Rule is Rule
    assert sr.AdapterOp is AdapterOp is rules.AdapterOp is adapters.AdapterOp
    assert sr.Product is Product
    assert sr.Reduction is Reduction
    for name in ("Rule", "AdapterOp", "Product", "Reduction"):
        assert name in sr.__all__
        assert name in rules.__all__


def test_enum_vocabularies_match_library_tables() -> None:
    assert set(Rule) == _dialect.RULES | {Rule.RAVEL}
    assert set(_SHAPE_RULES) < set(Rule)
    assert set(AdapterOp) < set(Rule)
    assert set(Product) < set(Rule)
    assert set(sr.reduce_shape_names()) | set(dtypes.reduction_names()) == set(Reduction)
    assert set(dtypes.product_names()) == set(Product)


def test_enum_interop_pickle_and_json() -> None:
    for member in (*Rule, *AdapterOp, *Product, *Reduction):
        assert str(member) == member.value
        assert member == member.value
        assert hash(member) == hash(member.value)
        assert json.loads(json.dumps(member)) == member.value
        for protocol in (0, 2, 4, 5):
            assert pickle.loads(pickle.dumps(member, protocol)) is member

    for op in AdapterOp:
        matching_rule = Rule(op.value)
        assert op == matching_rule
        assert hash(op) == hash(matching_rule)
        assert AdapterOp(matching_rule) is op
        assert Rule(op) is matching_rule

    for product in Product:
        matching_rule = Rule(product.value)
        assert product == matching_rule
        assert hash(product) == hash(matching_rule)
        assert Product(matching_rule) is product
        assert Rule(product) is matching_rule


@pytest.mark.parametrize("rule", sorted(_SHAPE_RULES, key=str))
def test_step_accepts_every_shape_rule_enum_and_string(rule: Rule) -> None:
    by_enum = Step(rule, Ref("x"))
    by_str = Step(rule.value, Ref("x"))
    assert by_enum.rule is rule
    assert by_str.rule is rule
    assert by_enum == by_str
    for protocol in (0, 2, 4, 5):
        rebuilt = pickle.loads(pickle.dumps(by_enum, protocol))
        assert rebuilt == by_enum
        assert rebuilt.rule is rule


@pytest.mark.parametrize("op", list(AdapterOp))
def test_step_accepts_adapter_op(op: AdapterOp) -> None:
    step = Step(op, Ref("x"))
    assert step.rule is Rule(op.value)
    assert AdapterStep(op).to_step(Ref("x")).rule is Rule(op.value)
    assert AdapterStep(Rule(op.value)).op is op
    assert AdapterStep(op.value).op is op


def test_step_and_adapter_step_reject_invalid_rules() -> None:
    with pytest.raises(ValueError, match="unknown shape rule"):
        Step("not_a_rule", Ref("x"))
    with pytest.raises(ValueError, match="unknown shape rule"):
        Step(Rule.CAN_CAST, Ref("x"))
    with pytest.raises(TypeError, match="Rule or str"):
        Step(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Rule or str"):
        Step(np.str_("matmul"), Ref("x"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="AdapterStep op must be one of"):
        AdapterStep(Rule.MATMUL)
    with pytest.raises(ValueError, match="AdapterStep op must be one of"):
        AdapterStep("not_an_op")


@pytest.mark.parametrize(
    ("rule", "operands", "kwargs"),
    [
        (Rule.BROADCAST, [("n",), ("n", "k")], {}),
        (Rule.MATMUL, [("n", "k"), ("n", "k")], {"expect": ("n", "n")}),
        (Rule.CONCATENATE, [(2, 3), (3, 2)], {"axis": 0}),
        (Rule.STACK, [(2, 3), (3, 2)], {"axis": 0}),
    ],
)
def test_repairs_accepts_rule_enum_equivalently(
    rule: Rule, operands: list[Any], kwargs: dict[str, Any]
) -> None:
    for dialect in (sr, sr.library("torch"), sr.library("jax")):
        assert dialect.repairs(rule, operands, **kwargs) == dialect.repairs(rule.value, operands, **kwargs)
        fn = getattr(dialect, rule.value)
        assert dialect.repairs(rule, operands, **kwargs) == dialect.repairs(fn, operands, **kwargs)


def test_repairs_rejects_invalid_rule_values() -> None:
    with pytest.raises(ValueError, match="broadcast, matmul, concatenate and stack"):
        sr.repairs(Rule.RESHAPE, [(2,)])
    with pytest.raises(ValueError, match="broadcast, matmul, concatenate and stack"):
        sr.repairs(AdapterOp.RESHAPE, [(2,)])
    with pytest.raises(ValueError, match="broadcast, matmul, concatenate and stack"):
        sr.repairs("nope", [(2,)])
    with pytest.raises(sr.UnsupportedArgument):
        sr.repairs(np.str_("matmul"), [(2, 3), (3, 2)])  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.repairs(Reduction.SUM, [(2, 3)])  # type: ignore[arg-type]


@pytest.mark.parametrize("reduction", list(Reduction))
def test_reduce_shape_accepts_every_reduction_enum(reduction: Reduction) -> None:
    for dialect in (sr, sr.library("torch"), sr.library("mlx"), sr.library("array-api-strict")):
        assert dialect.reduce_shape(reduction, (2, 3), axis=0) == dialect.reduce_shape(
            reduction.value, (2, 3), axis=0
        )


def test_reduce_shape_and_dtype_reject_invalid_enums_and_types() -> None:
    with pytest.raises(sr.UnsupportedArgument):
        sr.reduce_shape(Rule.MATMUL, (2, 3), axis=0)  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.reduce_shape(np.str_("sum"), (2, 3), axis=0)  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.reduce_dtype(Rule.MATMUL, "int8")  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.reduce_dtype(np.str_("sum"), "int8")  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.product_dtype(Reduction.SUM, "int8", "int8")  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        sr.product_dtype(np.str_("matmul"), "int8", "int8")  # type: ignore[arg-type]


@pytest.mark.parametrize("reduction", list(Reduction))
def test_reduce_dtype_accepts_every_reduction_enum(reduction: Reduction) -> None:
    assert sr.reduce_dtype(reduction, "int8") == sr.reduce_dtype(reduction.value, "int8")


@pytest.mark.parametrize("product", list(Product))
def test_product_dtype_accepts_product_and_rule_enums(product: Product) -> None:
    as_rule = Rule(product.value)
    expected = sr.product_dtype(product.value, "int8", "uint8")
    assert sr.product_dtype(product, "int8", "uint8") == expected
    assert sr.product_dtype(as_rule, "int8", "uint8") == expected


def test_dialect_accepts_rule_enums_and_strings() -> None:
    by_enum = _dialect.Dialect(
        _dialect.NUMPY,
        _dialect.PLAIN | {Rule.MATMUL, Rule.INDEX},
        bugs={Rule.INDEX: lambda call, answer: None},
        why_not={Rule.BROADCAST: "excluded"},
    )
    by_str = _dialect.Dialect(
        _dialect.NUMPY,
        {rule.value for rule in _dialect.PLAIN} | {"matmul", "index"},
        bugs={"index": lambda call, answer: None},
        why_not={"broadcast": "excluded"},
    )
    assert by_enum.held == by_str.held
    assert all(isinstance(rule, Rule) for rule in by_enum.held)
    assert all(isinstance(rule, Rule) for rule in by_enum.bugs)
    assert by_enum.held == _dialect.PLAIN | {Rule.MATMUL, Rule.INDEX}
    assert by_enum.broadcast((2,), (2,)) == sr.Unknown("broadcast does not answer for numpy: excluded")

    with pytest.raises(ValueError, match="no rule named"):
        _dialect.Dialect(_dialect.NUMPY, _dialect.PLAIN | {"not_a_rule"})
    with pytest.raises(ValueError, match="a bug is kept only from a rule that answers"):
        _dialect.Dialect(_dialect.NUMPY, _dialect.PLAIN, bugs={Rule.REQUIRES: lambda call, answer: None})
    with pytest.raises(ValueError, match="return a value"):
        _dialect.Dialect(_dialect.NUMPY, _dialect.RULES - {Rule.NORMALIZE_AXIS})


def test_chain_requires_and_repair_graph_enum_equivalence() -> None:
    enum_chain = Chain(
        inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
        steps=[
            Step(Rule.MATMUL, Ref("x"), Ref("w")),
            Step(Rule.BROADCAST, Ref(0), Ref("bias")),
            Step(Rule.REDUCE_SHAPE, Reduction.MAX, Ref(1), axis=-1),
        ],
    )
    str_chain = Chain(
        inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
        steps=[
            Step("matmul", Ref("x"), Ref("w")),
            Step("broadcast", Ref(0), Ref("bias")),
            Step("reduce_shape", "max", Ref(1), axis=-1),
        ],
    )
    assert enum_chain == str_chain
    assert sr.requires(enum_chain) == sr.requires(str_chain)

    broken_enum = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        [
            Step(Rule.REDUCE_SHAPE, Reduction.SUM, Ref("x"), axis=-1, keepdims=False),
            Step(Rule.BROADCAST, Ref(0), Ref("x")),
            Step(Rule.MATMUL, Ref(1), Ref("w")),
        ],
    )
    broken_str = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        [
            Step("reduce_shape", "sum", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    assert sr.repair_graph(broken_enum, expect=("B", "H", "T", "K")) == sr.repair_graph(
        broken_str, expect=("B", "H", "T", "K")
    )
