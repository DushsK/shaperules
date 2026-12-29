"""Public string-enum vocabulary for shape rules and operations.

Every closed set of rule and operation names accepted across `shaperules` is
defined here as a `StrEnum` with members matching the canonical lowercase NumPy
names, so enum members compare equal to, hash identically to, pickle like, and
serialize to JSON as the corresponding plain strings:

- `Rule`: every public rule in `Dialect` plus `ravel` (used in `Chain` steps
  and `shaperules.layout`).
- `AdapterOp`: the six canonical view operations emitted by `AdapterStep`,
  defined from `Rule` (re-exported from `shaperules.adapters`).
- `Product`: the six products accepted by `product_dtype`, defined from `Rule`.
- `Reduction`: the named reductions covered by `reduce_shape` and
  `reduce_dtype`.

Open or externally extensible string families intentionally remain plain `str`
values rather than enums: ufunc names (`ufunc_dtype`, `ufunc_dtypes`,
`ufunc_method_dtype`, `ufunc_arity`, extensible via `dtypes.register_ufunc`),
`function_shape` names (extensible via `functions.register`), `pad` modes, and
`can_cast` casting modes.
"""
from __future__ import annotations

from enum import StrEnum

__all__ = ["AdapterOp", "Product", "Reduction", "Rule"]


class Rule(StrEnum):
    """Canonical names of every rule in `Dialect` plus `ravel`.

    Members match the function and `Chain` step rule names (`Rule.MATMUL ==
    "matmul"`), so callers can pass either `Rule` members or strings wherever a
    rule name is accepted.
    """

    # Axes.
    ARG_REDUCE = "arg_reduce"
    CUMULATIVE = "cumulative"
    EXPAND_DIMS = "expand_dims"
    MOVEAXIS = "moveaxis"
    NORMALIZE_AXES = "normalize_axes"
    NORMALIZE_AXIS = "normalize_axis"
    REDUCE = "reduce"
    REDUCE_SHAPE = "reduce_shape"
    REDUCE_SHAPE_NAMES = "reduce_shape_names"
    SQUEEZE = "squeeze"
    SWAPAXES = "swapaxes"
    TRANSPOSE = "transpose"
    # Broadcasting and the matrix product.
    BROADCAST = "broadcast"
    BROADCAST_ARRAYS = "broadcast_arrays"
    BROADCAST_PAIR = "broadcast_pair"
    BROADCAST_TO = "broadcast_to"
    CLIP = "clip"
    MATCH_PAIR = "match_pair"
    MATMUL = "matmul"
    WHERE = "where"
    # Other products.
    DOT = "dot"
    INNER = "inner"
    OUTER = "outer"
    TENSORDOT = "tensordot"
    VECDOT = "vecdot"
    # Reshaping and joining.
    COLUMN_STACK = "column_stack"
    CONCATENATE = "concatenate"
    DSTACK = "dstack"
    HSTACK = "hstack"
    RAVEL = "ravel"
    RESHAPE = "reshape"
    STACK = "stack"
    VSTACK = "vstack"
    # Other functions.
    ARGPARTITION = "argpartition"
    DIFF = "diff"
    FUNCTION_SHAPE = "function_shape"
    LIKE = "like"
    PAD = "pad"
    PARTITION = "partition"
    REPEAT = "repeat"
    SEARCHSORTED = "searchsorted"
    TILE = "tile"
    # Indexing.
    ARGWHERE = "argwhere"
    FLATNONZERO = "flatnonzero"
    INDEX = "index"
    NONZERO = "nonzero"
    SLICE_LENGTH = "slice_length"
    # Repairs, chains and adapters.
    REPAIR_GRAPH = "repair_graph"
    REPAIRS = "repairs"
    REQUIRES = "requires"
    SYNTHESIZE_ADAPTER = "synthesize_adapter"
    # Element types.
    CAN_CAST = "can_cast"
    PRODUCT_DTYPE = "product_dtype"
    PRODUCT_NAMES = "product_names"
    REDUCE_DTYPE = "reduce_dtype"
    REDUCTION_NAMES = "reduction_names"
    RESULT_TYPE = "result_type"
    UFUNC_ARITY = "ufunc_arity"
    UFUNC_DTYPE = "ufunc_dtype"
    UFUNC_DTYPES = "ufunc_dtypes"
    UFUNC_METHOD_DTYPE = "ufunc_method_dtype"
    UFUNC_NAMES = "ufunc_names"


class AdapterOp(StrEnum):
    """Canonical view operations an adapter step can call.

    Each member matches the corresponding `Rule` member and `Chain` step rule
    name.
    """

    TRANSPOSE = Rule.TRANSPOSE.value
    """Permute axes by an explicit axes tuple."""

    SWAPAXES = Rule.SWAPAXES.value
    """Exchange two axes."""

    MOVEAXIS = Rule.MOVEAXIS.value
    """Move one axis to a new position."""

    SQUEEZE = Rule.SQUEEZE.value
    """Remove axes proven to have size 1."""

    EXPAND_DIMS = Rule.EXPAND_DIMS.value
    """Insert axes of size 1."""

    RESHAPE = Rule.RESHAPE.value
    """Split or merge axes into a new shape."""


class Product(StrEnum):
    """Canonical product names accepted by `product_dtype`.

    Each member matches the corresponding `Rule` member.
    """

    DOT = Rule.DOT.value
    INNER = Rule.INNER.value
    MATMUL = Rule.MATMUL.value
    OUTER = Rule.OUTER.value
    TENSORDOT = Rule.TENSORDOT.value
    VECDOT = Rule.VECDOT.value


class Reduction(StrEnum):
    """Canonical reduction names covered by `reduce_shape` and `reduce_dtype`."""

    ALL = "all"
    AMAX = "amax"
    AMIN = "amin"
    ANY = "any"
    ARGMAX = "argmax"
    ARGMIN = "argmin"
    AVERAGE = "average"
    COUNT_NONZERO = "count_nonzero"
    CUMPROD = "cumprod"
    CUMSUM = "cumsum"
    MAX = "max"
    MEAN = "mean"
    MEDIAN = "median"
    MIN = "min"
    NANARGMAX = "nanargmax"
    NANARGMIN = "nanargmin"
    NANMAX = "nanmax"
    NANMEAN = "nanmean"
    NANMEDIAN = "nanmedian"
    NANMIN = "nanmin"
    NANPERCENTILE = "nanpercentile"
    NANPROD = "nanprod"
    NANQUANTILE = "nanquantile"
    NANSTD = "nanstd"
    NANSUM = "nansum"
    NANVAR = "nanvar"
    PERCENTILE = "percentile"
    PROD = "prod"
    PTP = "ptp"
    QUANTILE = "quantile"
    STD = "std"
    SUM = "sum"
    VAR = "var"
