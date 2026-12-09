from __future__ import annotations

import math
import operator
import struct
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final, Generic, Literal, TypeAlias, TypeVar, assert_never

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt
    import torch

TensorDtype: TypeAlias = Literal["float32", "int64", "int32", "uint8"]

_STRUCT_FORMATS: Final[Mapping[TensorDtype, str]] = {
    "float32": "f",
    "int64": "q",
    "int32": "i",
    "uint8": "B",
}
"""The `struct` format character of one element of each type."""

# Type variables and not type parameters, which Python 3.11 does not have.
ElementT = TypeVar("ElementT", int, float)
"""What a tensor's `to_list` gives of each element."""


class TensorData:
    """A tensor as the API carries it: a `TensorData1D` or a `TensorData2D`, which is what
    every tensor the API takes or returns is. Make one with a `from_` method of either, and
    read its elements with `to_numpy`, `to_torch` or `to_list`.

    A tensor never changes. One the API returned reads the bytes the client received,
    without a copy of its own.

    Tensors are not compared by what they hold: `==` is true only of a tensor and itself.
    Compare what a conversion gives, such as `to_list()`.
    """

    def __init__(
        self,
        *,
        encoding: TensorEncoding,
        dtype: TensorDtype,
        shape: tuple[int, ...],
    ) -> None:
        """Prefer the `from_` methods of `TensorData1D` and `TensorData2D`: how a tensor's
        elements are stored, and so what this takes, may change at any time."""
        self._encoding = encoding
        self._dtype: TensorDtype = dtype
        self._shape = shape

    @property
    def dtype(self) -> TensorDtype:
        return self._dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def to_numpy(self) -> npt.NDArray[Any]:
        """The tensor as an array of its type and shape. The array of a dense tensor reads
        the tensor's bytes without a copy, so it is read-only: copy it to write to it.

        Raises:
            ValueError: The tensor's bytes do not hold the elements that `shape` says they
                do.
        """
        return self._to_numpy(pad_value=0)

    def to_torch(self) -> torch.Tensor:
        """The tensor as a PyTorch tensor of its type and shape. Writing to the result
        does not change the tensor.

        Raises:
            ImportError: PyTorch is not installed. This package does not install it.
            ValueError: The tensor's bytes do not hold the elements that `shape` says they
                do.
        """
        return self._to_torch(pad_value=0)

    def to_list(self) -> Any:
        """The tensor as nested lists, one level for each dimension.

        Raises:
            ValueError: The tensor's bytes do not hold the elements that `shape` says they
                do.
        """
        return self.to_numpy().tolist()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(encoding={self._encoding!r}, dtype={self._dtype!r}, "
            f"shape={self._shape!r})"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return (_tensor_data, (type(self), self._encoding, self._dtype, self._shape))

    def _to_numpy(self, pad_value: int) -> npt.NDArray[Any]:
        """The tensor as an array, with `pad_value` wherever a sparse tensor stores no
        element."""
        match self._encoding:
            case DenseEncoding() as dense:
                elements = self._array(dense._data)
                if len(elements) != math.prod(self.shape):
                    raise ValueError(self._wrong_length(dense._data))
                return elements.reshape(self.shape)
            case SparseCsrEncoding():
                return self._to_torch(pad_value).numpy()
            case _:
                assert_never(self._encoding)

    def _to_torch(self, pad_value: int) -> torch.Tensor:
        """The tensor as a PyTorch tensor, with `pad_value` wherever a sparse tensor stores
        no element."""
        torch = _import_torch()
        match self._encoding:
            case DenseEncoding():
                # PyTorch has no read-only tensors: one made of the read-only array could
                # be written through, into the bytes the tensor keeps.
                return torch.from_numpy(self._to_numpy(pad_value).copy())
            case SparseCsrEncoding() as sparse:
                pad_value = _check_pad_value(pad_value)
                rows = torch.tensor(sparse.crow_indices, dtype=torch.int64)
                columns = torch.tensor(sparse.col_indices, dtype=torch.int64)
                stored = torch.from_numpy(self._array(sparse._data).copy())
                # PyTorch fills the cells that store nothing with zero, so the stored
                # values are moved down by the pad and the dense tensor is moved back up.
                with _no_sparse_csr_beta_warning(), torch.sparse.check_sparse_tensor_invariants():
                    shifted = torch.sparse_csr_tensor(
                        rows, columns, stored - pad_value, self.shape, check_invariants=True
                    )
                    return shifted.to_dense() + pad_value
            case _:
                assert_never(self._encoding)

    def _array(self, data: memoryview) -> npt.NDArray[Any]:
        """The elements that `data`, the bytes of the tensor's encoding, holds, as a
        one-dimensional read-only array that reads them where they are."""
        dtype = np.dtype(self.dtype)
        try:
            elements = np.frombuffer(data, dtype=dtype.newbyteorder("<"))
        except ValueError as error:
            raise ValueError(self._wrong_length(data)) from error
        # `astype` copies the bytes only on a big-endian machine, whose byte order they
        # are not in.
        return elements.astype(dtype, copy=False)

    def _wrong_length(self, data: memoryview) -> str:
        return (
            f"The data of a {self.dtype} tensor of shape {self.shape} is {len(data)} "
            "bytes, which is not the size of its elements"
        )


class TensorData1D(TensorData, Generic[ElementT]):  # noqa: UP046
    """A tensor of one dimension, such as token ids or the logprob of each. `ElementT` is
    what `to_list` gives of each element: `int` or `float`."""

    def __init__(
        self,
        *,
        encoding: TensorEncoding,
        dtype: TensorDtype,
        shape: tuple[int, ...],
    ) -> None:
        """Prefer the `from_` methods: how a tensor's elements are stored, and so what
        this takes, may change at any time.

        Raises:
            ValueError: `shape` does not have one dimension.
        """
        if len(shape) != 1:
            raise ValueError(f"A TensorData1D has one dimension, and shape {shape} does not")
        super().__init__(encoding=encoding, dtype=dtype, shape=shape)

    @classmethod
    def from_list(cls, values: Sequence[float], *, dtype: TensorDtype) -> TensorData1D[Any]:
        """A tensor of `values`.

        Raises:
            ValueError: A value is not a number that fits `dtype`.
        """
        return TensorData1D(encoding=_packed(values, dtype), dtype=dtype, shape=(len(values),))

    @classmethod
    def from_numpy(cls, array: npt.NDArray[Any]) -> TensorData1D[Any]:
        """A tensor of the elements of a one-dimensional array. An array of a type that is
        not a `TensorDtype` is converted: another float type to `float32`, another integer
        type to `int64`.

        Raises:
            ValueError: The array does not have one dimension, or its type does not
                convert: it is not a float or integer type, or it is `uint64`, which does
                not fit `int64`.
        """
        dtype = _tensor_dtype(array.dtype)
        encoding = _array_encoding(array, dtype)
        return TensorData1D(encoding=encoding, dtype=dtype, shape=tuple(array.shape))

    @classmethod
    def from_torch(cls, tensor: torch.Tensor) -> TensorData1D[Any]:
        """A tensor of the elements of a one-dimensional PyTorch tensor, with its type
        converted as `from_numpy` converts it. A `bfloat16` tensor becomes `float32`.

        Raises:
            ImportError: PyTorch is not installed. This package does not install it.
            RuntimeError: The tensor requires grad. Detach it first.
            ValueError: The tensor does not have one dimension, or its type does not
                convert.
        """
        return cls.from_numpy(_torch_array(tensor))

    def to_list(self) -> list[ElementT]:
        """The tensor's elements as a list.

        Raises:
            ValueError: The tensor's bytes do not hold the elements that `shape` says they
                do.
        """
        return self.to_numpy().tolist()


class TensorData2D(TensorData, Generic[ElementT]):  # noqa: UP046
    """A tensor of two dimensions, such as the most likely tokens at each position, one
    row for each. `ElementT` is what `to_list` gives of each element: `int` or `float`.

    A tensor may be sparse: it stores only some of its elements, as one made with
    `from_torch_sparse` does. A conversion fills the rest with its `pad_value`, and needs
    PyTorch to do so.
    """

    def __init__(
        self,
        *,
        encoding: TensorEncoding,
        dtype: TensorDtype,
        shape: tuple[int, ...],
    ) -> None:
        """Prefer the `from_` methods: how a tensor's elements are stored, and so what
        this takes, may change at any time.

        Raises:
            ValueError: `shape` does not have two dimensions.
        """
        if len(shape) != 2:
            raise ValueError(f"A TensorData2D has two dimensions, and shape {shape} does not")
        super().__init__(encoding=encoding, dtype=dtype, shape=shape)

    @classmethod
    def from_list(cls, rows: Sequence[Sequence[float]], *, dtype: TensorDtype) -> TensorData2D[Any]:
        """A dense tensor of `rows`, each a list of that row's elements.

        Raises:
            ValueError: The rows are not all as long as each other, or a value is not a
                number that fits `dtype`.
        """
        width = len(rows[0]) if rows else 0
        if any(len(row) != width for row in rows):
            raise ValueError("Every row of a tensor must have as many elements as the first")
        values = [value for row in rows for value in row]
        return TensorData2D(encoding=_packed(values, dtype), dtype=dtype, shape=(len(rows), width))

    @classmethod
    def from_numpy(cls, array: npt.NDArray[Any]) -> TensorData2D[Any]:
        """A dense tensor of the elements and shape of a two-dimensional array. An array
        of a type that is not a `TensorDtype` is converted: another float type to
        `float32`, another integer type to `int64`.

        Raises:
            ValueError: The array does not have two dimensions, or its type does not
                convert: it is not a float or integer type, or it is `uint64`, which does
                not fit `int64`.
        """
        dtype = _tensor_dtype(array.dtype)
        encoding = _array_encoding(array, dtype)
        return TensorData2D(encoding=encoding, dtype=dtype, shape=tuple(array.shape))

    @classmethod
    def from_torch(cls, tensor: torch.Tensor) -> TensorData2D[Any]:
        """A dense tensor of the elements and shape of a two-dimensional PyTorch tensor,
        with its type converted as `from_numpy` converts it. A `bfloat16` tensor becomes
        `float32`.

        Raises:
            ImportError: PyTorch is not installed. This package does not install it.
            RuntimeError: The tensor requires grad. Detach it first.
            ValueError: The tensor does not have two dimensions, or its type does not
                convert.
        """
        return cls.from_numpy(_torch_array(tensor))

    @classmethod
    def from_torch_sparse(cls, tensor: torch.Tensor, pad_value: int = 0) -> TensorData2D[Any]:
        """A sparse tensor of a two-dimensional PyTorch tensor's elements, without those
        equal to `pad_value`: `to_torch(pad_value)` gives the tensor back.

        The tensor is shifted by `pad_value` for the conversion, which is exact for an
        integer tensor. For a floating-point tensor with a nonzero pad, it may round
        values whose magnitude is far below `pad_value`.

        The result is dense, as `from_torch` makes it, for a tensor whose sparse layout
        would hold no fewer numbers than the tensor does.

        Raises:
            ImportError: PyTorch is not installed. This package does not install it.
            RuntimeError: The tensor requires grad. Detach it first.
            TypeError: `pad_value` is not an integer.
            ValueError: The tensor does not have two dimensions, or its type does not
                convert.
        """
        pad_value = _check_pad_value(pad_value)
        if tensor.ndim != 2:
            # Refused there, with the tensor's shape.
            return cls.from_torch(tensor)
        # PyTorch's sparse layout leaves out zeros, so the pad is moved to zero for the
        # conversion and the stored values are moved back.
        shifted = tensor - pad_value if pad_value != 0 else tensor
        row_count, column_count = tensor.shape
        stored_count = int(shifted.count_nonzero())
        # A sparse layout holds a start for each row and one more, then a column and a
        # value for each stored element.
        if (row_count + 1) + 2 * stored_count >= row_count * column_count:
            return cls.from_torch(tensor)
        with _no_sparse_csr_beta_warning():
            sparse = shifted.to_sparse_csr()
        stored = sparse.values() + pad_value if pad_value != 0 else sparse.values()
        values = _torch_array(stored)
        dtype = _tensor_dtype(values.dtype)
        encoding = SparseCsrEncoding(
            values_bytes=_array_encoding(values, dtype)._data,
            crow_indices=sparse.crow_indices().tolist(),
            col_indices=sparse.col_indices().tolist(),
        )
        return TensorData2D(encoding=encoding, dtype=dtype, shape=(row_count, column_count))

    def to_numpy(self, pad_value: int = 0) -> npt.NDArray[Any]:
        """The tensor as an array of its type and shape. The array of a dense tensor reads
        the tensor's bytes without a copy, so it is read-only: copy it to write to it. A
        sparse tensor has `pad_value` wherever no element is stored, and is converted by
        `to_torch`, so it needs PyTorch.

        Raises:
            ImportError: PyTorch is not installed, for a sparse tensor. This package does
                not install it.
            TypeError: `pad_value` is not an integer.
            ValueError: The tensor's bytes do not hold the elements that `shape` says they
                do.
        """
        return self._to_numpy(pad_value)

    def to_torch(self, pad_value: int = 0) -> torch.Tensor:
        """The tensor as a PyTorch tensor of its type and shape. A sparse tensor has
        `pad_value` wherever no element is stored, and PyTorch checks that its indices fit
        `shape`. Its stored values are shifted by a nonzero `pad_value` and back, which may
        round floating-point values whose magnitude is far below it. Writing to the result
        does not change the tensor.

        Raises:
            ImportError: PyTorch is not installed. This package does not install it.
            TypeError: `pad_value` is not an integer.
            ValueError: The tensor's bytes do not hold the elements that `shape` says they
                do.
        """
        return self._to_torch(pad_value)

    def to_list(self, pad_value: int = 0) -> list[list[ElementT]]:
        """The tensor as a list of its rows, each a list of that row's elements. A sparse
        tensor has `pad_value` wherever no element is stored, and is converted by
        `to_torch`, so it needs PyTorch.

        Raises:
            ImportError: PyTorch is not installed, for a sparse tensor. This package does
                not install it.
            TypeError: `pad_value` is not an integer.
            ValueError: The tensor's bytes do not hold the elements that `shape` says they
                do.
        """
        return self.to_numpy(pad_value).tolist()


class DenseEncoding:
    """Every element of a tensor, in row-major order."""

    def __init__(self, *, data_bytes: bytes | memoryview) -> None:
        """
        Args:
            data_bytes: The elements as little-endian bytes. A read-only `memoryview` is
                kept without a copy, so the bytes behind it must not change afterwards.
        """
        self._data = _read_only_view(data_bytes)

    def __repr__(self) -> str:
        return f"DenseEncoding(data_bytes=<{len(self._data)} bytes>)"

    def __reduce__(self) -> tuple[Any, ...]:
        # A `memoryview` cannot be pickled, so a pickled or copied encoding holds a copy
        # of the bytes.
        return (_dense_encoding, (bytes(self._data),))


class SparseCsrEncoding:
    """The stored elements of a two-dimensional tensor, in compressed sparse row layout.
    The tensor has no element anywhere else."""

    def __init__(
        self,
        *,
        values_bytes: bytes | memoryview,
        crow_indices: Sequence[int],
        col_indices: Sequence[int],
    ) -> None:
        """
        The indices are kept without a copy, so they must not change afterwards.

        Args:
            values_bytes: The stored elements as little-endian bytes, row after row. A
                read-only `memoryview` is kept without a copy, so the bytes behind it must
                not change afterwards.
        """
        self._data = _read_only_view(values_bytes)
        self._crow_indices = crow_indices
        self._col_indices = col_indices

    @property
    def crow_indices(self) -> Sequence[int]:
        """One entry for each row, and one more: row `i` holds the stored elements from
        `crow_indices[i]` up to `crow_indices[i + 1]`."""
        return self._crow_indices

    @property
    def col_indices(self) -> Sequence[int]:
        """The column of each stored element."""
        return self._col_indices

    def __repr__(self) -> str:
        return (
            f"SparseCsrEncoding(values_bytes=<{len(self._data)} bytes>, "
            f"crow_indices={self._crow_indices!r}, col_indices={self._col_indices!r})"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # A `memoryview` cannot be pickled, so a pickled or copied encoding holds a copy
        # of the bytes.
        return (
            _sparse_csr_encoding,
            (bytes(self._data), self._crow_indices, self._col_indices),
        )


TensorEncoding: TypeAlias = DenseEncoding | SparseCsrEncoding


def _tensor_data(
    tensor_class: type[TensorData],
    encoding: TensorEncoding,
    dtype: TensorDtype,
    shape: tuple[int, ...],
) -> TensorData:
    """Rebuilds a pickled or copied tensor of `tensor_class`."""
    return tensor_class(encoding=encoding, dtype=dtype, shape=shape)


def _dense_encoding(data_bytes: bytes) -> DenseEncoding:
    """Rebuilds a pickled or copied `DenseEncoding`."""
    return DenseEncoding(data_bytes=data_bytes)


def _sparse_csr_encoding(
    values_bytes: bytes, crow_indices: Sequence[int], col_indices: Sequence[int]
) -> SparseCsrEncoding:
    """Rebuilds a pickled or copied `SparseCsrEncoding`."""
    return SparseCsrEncoding(
        values_bytes=values_bytes, crow_indices=crow_indices, col_indices=col_indices
    )


def _read_only_view(data: bytes | memoryview) -> memoryview:
    """A view of `data` as bytes that nothing can change through. Copies `data` unless it
    is a `bytes` or such a view already."""
    if isinstance(data, memoryview) and data.readonly and data.format == "B" and data.c_contiguous:
        return data
    # `bytes` of a `bytes` is that object, not a copy.
    return memoryview(bytes(data))


def _packed(values: Sequence[float], dtype: TensorDtype) -> DenseEncoding:
    """`values` as the elements of a dense tensor of `dtype`."""
    try:
        data = struct.pack(f"<{len(values)}{_STRUCT_FORMATS[dtype]}", *values)
    except struct.error as error:
        raise ValueError(f"Every value must be a number that fits {dtype}: {error}") from error
    return DenseEncoding(data_bytes=data)


def _array_encoding(array: npt.NDArray[Any], dtype: TensorDtype) -> DenseEncoding:
    """The array's elements as those of a dense tensor of `dtype`."""
    little_endian = np.dtype(dtype).newbyteorder("<")
    # `tobytes` writes row-major order whatever the array's layout in memory.
    return DenseEncoding(data_bytes=array.astype(little_endian, copy=False).tobytes())


def _torch_array(tensor: torch.Tensor) -> npt.NDArray[Any]:
    """The PyTorch tensor's elements as an array."""
    torch = _import_torch()
    if tensor.dtype == torch.bfloat16:
        # NumPy has no bfloat16.
        tensor = tensor.float()
    return tensor.contiguous().numpy()


def _tensor_dtype(numpy_dtype: Any) -> TensorDtype:
    """The element type that an array of `numpy_dtype` is sent as."""
    match numpy_dtype.name:
        case "float32" | "int64" | "int32" | "uint8":
            return numpy_dtype.name
        case _:
            pass
    match numpy_dtype.kind:
        case "f":
            return "float32"
        case "i":
            return "int64"
        case "u" if numpy_dtype.itemsize < 8:
            return "int64"
        case _:
            raise ValueError(
                f"A tensor cannot hold {numpy_dtype.name} elements; convert the array to "
                f"one of {', '.join(_STRUCT_FORMATS)}"
            )


def _check_pad_value(pad_value: Any) -> int:
    """`pad_value` as an `int`. Raises `TypeError` unless it is an integer: the pad is
    added to and taken from the elements, which is exact for integers only."""
    if isinstance(pad_value, bool) or not hasattr(pad_value, "__index__"):
        raise TypeError(
            f"pad_value must be an integer, got {type(pad_value).__name__}: {pad_value!r}"
        )
    return operator.index(pad_value)


@contextmanager
def _no_sparse_csr_beta_warning() -> Iterator[None]:
    """Hides the notice PyTorch gives on every use of its sparse CSR layout."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Sparse CSR tensor support is in beta state\.",
            category=UserWarning,
        )
        yield


def _import_torch() -> ModuleType:
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "This method needs PyTorch, which tml-inference does not install. "
            "Install it with `pip install torch`."
        ) from error
    return torch
