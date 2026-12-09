The types that the SDK's operations share.

## `APIFuture`

```python
class APIFuture(ABC, Generic[T])
```

A result that is on its way, for async code to await and blocking code to wait for.

A wait that times out ends only itself: the operation goes on, and a later wait gets its
result. Cancelling the task that awaits the future cancels the operation, and so do
`asyncio.wait_for` and `asyncio.timeout`, which time out by cancelling that task. For a
time limit that leaves the operation going, use `result_async(timeout=...)`; to keep it
going when the task is cancelled, await `asyncio.shield(future)`.

Example:
```python
# In async code
completed = await handle.generation_complete()

# In blocking code
completed = handle.generation_complete().result()
```

### `result_async`

```python
async def result_async(timeout: float | None = None) -> T
```

Waits for the result, as awaiting the future does, for at most `timeout` seconds.

Raises:
    TimeoutError: The result did not arrive within `timeout`.

### `result`

```python
def result(timeout: float | None = None) -> T
```

Blocks the calling thread until the result arrives, for at most `timeout`
seconds. For blocking code: called on an event loop's thread, it blocks the loop.

Raises:
    TimeoutError: The result did not arrive within `timeout`.
    RuntimeError: Called from a callback of `future()` before the result has
        arrived. Such a callback runs on the loop that the result arrives on.

### `future`

```python
def future() -> ConcurrentFuture[T]
```

A `concurrent.futures.Future` of the result, for blocking code that works with
standard futures: `concurrent.futures.wait`, `as_completed`, `add_done_callback`,
or a library that takes a `Future`. Async code awaits the `APIFuture` itself, not
the future this returns.

### `coroutine`

```python
async def coroutine() -> T
```

This future as a coroutine, for APIs that take a coroutine rather than an
awaitable, such as `asyncio.create_task`.

Example:
```python
task = asyncio.create_task(handle.generation_complete().coroutine())
```

## `ImageFormat`

```python
ImageFormat: TypeAlias = Literal["png", "jpeg"]
```

## `ModelIdentifier`

```python
class ModelIdentifier()
```

An identifier for a specific base model or checkpoint.

### `__init__`

```python
def __init__(*, variant: TinkerBaseModel | TinkerWeightsPath) -> None
```

Prefer the `from_` methods: this constructor's arguments may change at any time.

### `from_base_model`

```python
def from_base_model(model_name: str) -> ModelIdentifier
```

The base model of this name, sampled as it is.

### `from_weights_path`

```python
def from_weights_path(weights_path: str, *,
                      base_model: str) -> ModelIdentifier
```

The weights at a `tinker://` path, sampled on `base_model`, the name of the base
model they are for.

## `TensorData`

```python
class TensorData()
```

A tensor as the API carries it: a `TensorData1D` or a `TensorData2D`, which is what
every tensor the API takes or returns is. Make one with a `from_` method of either, and
read its elements with `to_numpy`, `to_torch` or `to_list`.

A tensor never changes. One the API returned reads the bytes the client received,
without a copy of its own.

Tensors are not compared by what they hold: `==` is true only of a tensor and itself.
Compare what a conversion gives, such as `to_list()`.

### `__init__`

```python
def __init__(*, encoding: TensorEncoding, dtype: TensorDtype,
             shape: tuple[int, ...]) -> None
```

Prefer the `from_` methods of `TensorData1D` and `TensorData2D`: how a tensor's
elements are stored, and so what this takes, may change at any time.

### `to_numpy`

```python
def to_numpy() -> npt.NDArray[Any]
```

The tensor as an array of its type and shape. The array of a dense tensor reads
the tensor's bytes without a copy, so it is read-only: copy it to write to it.

Raises:
    ValueError: The tensor's bytes do not hold the elements that `shape` says they
        do.

### `to_torch`

```python
def to_torch() -> torch.Tensor
```

The tensor as a PyTorch tensor of its type and shape. Writing to the result
does not change the tensor.

Raises:
    ImportError: PyTorch is not installed. This package does not install it.
    ValueError: The tensor's bytes do not hold the elements that `shape` says they
        do.

### `to_list`

```python
def to_list() -> Any
```

The tensor as nested lists, one level for each dimension.

Raises:
    ValueError: The tensor's bytes do not hold the elements that `shape` says they
        do.

## `TensorData1D`

```python
class TensorData1D(TensorData, Generic[ElementT])
```

A tensor of one dimension, such as token ids or the logprob of each. `ElementT` is
what `to_list` gives of each element: `int` or `float`.

### `__init__`

```python
def __init__(*, encoding: TensorEncoding, dtype: TensorDtype,
             shape: tuple[int, ...]) -> None
```

Prefer the `from_` methods: how a tensor's elements are stored, and so what
this takes, may change at any time.

Raises:
    ValueError: `shape` does not have one dimension.

### `from_list`

```python
def from_list(values: Sequence[float], *,
              dtype: TensorDtype) -> TensorData1D[Any]
```

A tensor of `values`.

Raises:
    ValueError: A value is not a number that fits `dtype`.

### `from_numpy`

```python
def from_numpy(array: npt.NDArray[Any]) -> TensorData1D[Any]
```

A tensor of the elements of a one-dimensional array. An array of a type that is
not a `TensorDtype` is converted: another float type to `float32`, another integer
type to `int64`.

Raises:
    ValueError: The array does not have one dimension, or its type does not
        convert: it is not a float or integer type, or it is `uint64`, which does
        not fit `int64`.

### `from_torch`

```python
def from_torch(tensor: torch.Tensor) -> TensorData1D[Any]
```

A tensor of the elements of a one-dimensional PyTorch tensor, with its type
converted as `from_numpy` converts it. A `bfloat16` tensor becomes `float32`.

Raises:
    ImportError: PyTorch is not installed. This package does not install it.
    RuntimeError: The tensor requires grad. Detach it first.
    ValueError: The tensor does not have one dimension, or its type does not
        convert.

### `to_list`

```python
def to_list() -> list[ElementT]
```

The tensor's elements as a list.

Raises:
    ValueError: The tensor's bytes do not hold the elements that `shape` says they
        do.

## `TensorData2D`

```python
class TensorData2D(TensorData, Generic[ElementT])
```

A tensor of two dimensions, such as the most likely tokens at each position, one
row for each. `ElementT` is what `to_list` gives of each element: `int` or `float`.

A tensor may be sparse: it stores only some of its elements, as one made with
`from_torch_sparse` does. A conversion fills the rest with its `pad_value`, and needs
PyTorch to do so.

### `__init__`

```python
def __init__(*, encoding: TensorEncoding, dtype: TensorDtype,
             shape: tuple[int, ...]) -> None
```

Prefer the `from_` methods: how a tensor's elements are stored, and so what
this takes, may change at any time.

Raises:
    ValueError: `shape` does not have two dimensions.

### `from_list`

```python
def from_list(rows: Sequence[Sequence[float]], *,
              dtype: TensorDtype) -> TensorData2D[Any]
```

A dense tensor of `rows`, each a list of that row's elements.

Raises:
    ValueError: The rows are not all as long as each other, or a value is not a
        number that fits `dtype`.

### `from_numpy`

```python
def from_numpy(array: npt.NDArray[Any]) -> TensorData2D[Any]
```

A dense tensor of the elements and shape of a two-dimensional array. An array
of a type that is not a `TensorDtype` is converted: another float type to
`float32`, another integer type to `int64`.

Raises:
    ValueError: The array does not have two dimensions, or its type does not
        convert: it is not a float or integer type, or it is `uint64`, which does
        not fit `int64`.

### `from_torch`

```python
def from_torch(tensor: torch.Tensor) -> TensorData2D[Any]
```

A dense tensor of the elements and shape of a two-dimensional PyTorch tensor,
with its type converted as `from_numpy` converts it. A `bfloat16` tensor becomes
`float32`.

Raises:
    ImportError: PyTorch is not installed. This package does not install it.
    RuntimeError: The tensor requires grad. Detach it first.
    ValueError: The tensor does not have two dimensions, or its type does not
        convert.

### `from_torch_sparse`

```python
def from_torch_sparse(tensor: torch.Tensor,
                      pad_value: int = 0) -> TensorData2D[Any]
```

A sparse tensor of a two-dimensional PyTorch tensor's elements, without those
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

### `to_numpy`

```python
def to_numpy(pad_value: int = 0) -> npt.NDArray[Any]
```

The tensor as an array of its type and shape. The array of a dense tensor reads
the tensor's bytes without a copy, so it is read-only: copy it to write to it. A
sparse tensor has `pad_value` wherever no element is stored, and is converted by
`to_torch`, so it needs PyTorch.

Raises:
    ImportError: PyTorch is not installed, for a sparse tensor. This package does
        not install it.
    TypeError: `pad_value` is not an integer.
    ValueError: The tensor's bytes do not hold the elements that `shape` says they
        do.

### `to_torch`

```python
def to_torch(pad_value: int = 0) -> torch.Tensor
```

The tensor as a PyTorch tensor of its type and shape. A sparse tensor has
`pad_value` wherever no element is stored, and PyTorch checks that its indices fit
`shape`. Its stored values are shifted by a nonzero `pad_value` and back, which may
round floating-point values whose magnitude is far below it. Writing to the result
does not change the tensor.

Raises:
    ImportError: PyTorch is not installed. This package does not install it.
    TypeError: `pad_value` is not an integer.
    ValueError: The tensor's bytes do not hold the elements that `shape` says they
        do.

### `to_list`

```python
def to_list(pad_value: int = 0) -> list[list[ElementT]]
```

The tensor as a list of its rows, each a list of that row's elements. A sparse
tensor has `pad_value` wherever no element is stored, and is converted by
`to_torch`, so it needs PyTorch.

Raises:
    ImportError: PyTorch is not installed, for a sparse tensor. This package does
        not install it.
    TypeError: `pad_value` is not an integer.
    ValueError: The tensor's bytes do not hold the elements that `shape` says they
        do.

## `TensorDtype`

```python
TensorDtype: TypeAlias = Literal["float32", "int64", "int32", "uint8"]
```
