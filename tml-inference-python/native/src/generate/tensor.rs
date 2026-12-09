//! Tensors as the inference stream carries them: [`TensorData`].

use std::fmt;

use bytes::{Bytes, BytesMut};

use crate::proto;

/// A tensor: the little-endian bytes of its elements, with their type and shape.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorData {
    pub dtype: TensorDtype,
    pub shape: Vec<i64>,
    /// A dense tensor has every element here, in row-major order. A sparse tensor has
    /// only its stored elements, in the order of `sparse_csr`.
    pub data: Bytes,
    /// Which elements of a sparse two-dimensional tensor are stored. `None` for a dense
    /// tensor.
    pub sparse_csr: Option<SparseCsrIndices>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    Float32,
    Int64,
    Int32,
    Uint8,
}

/// Which elements of a two-dimensional tensor are stored, in compressed sparse row
/// layout. Both arrays are the little-endian bytes of `int64` indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseCsrIndices {
    pub crow_indices: Bytes,
    pub col_indices: Bytes,
}

impl TensorDtype {
    /// How many bytes one element takes.
    pub fn element_bytes(self) -> usize {
        match self {
            Self::Float32 | Self::Int32 => 4,
            Self::Int64 => 8,
            Self::Uint8 => 1,
        }
    }

    /// The element that fills a row which has fewer elements than its tensor is wide:
    /// NaN for a logprob, 0 for anything else.
    fn padding(self) -> &'static [u8] {
        const NAN: [u8; 4] = f32::NAN.to_le_bytes();
        match self {
            Self::Float32 => &NAN,
            Self::Int32 => &[0; 4],
            Self::Int64 => &[0; 8],
            Self::Uint8 => &[0; 1],
        }
    }
}

impl From<TensorData> for proto::TensorData {
    fn from(tensor: TensorData) -> Self {
        use proto::tensor_encoding::Variant;

        let variant = match tensor.sparse_csr {
            None => Variant::Dense(tensor.data),
            Some(indices) => Variant::SparseCsr(proto::SparseCsr {
                values: tensor.data,
                crow_indices: indices.crow_indices,
                col_indices: indices.col_indices,
            }),
        };
        let dtype = match tensor.dtype {
            TensorDtype::Float32 => proto::DType::DtypeFloat32,
            TensorDtype::Int64 => proto::DType::DtypeInt64,
            TensorDtype::Int32 => proto::DType::DtypeInt32,
            TensorDtype::Uint8 => proto::DType::DtypeUint8,
        };
        Self {
            encoding: Some(proto::TensorEncoding {
                variant: Some(variant),
            }),
            dtype: dtype.into(),
            shape: tensor.shape,
        }
    }
}

impl TryFrom<proto::TensorData> for TensorData {
    type Error = InvalidTensor;

    fn try_from(tensor: proto::TensorData) -> Result<Self, InvalidTensor> {
        use proto::tensor_encoding::Variant;

        let dtype = match proto::DType::try_from(tensor.dtype) {
            Ok(proto::DType::DtypeFloat32) => TensorDtype::Float32,
            Ok(proto::DType::DtypeInt64) => TensorDtype::Int64,
            Ok(proto::DType::DtypeInt32) => TensorDtype::Int32,
            Ok(proto::DType::DtypeUint8) => TensorDtype::Uint8,
            Ok(proto::DType::DtypeUnspecified) | Err(_) => {
                return Err(InvalidTensor {
                    reason: "its element type is not one this SDK knows",
                });
            }
        };
        let (data, sparse_csr) = match tensor.encoding.and_then(|encoding| encoding.variant) {
            Some(Variant::Dense(data)) => (data, None),
            Some(Variant::SparseCsr(csr)) => {
                let indices = SparseCsrIndices {
                    crow_indices: csr.crow_indices,
                    col_indices: csr.col_indices,
                };
                (csr.values, Some(indices))
            }
            None => {
                return Err(InvalidTensor {
                    reason: "its encoding is not one this SDK knows",
                });
            }
        };
        Ok(Self {
            dtype,
            shape: tensor.shape,
            data,
            sparse_csr,
        })
    }
}

/// Concatenates `parts` along their first dimension, in order. `None` if there are no
/// parts.
///
/// The parts are dense tensors of one element type, each of one or two dimensions. Rows
/// of two-dimensional parts may differ in width between parts: the result is as wide as
/// the widest, and narrower rows are padded at their end, with NaN for `float32` and 0
/// otherwise.
pub fn concat_rows(parts: &[TensorData]) -> Result<Option<TensorData>, InvalidTensor> {
    let Some(first) = parts.first() else {
        return Ok(None);
    };
    let dtype = first.dtype;
    let rows_of_parts = parts
        .iter()
        .map(|part| Rows::of(part, dtype, first.shape.len()))
        .collect::<Result<Vec<_>, _>>()?;

    let row_count: usize = rows_of_parts.iter().map(|rows| rows.count).sum();
    let widest = rows_of_parts.iter().map(|rows| rows.width).max();
    let width = widest.unwrap_or(0);
    let element_bytes = dtype.element_bytes();
    let mut data = BytesMut::with_capacity(row_count * width * element_bytes);
    for rows in &rows_of_parts {
        rows.append_padded_to(width, dtype, &mut data);
    }

    let mut shape = vec![row_count as i64];
    if first.shape.len() == 2 {
        shape.push(width as i64);
    }
    Ok(Some(TensorData {
        dtype,
        shape,
        data: data.freeze(),
        sparse_csr: None,
    }))
}

/// A dense tensor of one or two dimensions as its rows. A one-dimensional tensor has
/// rows of one element.
struct Rows<'a> {
    data: &'a [u8],
    count: usize,
    /// How many elements a row has.
    width: usize,
}

impl<'a> Rows<'a> {
    /// The rows of `tensor`, which must be dense, of `dtype` and of `dimensions`
    /// dimensions, and hold as many bytes as its shape says.
    fn of(
        tensor: &'a TensorData,
        dtype: TensorDtype,
        dimensions: usize,
    ) -> Result<Self, InvalidTensor> {
        if tensor.sparse_csr.is_some() {
            return Err(InvalidTensor {
                reason: "a sparse tensor cannot be concatenated",
            });
        }
        let data = &tensor.data;
        if tensor.dtype != dtype || tensor.shape.len() != dimensions {
            return Err(InvalidTensor {
                reason: "the tensors to concatenate differ in element type or dimensions",
            });
        }
        let (count, width) = match tensor.shape.as_slice() {
            [count] => (*count, 1),
            [count, width] => (*count, *width),
            _ => {
                return Err(InvalidTensor {
                    reason: "only tensors of one or two dimensions can be concatenated",
                });
            }
        };
        let count = usize::try_from(count).map_err(|_| NEGATIVE_SHAPE)?;
        let width = usize::try_from(width).map_err(|_| NEGATIVE_SHAPE)?;
        let expected_bytes = count
            .checked_mul(width)
            .and_then(|elements| elements.checked_mul(dtype.element_bytes()));
        if expected_bytes != Some(data.len()) {
            return Err(InvalidTensor {
                reason: "its bytes are not the elements of its shape",
            });
        }
        Ok(Self { data, count, width })
    }

    /// Appends the rows to `out`, each padded at its end to `width` elements.
    fn append_padded_to(&self, width: usize, dtype: TensorDtype, out: &mut BytesMut) {
        if self.width == width {
            out.extend_from_slice(self.data);
            return;
        }
        let row_bytes = self.width * dtype.element_bytes();
        for row in 0..self.count {
            out.extend_from_slice(&self.data[row * row_bytes..(row + 1) * row_bytes]);
            for _ in self.width..width {
                out.extend_from_slice(dtype.padding());
            }
        }
    }
}

const NEGATIVE_SHAPE: InvalidTensor = InvalidTensor {
    reason: "its shape has a negative dimension",
};

/// A tensor from the server that this SDK cannot use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidTensor {
    reason: &'static str,
}

impl fmt::Display for InvalidTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the server sent a tensor this SDK cannot use: {}",
            self.reason
        )
    }
}

impl std::error::Error for InvalidTensor {}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn int32(shape: &[i64], elements: &[i32]) -> TensorData {
        let data: Vec<u8> = elements
            .iter()
            .flat_map(|element| element.to_le_bytes())
            .collect();
        dense(TensorDtype::Int32, shape, data)
    }

    pub(crate) fn float32(shape: &[i64], elements: &[f32]) -> TensorData {
        let data: Vec<u8> = elements
            .iter()
            .flat_map(|element| element.to_le_bytes())
            .collect();
        dense(TensorDtype::Float32, shape, data)
    }

    fn dense(dtype: TensorDtype, shape: &[i64], data: Vec<u8>) -> TensorData {
        TensorData {
            dtype,
            shape: shape.to_vec(),
            data: data.into(),
            sparse_csr: None,
        }
    }

    /// A generation's top-k tokens arrive a chunk at a time, and a chunk is only as wide
    /// as its widest row. Without the padding the rows of a narrower chunk would shift
    /// into their neighbours' columns in the whole tensor.
    #[test]
    fn rows_of_a_narrower_part_are_padded_to_the_widest() {
        let parts = [int32(&[1, 2], &[1, 2]), int32(&[2, 1], &[3, 4])];
        let whole = concat_rows(&parts).unwrap().unwrap();
        assert_eq!(whole, int32(&[3, 2], &[1, 2, 3, 0, 4, 0]));
    }

    /// The shape and the bytes come from the server separately. A part whose bytes fell
    /// short of its shape would otherwise be read past its end.
    #[test]
    fn a_part_whose_bytes_do_not_match_its_shape_is_refused() {
        let parts = [int32(&[2], &[1, 2]), int32(&[3], &[3])];
        assert!(concat_rows(&parts).is_err());
    }
}
