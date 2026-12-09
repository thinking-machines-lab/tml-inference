//! A Python `GenerateInput` as the request it asks for.

use bytes::Bytes;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::types;
use crate::generate::client::GenerateRequest;
use crate::generate::connection::ModelIdentifier;
use crate::generate::tensor::{SparseCsrIndices, TensorData, TensorDtype};
use crate::proto;

/// The request that a `GenerateInput` asks for.
///
/// Fails with `TypeError` for an object or a field of the wrong type, and with
/// `ValueError` for a value the request cannot carry.
impl TryFrom<&Bound<'_, PyAny>> for GenerateRequest {
    type Error = PyErr;

    fn try_from(input: &Bound<'_, PyAny>) -> PyResult<Self> {
        let types = input_types(input.py())?;
        if !input.is_instance(&types.getattr("GenerateInput")?)? {
            return Err(wrong_type("generate_input", "a GenerateInput", input));
        }
        let model = model_identifier(&input.getattr("model")?, &types)?;
        let options = optional(&input.getattr("response_options")?, |options| {
            response_options(options, &types)
        })?;
        let (prompt_options, output_options) = options
            .map(|options| (options.prompt, options.output))
            .unzip();
        let start = proto::StartGenerate {
            prompt: Some(prompt(&input.getattr("prompt")?, &types)?),
            generate_params: optional(&input.getattr("generation_params")?, |params| {
                generation_params(params, &types)
            })?,
            prompt_options,
            output_options,
        };
        GenerateRequest::new(&model, start)
            .map_err(|_| PyValueError::new_err("the model's names cannot be sent as header values"))
    }
}

/// The module that defines the input types. It has the variants behind the `from_`
/// methods, which the package's module of public types leaves out.
fn input_types(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("tml_inference._types._generate_input")
}

fn model_identifier(
    model: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<ModelIdentifier> {
    let variant = variant_of(model, "model", "ModelIdentifier", types)?;
    if variant.is_instance(&types.getattr("TinkerBaseModel")?)? {
        return Ok(ModelIdentifier::BaseModel {
            model_name: field(&variant, "model_name")?,
        });
    }
    if variant.is_instance(&types.getattr("TinkerWeightsPath")?)? {
        return Ok(ModelIdentifier::WeightsPath {
            weights_path: field(&variant, "weights_path")?,
            base_model: field(&variant, "base_model")?,
        });
    }
    let expected = "a TinkerBaseModel or a TinkerWeightsPath";
    Err(wrong_type("the model's variant", expected, &variant))
}

fn prompt(
    prompt: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::GeneratePrompt> {
    use proto::generate_prompt::Variant;

    let variant = variant_of(prompt, "prompt", "GeneratePrompt", types)?;
    if !variant.is_instance(&types.getattr("ChunksPrompt")?)? {
        return Err(wrong_type(
            "the prompt's variant",
            "a ChunksPrompt",
            &variant,
        ));
    }
    let mut chunks = Vec::new();
    for chunk in variant.getattr("chunks")?.try_iter()? {
        chunks.push(prompt_chunk(&chunk?, types)?);
    }
    Ok(proto::GeneratePrompt {
        variant: Some(Variant::Chunks(proto::ChunksPrompt { chunks })),
    })
}

fn prompt_chunk(
    chunk: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::PromptChunk> {
    use proto::prompt_chunk::Variant;

    let chunk = variant_of(chunk, "a prompt chunk", "PromptChunk", types)?;
    let variant = if chunk.is_instance(&types.getattr("EncodedTextChunk")?)? {
        Variant::EncodedText(proto::EncodedTextChunk {
            tokens: Some(tensor_field(&chunk, "tokens")?),
        })
    } else if chunk.is_instance(&types.getattr("ImageChunk")?)? {
        Variant::Image(proto::ImageChunk {
            data: bytes_field(&chunk, "data")?,
            format: image_format(&field::<String>(&chunk, "format")?)?.into(),
            expected_tokens: field(&chunk, "expected_tokens")?,
        })
    } else if chunk.is_instance(&types.getattr("DmelChunk")?)? {
        Variant::Dmel(proto::DmelChunk {
            dmel: Some(tensor_field(&chunk, "dmel")?),
        })
    } else {
        let expected = "an EncodedTextChunk, an ImageChunk or a DmelChunk";
        return Err(wrong_type("a prompt chunk's variant", expected, &chunk));
    };
    Ok(proto::PromptChunk {
        variant: Some(variant),
    })
}

fn image_format(format: &str) -> PyResult<proto::ImageFormat> {
    match format {
        "png" => Ok(proto::ImageFormat::Png),
        "jpeg" => Ok(proto::ImageFormat::Jpeg),
        _ => Err(PyValueError::new_err(format!(
            "an image's format must be \"png\" or \"jpeg\", not {format:?}"
        ))),
    }
}

fn generation_params(
    params: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::GenerateParams> {
    if !params.is_instance(&types.getattr("GenerateParams")?)? {
        return Err(wrong_type("generation_params", "a GenerateParams", params));
    }
    let stop = params.getattr("stop")?;
    Ok(proto::GenerateParams {
        max_tokens: field(params, "max_tokens")?,
        seed: field(params, "seed")?,
        temperature: field(params, "temperature")?,
        top_k: field(params, "top_k")?,
        top_p: field(params, "top_p")?,
        stop: optional(&stop, |stop| stop_condition(stop, types))?,
    })
}

fn stop_condition(
    stop: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::StopCondition> {
    use proto::stop_condition::Variant;

    let stop = variant_of(stop, "stop", "StopCondition", types)?;
    let variant = if stop.is_instance(&types.getattr("StopStrings")?)? {
        Variant::Strings(proto::StopStrings {
            values: field(&stop, "values")?,
        })
    } else if stop.is_instance(&types.getattr("StopTokenIds")?)? {
        Variant::TokenIds(proto::StopTokenIds {
            values: field(&stop, "values")?,
        })
    } else {
        let expected = "a StopStrings or a StopTokenIds";
        return Err(wrong_type("stop's variant", expected, &stop));
    };
    Ok(proto::StopCondition {
        variant: Some(variant),
    })
}

/// What a Python `GenerateResponseOptions` asks for, as the request carries it: about the
/// prompt and about the output apart.
struct GenerateResponseOptions {
    prompt: proto::PromptOptions,
    output: proto::OutputOptions,
}

fn response_options(
    options: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<GenerateResponseOptions> {
    if !options.is_instance(&types.getattr("GenerateResponseOptions")?)? {
        return Err(wrong_type(
            "response_options",
            "a GenerateResponseOptions",
            options,
        ));
    }
    Ok(GenerateResponseOptions {
        prompt: prompt_options(options, types)?,
        output: output_options(options, types)?,
    })
}

fn prompt_options(
    options: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::PromptOptions> {
    let prompt_logprobs = options.getattr("prompt_logprobs")?;
    let prompt_target_tokens = options.getattr("prompt_target_tokens")?;
    let prompt_alt = options.getattr("prompt_alt")?;
    Ok(proto::PromptOptions {
        prompt_logprobs: optional(&prompt_logprobs, |asked| {
            prompt_logprobs_options(asked, types)
        })?,
        prompt_target_tokens: optional(&prompt_target_tokens, |asked| {
            prompt_target_token_options(asked, types)
        })?,
        prompt_alt: optional(&prompt_alt, |asked| prompt_alt_options(asked, types))?,
    })
}

fn prompt_logprobs_options(
    asked: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::PromptLogprobsOptions> {
    if !asked.is_instance(&types.getattr("PromptLogprobsOptions")?)? {
        return Err(wrong_type(
            "prompt_logprobs",
            "a PromptLogprobsOptions",
            asked,
        ));
    }
    let topk: i32 = field(asked, "topk")?;
    Ok(proto::PromptLogprobsOptions {
        last_n: field(asked, "last_n")?,
        // Unset, rather than 0, is how the request asks for none.
        topk: (topk != 0).then_some(topk),
    })
}

fn prompt_target_token_options(
    asked: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::PromptTargetTokenOptions> {
    if !asked.is_instance(&types.getattr("PromptTargetTokenOptions")?)? {
        return Err(wrong_type(
            "prompt_target_tokens",
            "a PromptTargetTokenOptions",
            asked,
        ));
    }
    Ok(proto::PromptTargetTokenOptions {
        target_token_ids: Some(tensor_field(asked, "target_token_ids")?),
    })
}

fn prompt_alt_options(
    asked: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::PromptAltOptions> {
    if !asked.is_instance(&types.getattr("PromptAltOptions")?)? {
        return Err(wrong_type("prompt_alt", "a PromptAltOptions", asked));
    }
    Ok(proto::PromptAltOptions {
        alt_k: field(asked, "alt_k")?,
    })
}

fn output_options(
    options: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::OutputOptions> {
    let output_logprobs = options.getattr("output_logprobs")?;
    Ok(proto::OutputOptions {
        output_logprobs: optional(&output_logprobs, |asked| {
            output_logprobs_options(asked, types)
        })?,
    })
}

fn output_logprobs_options(
    asked: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
) -> PyResult<proto::OutputLogprobsOptions> {
    if !asked.is_instance(&types.getattr("OutputLogprobsOptions")?)? {
        return Err(wrong_type(
            "output_logprobs",
            "an OutputLogprobsOptions",
            asked,
        ));
    }
    let topk: i32 = field(asked, "topk")?;
    Ok(proto::OutputLogprobsOptions {
        // Unset, rather than 0, is how the request asks for none.
        topk: (topk != 0).then_some(topk),
    })
}

fn tensor_field(object: &Bound<'_, PyAny>, name: &str) -> PyResult<proto::TensorData> {
    tensor(&object.getattr(name)?)
}

/// The message for `tensor`, a Python `TensorData`.
fn tensor(tensor: &Bound<'_, PyAny>) -> PyResult<proto::TensorData> {
    let types = types(tensor.py())?;
    if !tensor.is_instance(&types.getattr("TensorData")?)? {
        // A list of numbers is the likely mistake, and has none of a tensor's attributes.
        return Err(wrong_type("a tensor", "a TensorData", tensor));
    }
    // How a tensor stores its elements is not among the package's public types.
    let encoding = tensor.getattr("_encoding")?;
    let encodings = tensor.py().import("tml_inference._types._tensor")?;
    let sparse_csr = if encoding.is_instance(&encodings.getattr("DenseEncoding")?)? {
        None
    } else if encoding.is_instance(&encodings.getattr("SparseCsrEncoding")?)? {
        Some(sparse_csr_indices(&encoding)?)
    } else {
        let expected = "a DenseEncoding or a SparseCsrEncoding";
        return Err(wrong_type("a tensor's encoding", expected, &encoding));
    };
    let tensor = TensorData {
        dtype: dtype(&field::<String>(tensor, "dtype")?)?,
        shape: field(tensor, "shape")?,
        data: encoding_bytes(&encoding)?,
        sparse_csr,
    };
    Ok(tensor.into())
}

fn dtype(dtype: &str) -> PyResult<TensorDtype> {
    match dtype {
        "float32" => Ok(TensorDtype::Float32),
        "int64" => Ok(TensorDtype::Int64),
        "int32" => Ok(TensorDtype::Int32),
        "uint8" => Ok(TensorDtype::Uint8),
        _ => Err(PyValueError::new_err(format!(
            "a tensor's dtype must be \"float32\", \"int64\", \"int32\" or \"uint8\", not {dtype:?}"
        ))),
    }
}

/// The indices of `encoding`, a Python `SparseCsrEncoding`.
fn sparse_csr_indices(encoding: &Bound<'_, PyAny>) -> PyResult<SparseCsrIndices> {
    Ok(SparseCsrIndices {
        crow_indices: index_bytes(encoding, "crow_indices")?,
        col_indices: index_bytes(encoding, "col_indices")?,
    })
}

/// The field `name` of `encoding`, a Python `SparseCsrEncoding`, which is a list of
/// integers, as the bytes of `int64`s.
fn index_bytes(encoding: &Bound<'_, PyAny>, name: &str) -> PyResult<Bytes> {
    let values: Vec<i64> = field(encoding, name)?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    Ok(Bytes::from(bytes))
}

/// The attribute `name` of `object`, as a `T`. An integer that a `T` cannot hold is a
/// `ValueError`.
fn field<'py, T>(object: &Bound<'py, PyAny>, name: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
    for<'a> <T as FromPyObject<'a, 'py>>::Error: Into<PyErr>,
{
    let error: PyErr = match object.getattr(name)?.extract() {
        Ok(value) => return Ok(value),
        Err(error) => error.into(),
    };
    if error.is_instance_of::<PyOverflowError>(object.py()) {
        return Err(PyValueError::new_err(format!("{name} is out of range")));
    }
    Err(error)
}

/// The attribute `name` of `object`, which must be a `bytes`. The bytes are shared with
/// Python, not copied: a `bytes` never changes, which is why nothing else is taken.
fn bytes_field(object: &Bound<'_, PyAny>, name: &str) -> PyResult<Bytes> {
    let value = object.getattr(name)?;
    if !value.is_instance_of::<PyBytes>() {
        return Err(wrong_type(name, "a bytes", &value));
    }
    Ok(value.extract::<Bytes>()?)
}

/// The bytes that `encoding`, a tensor's `DenseEncoding` or `SparseCsrEncoding`, views.
/// They are shared with Python when the encoding views all of a `bytes`, which never
/// changes, and copied otherwise.
fn encoding_bytes(encoding: &Bound<'_, PyAny>) -> PyResult<Bytes> {
    let view = encoding.getattr("_data")?;
    let viewed = view.getattr("obj")?;
    let viewed_length: usize = view.getattr("nbytes")?.extract()?;
    if viewed.is_instance_of::<PyBytes>() && viewed.len()? == viewed_length {
        return Ok(viewed.extract::<Bytes>()?);
    }
    let copied = PyBuffer::<u8>::get(&view)?.to_vec(view.py())?;
    Ok(Bytes::from(copied))
}

/// `None` for Python's `None`, and what `convert` makes of anything else.
fn optional<'py, T>(
    value: &Bound<'py, PyAny>,
    convert: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Option<T>> {
    if value.is_none() {
        return Ok(None);
    }
    convert(value).map(Some)
}

/// What `wrapper` holds in its `_variant`. `wrapper` must be an instance of the package's
/// class `class`, which keeps one of several dataclasses there; `what` names it in the
/// `TypeError` for an object of another type.
fn variant_of<'py>(
    wrapper: &Bound<'py, PyAny>,
    what: &str,
    class: &str,
    types: &Bound<'_, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    if !wrapper.is_instance(&types.getattr(class)?)? {
        return Err(wrong_type(what, &format!("a {class}"), wrapper));
    }
    wrapper.getattr("_variant")
}

fn wrong_type(what: &str, expected: &str, value: &Bound<'_, PyAny>) -> PyErr {
    let actual = value.get_type();
    let actual = actual.name().map_or_else(
        |_| "an object of another type".to_owned(),
        |name| name.to_string(),
    );
    PyTypeError::new_err(format!("{what} must be {expected}, not {actual}"))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{evaluate, sparse_row};
    use super::*;

    /// This is the only place where a caller's input meets the wire's messages. A field
    /// dropped or misread here would change what the caller samples without any error.
    #[test]
    fn a_generate_input_is_read_into_the_request_it_asks_for() {
        Python::initialize();
        let request = Python::attach(|py| {
            let module = evaluate(
                py,
                r#"
generate_input = GenerateInput(
    model=ModelIdentifier.from_weights_path("tinker://run/weights", base_model="a-base-model"),
    prompt=GeneratePrompt.from_chunks(
        [
            PromptChunk.from_tokens(int64([1, 2])),
            PromptChunk.from_image(b"an image", format="png", expected_tokens=4),
            PromptChunk.from_dmel(tensor("uint8", "B", [0] * 80, shape=(1, 80))),
        ]
    ),
    generation_params=GenerateParams(
        stop=StopCondition.from_strings(["\n\n"]),
        max_tokens=8, seed=11, temperature=0.5, top_k=40, top_p=0.75,
    ),
    response_options=GenerateResponseOptions(
        prompt_logprobs=PromptLogprobsOptions(last_n=1, topk=3),
        prompt_target_tokens=PromptTargetTokenOptions(
            target_token_ids=sparse_row("int64", "q", 5),
        ),
        prompt_alt=PromptAltOptions(alt_k=2),
        output_logprobs=OutputLogprobsOptions(topk=2),
    ),
)
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
            GenerateRequest::try_from(&module.getattr("generate_input").unwrap())
                .unwrap_or_else(|error| panic!("{error}"))
        });

        let model = ModelIdentifier::WeightsPath {
            weights_path: "tinker://run/weights".to_owned(),
            base_model: "a-base-model".to_owned(),
        };
        let int64s = |values: &[i64]| TensorData {
            dtype: TensorDtype::Int64,
            shape: vec![values.len() as i64],
            data: values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            sparse_csr: None,
        };
        let chunk = |variant| proto::PromptChunk {
            variant: Some(variant),
        };
        let chunks = vec![
            chunk(proto::prompt_chunk::Variant::EncodedText(
                proto::EncodedTextChunk {
                    tokens: Some(int64s(&[1, 2]).into()),
                },
            )),
            chunk(proto::prompt_chunk::Variant::Image(proto::ImageChunk {
                data: Bytes::from_static(b"an image"),
                format: proto::ImageFormat::Png.into(),
                expected_tokens: Some(4),
            })),
            chunk(proto::prompt_chunk::Variant::Dmel(proto::DmelChunk {
                dmel: Some(
                    TensorData {
                        dtype: TensorDtype::Uint8,
                        shape: vec![1, 80],
                        data: Bytes::from_static(&[0; 80]),
                        sparse_csr: None,
                    }
                    .into(),
                ),
            })),
        ];
        let start = proto::StartGenerate {
            prompt: Some(proto::GeneratePrompt {
                variant: Some(proto::generate_prompt::Variant::Chunks(
                    proto::ChunksPrompt { chunks },
                )),
            }),
            generate_params: Some(proto::GenerateParams {
                max_tokens: Some(8),
                seed: Some(11),
                temperature: Some(0.5),
                top_k: Some(40),
                top_p: Some(0.75),
                stop: Some(proto::StopCondition {
                    variant: Some(proto::stop_condition::Variant::Strings(
                        proto::StopStrings {
                            values: vec!["\n\n".to_owned()],
                        },
                    )),
                }),
            }),
            prompt_options: Some(proto::PromptOptions {
                prompt_logprobs: Some(proto::PromptLogprobsOptions {
                    last_n: Some(1),
                    topk: Some(3),
                }),
                prompt_target_tokens: Some(proto::PromptTargetTokenOptions {
                    target_token_ids: Some(
                        sparse_row(
                            TensorDtype::Int64,
                            Bytes::copy_from_slice(&5i64.to_le_bytes()),
                        )
                        .into(),
                    ),
                }),
                prompt_alt: Some(proto::PromptAltOptions { alt_k: 2 }),
            }),
            output_options: Some(proto::OutputOptions {
                output_logprobs: Some(proto::OutputLogprobsOptions { topk: Some(2) }),
            }),
        };
        assert_eq!(request, GenerateRequest::new(&model, start).unwrap());
    }

    /// A wrong object where an options dataclass belongs is the caller's mistake. It
    /// must be a `TypeError` that says what was expected, not an `AttributeError` about
    /// a field the object lacks.
    #[test]
    fn a_wrong_object_for_generation_params_is_a_type_error() {
        Python::initialize();
        Python::attach(|py| {
            let module = evaluate(
                py,
                r#"
generate_input = GenerateInput(
    model=ModelIdentifier.from_base_model("a-base-model"),
    prompt=GeneratePrompt.from_token_ids([1, 2]),
    generation_params=5,
)
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
            let generate_input = module.getattr("generate_input").unwrap();
            let error = GenerateRequest::try_from(&generate_input).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py), "{error}");
            assert_eq!(
                error.value(py).to_string(),
                "generation_params must be a GenerateParams, not int"
            );
        });
    }
}
