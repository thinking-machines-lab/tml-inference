//! Message framing of the inference stream.
//!
//! HTTP carries a byte stream with no message boundaries, so each message travels as a
//! frame, in both directions:
//!
//! ```text
//! [payload length: u32, big-endian][payload]
//! ```
//!
//! The transport splits that stream wherever it likes: a chunk can end inside a length
//! prefix or a payload, and can hold many frames. A payload may be empty, which is how a
//! protobuf message with every field at its default serializes.

use std::fmt;
use std::io;

use bytes::{Buf, Bytes, BytesMut};
use futures_util::{Stream, TryStreamExt};
use tokio_util::codec::length_delimited::Builder;
use tokio_util::codec::{Encoder, LengthDelimitedCodec};
use tokio_util::io::StreamReader;

const LENGTH_PREFIX_BYTES: usize = size_of::<u32>();

/// Why a stream of frames ended early.
#[derive(Debug)]
pub enum DecodeError<E> {
    /// The source of the chunks failed with this error.
    Source(E),
    /// The stream ended inside a frame.
    Framing(io::Error),
}

/// Turn a stream of arbitrarily split chunks into a stream of frame payloads.
///
/// The stream ends after its first error. An error of `chunks` is reported after the
/// frames that arrived before it.
///
/// A frame may be as long as its length prefix can say: whoever sends the frames is
/// trusted with how much the reader holds.
pub fn decode_frames<S, B, E>(chunks: S) -> impl Stream<Item = Result<Bytes, DecodeError<E>>>
where
    S: Stream<Item = Result<B, E>>,
    B: Buf,
    E: Send + Sync + 'static,
{
    // The reader takes `io::Error` only, so an error of `chunks` crosses it wrapped and
    // is unwrapped on the other side.
    let chunks = chunks.map_err(|error| io::Error::other(SourceError { error }));
    length_prefix()
        // Leave the length prefix in the buffer until its frame is whole. By default the
        // codec consumes it on arrival, so a stream that ends right after one leaves
        // nothing behind and reads as a clean end.
        .num_skip(0)
        .length_adjustment(LENGTH_PREFIX_BYTES as isize)
        .new_read(StreamReader::new(chunks))
        .map_ok(|mut frame| {
            frame.advance(LENGTH_PREFIX_BYTES);
            frame.freeze()
        })
        .map_err(|error| match error.downcast::<SourceError<E>>() {
            Ok(SourceError { error }) => DecodeError::Source(error),
            Err(error) => DecodeError::Framing(error),
        })
}

/// The frame that carries `payload`: its length prefix, then the payload.
///
/// Fails with [`io::ErrorKind::InvalidInput`] for a payload longer than the length
/// prefix can count.
pub fn encode_frame(payload: &[u8]) -> io::Result<Bytes> {
    let mut frame = BytesMut::new();
    length_prefix().new_codec().encode(payload, &mut frame)?;
    Ok(frame.freeze())
}

/// The length prefix of both directions.
fn length_prefix() -> Builder {
    let mut builder = LengthDelimitedCodec::builder();
    builder
        .length_field_type::<u32>()
        .big_endian()
        // The codec's own default is a limit of 8 MiB.
        .max_frame_length(u32::MAX as usize);
    builder
}

/// An error of the chunk stream on its way through the reader.
struct SourceError<E> {
    error: E,
}

impl<E> fmt::Debug for SourceError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SourceError")
    }
}

impl<E> fmt::Display for SourceError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the source of the chunks failed")
    }
}

impl<E> std::error::Error for SourceError<E> {}

#[cfg(test)]
mod tests {
    use futures_util::{stream, FutureExt, StreamExt};

    use super::*;

    /// What `decode_frames` yields, with each error reduced to what tells it apart.
    #[derive(Debug, PartialEq)]
    enum Decoded {
        Payload(Vec<u8>),
        SourceFailed,
        Truncated,
    }

    /// A payload of every kind the prefix has to count: empty, short, and long enough
    /// to need the second byte of the prefix.
    fn payloads() -> Vec<Vec<u8>> {
        vec![vec![], b"abc".to_vec(), vec![7; 258], vec![], vec![0xff; 5]]
    }

    /// Frame the payloads without going through the code under test.
    fn wire(payloads: &[Vec<u8>]) -> Vec<u8> {
        let mut wire = Vec::new();
        for payload in payloads {
            wire.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_be_bytes());
            wire.extend_from_slice(payload);
        }
        wire
    }

    /// Ways a transport may deliver `wire`: whole, a byte at a time, and cut in two at
    /// every position, with an empty chunk at the cut.
    fn splits(wire: &[u8]) -> Vec<Vec<&[u8]>> {
        let mut splits = vec![vec![wire], wire.chunks(1).collect()];
        for cut in 0..=wire.len() {
            splits.push(vec![&wire[..cut], &[], &wire[cut..]]);
        }
        splits
    }

    /// The payloads whose frames lie wholly within the first `received` bytes of their
    /// encoding, and whether those bytes end on a frame boundary.
    fn whole_frames(payloads: &[Vec<u8>], received: usize) -> (Vec<Decoded>, bool) {
        let mut frames = Vec::new();
        let mut boundary = 0;
        for payload in payloads {
            let end = boundary + LENGTH_PREFIX_BYTES + payload.len();
            if end > received {
                break;
            }
            frames.push(Decoded::Payload(payload.clone()));
            boundary = end;
        }
        (frames, boundary == received)
    }

    fn decode(chunks: Vec<Result<&[u8], ()>>) -> Vec<Decoded> {
        decode_frames(stream::iter(chunks))
            .map(|frame| match frame {
                Ok(payload) => Decoded::Payload(payload.to_vec()),
                Err(DecodeError::Source(())) => Decoded::SourceFailed,
                Err(DecodeError::Framing(_)) => Decoded::Truncated,
            })
            .collect()
            .now_or_never()
            .expect("chunks held in memory are always ready")
    }

    fn ok(chunks: Vec<&[u8]>) -> Vec<Result<&[u8], ()>> {
        chunks.into_iter().map(Ok).collect()
    }

    /// The transport decides where chunks end, so the payloads must not depend on it.
    #[test]
    fn payloads_are_the_same_however_the_stream_is_split() {
        let payloads = payloads();
        let wire = wire(&payloads);
        let expected: Vec<_> = payloads.into_iter().map(Decoded::Payload).collect();
        for split in splits(&wire) {
            assert_eq!(decode(ok(split)), expected);
        }
    }

    /// A connection that drops mid-message must not read as a stream that ended
    /// normally, wherever it drops: also right after a length prefix, where nothing of
    /// the payload has arrived.
    #[test]
    fn a_stream_that_ends_inside_a_frame_is_an_error() {
        let payloads = payloads();
        let wire = wire(&payloads);
        for cut in 0..=wire.len() {
            let (mut expected, on_boundary) = whole_frames(&payloads, cut);
            if !on_boundary {
                expected.push(Decoded::Truncated);
            }
            for split in splits(&wire[..cut]) {
                assert_eq!(decode(ok(split)), expected, "cut at {cut}");
            }
        }
    }

    /// A failed connection is reported as the connection's own error, after the frames
    /// that arrived whole, not as a framing error for the frame it cut short.
    #[test]
    fn a_source_error_follows_the_frames_before_it() {
        let wire = wire(&[b"abc".to_vec(), b"de".to_vec()]);
        let chunks = vec![Ok(&wire[..9]), Err(()), Ok(&wire[9..])];
        assert_eq!(
            decode(chunks),
            [Decoded::Payload(b"abc".to_vec()), Decoded::SourceFailed]
        );
    }

    /// What the client sends must be what the server's decoder reads: this pins the
    /// prefix's width and byte order independently of `decode_frames`.
    #[test]
    fn a_frame_is_a_big_endian_u32_length_then_the_payload() {
        assert_eq!(
            encode_frame(b"abc").unwrap()[..],
            [0, 0, 0, 3, b'a', b'b', b'c']
        );
        assert_eq!(encode_frame(b"").unwrap()[..], [0, 0, 0, 0]);
        let long = encode_frame(&[7; 258]).unwrap();
        assert_eq!(long[..LENGTH_PREFIX_BYTES], [0, 0, 1, 2]);
        assert_eq!(long[LENGTH_PREFIX_BYTES..], [7; 258]);
    }
}
