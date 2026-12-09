//! The protobuf messages a generate stream carries: requests to the server and its
//! responses.

// A generated oneof holds each of its messages inline, however their sizes differ.
#[allow(clippy::large_enum_variant)]
mod generated;

pub use generated::*;
