pub mod bitio;
pub mod entity_blob;
pub mod format;
pub mod headers;
pub mod messages;
pub mod packet_entities;
pub mod schema;

use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressMode {
    Max,
    Balanced,
    Fast,
}

#[derive(Debug, Clone, Copy)]
pub struct CompressOptions {
    pub zstd_level: i32,
    pub chunk_target_bytes: usize,
    pub mode: CompressMode,
    pub parallel: bool,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            zstd_level: 12,
            chunk_target_bytes: 4 * 1024 * 1024,
            mode: CompressMode::Max,
            parallel: true,
        }
    }
}

pub fn compress(raw_demo: &[u8]) -> Result<Vec<u8>> {
    compress_with_options(raw_demo, &CompressOptions::default())
}

pub fn compress_with_options(raw_demo: &[u8], opts: &CompressOptions) -> Result<Vec<u8>> {
    format::compress_demo(raw_demo, opts)
}

pub fn decompressed_len(compressed: &[u8]) -> Result<usize> {
    format::raw_len(compressed)
}

pub fn decompress_into(compressed: &[u8], out: &mut [u8]) -> Result<usize> {
    format::decompress_demo_into(compressed, out, false)
}

pub fn decompress_mt_into(compressed: &[u8], out: &mut [u8]) -> Result<usize> {
    format::decompress_demo_into(compressed, out, true)
}

pub fn decompress(compressed: &[u8]) -> Result<Vec<u8>> {
    format::decompress_demo(compressed, false)
}

pub fn decompress_mt(compressed: &[u8]) -> Result<Vec<u8>> {
    format::decompress_demo(compressed, true)
}
