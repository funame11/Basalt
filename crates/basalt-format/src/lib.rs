//! GGUF / SafeTensors / .dnst の読み書きと量子化。

pub mod convert;
pub mod dnst;
pub mod gguf;
pub mod hf;
pub mod int4;
pub mod quant;
pub mod tokenizer;

use basalt_core::{Error, Result};
use std::path::Path;

/// ファイルを読み取り専用でメモリに対応付ける。
fn map(path: &Path) -> Result<memmap2::Mmap> {
    let f = std::fs::File::open(path).map_err(|e| Error::io(path.display(), e))?;
    // SAFETY: 読み取り専用で開く。変換中にほかのプロセスが書き換えないことは利用者の責任とする。
    unsafe { memmap2::Mmap::map(&f) }.map_err(|e| Error::io(path.display(), e))
}
