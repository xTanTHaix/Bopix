//! Pre-interleaved panel contract preparing quantized 2-D weights for Phase 5 BLIS microkernels.

use alloc::sync::Arc;

use bopix_error::QuantError;
use bopix_mem::{MemoryGovernor, SharedBuffer};

use crate::packing::packed_byte_len;
use crate::scheme::{PackedPanelLayout, QuantFormat};
use crate::tensor::{QuantMeta, QuantTensor};

#[derive(Copy, Clone)]
struct PanelDims {
    rows: usize,
    cols: usize,
    nr: usize,
    k_pack: usize,
    k_tiles: usize,
    n_tiles: usize,
    tile_elems: usize,
}

/// Reorders a 2-D `LinearRowMajor` quantized tensor into `NibbleInterleaved { nr, k_pack }` panels.
///
/// Out-of-bounds tile padding slots are strictly zero-filled so `unpack_panel_nibble_interleaved`
/// recovers the exact original tensor bit-for-bit.
///
/// # Errors
///
/// Returns [`QuantError`] on invalid panel dimensions, overflow, non-2D input, budget exhaustion,
/// or invariant failure.
pub fn pack_panel_nibble_interleaved(
    src: &QuantTensor,
    nr: usize,
    k_pack: usize,
    gov: &Arc<MemoryGovernor>,
) -> Result<QuantTensor, QuantError> {
    let src_read = src.packed.try_begin_read()?;
    let src_scales = src.scales.try_begin_read()?;
    src.validate_invariants_with_bytes(&src_read, &src_scales)?;
    if nr == 0 || k_pack == 0 {
        return Err(QuantError::InvalidPanelSpec {
            reason: "nr and k_pack must be positive",
        });
    }
    if src.meta.shape.len() != 2 {
        return Err(QuantError::InvalidPanelSpec {
            reason: "panel interleaving requires a 2-D matrix",
        });
    }
    if !matches!(src.meta.panel_layout, PackedPanelLayout::LinearRowMajor) {
        return Err(QuantError::InvalidPanelSpec {
            reason: "source tensor must be LinearRowMajor",
        });
    }

    let rows = src.meta.shape[0];
    let cols = src.meta.shape[1];
    let (_linear_elems, dims, padded_elems) = checked_panel_dims(rows, cols, nr, k_pack)?;
    let out_bytes =
        MemoryGovernor::checked_byte_size(packed_byte_len(padded_elems, src.meta.format), 1)?;

    // Allocate the destination directly under `gov` so zero scratch heap buffers bypass the
    // budget and unused tile slots / trailing sub-byte bits start strictly zeroed.
    let mut packed_buf = SharedBuffer::alloc_zeroed(out_bytes, gov)?;
    {
        let mut dst_write = packed_buf.try_begin_write_in_place("pack_panel_interleaved")?;
        copy_panel::<true>(&src_read, &mut dst_write, dims, src.meta.format);
    }
    drop(src_read);

    let meta = QuantMeta {
        panel_layout: PackedPanelLayout::NibbleInterleaved { nr, k_pack },
        ..src.meta.clone()
    };
    let qt = QuantTensor {
        meta,
        packed: packed_buf,
        scales: src.scales.clone(),
        zero_points: src.zero_points.clone(),
    };
    {
        let dst_read = qt.packed.try_begin_read()?;
        qt.validate_invariants_with_bytes(&dst_read, &src_scales)?;
    }
    Ok(qt)
}

/// Restores a `NibbleInterleaved` quantized matrix back to `LinearRowMajor`.
///
/// # Errors
///
/// Returns [`QuantError`] if source layout is invalid, budget is exhausted, or invariants fail.
pub fn unpack_panel_nibble_interleaved(
    src: &QuantTensor,
    gov: &Arc<MemoryGovernor>,
) -> Result<QuantTensor, QuantError> {
    let src_read = src.packed.try_begin_read()?;
    let src_scales = src.scales.try_begin_read()?;
    src.validate_invariants_with_bytes(&src_read, &src_scales)?;
    let PackedPanelLayout::NibbleInterleaved { nr, k_pack } = src.meta.panel_layout else {
        return Err(QuantError::InvalidPanelSpec {
            reason: "source tensor is not NibbleInterleaved",
        });
    };
    let rows = src.meta.shape[0];
    let cols = src.meta.shape[1];
    let (linear_elems, dims, _padded_elems) = checked_panel_dims(rows, cols, nr, k_pack)?;
    let out_bytes =
        MemoryGovernor::checked_byte_size(packed_byte_len(linear_elems, src.meta.format), 1)?;

    // Write unpacked slots directly into a governor-accounted zeroed buffer with no scratch `Vec`.
    let mut packed_buf = SharedBuffer::alloc_zeroed(out_bytes, gov)?;
    {
        let mut dst_write = packed_buf.try_begin_write_in_place("unpack_panel_interleaved")?;
        copy_panel::<false>(&src_read, &mut dst_write, dims, src.meta.format);
    }
    drop(src_read);

    let meta = QuantMeta {
        panel_layout: PackedPanelLayout::LinearRowMajor,
        ..src.meta.clone()
    };
    let qt = QuantTensor {
        meta,
        packed: packed_buf,
        scales: src.scales.clone(),
        zero_points: src.zero_points.clone(),
    };
    {
        let dst_read = qt.packed.try_begin_read()?;
        qt.validate_invariants_with_bytes(&dst_read, &src_scales)?;
    }
    Ok(qt)
}

fn copy_panel<const TO_PANEL: bool>(
    src: &[u8],
    dst: &mut [u8],
    dims: PanelDims,
    format: QuantFormat,
) {
    // Hoist format dispatch outside all four nested tile loops to avoid per-element branches.
    match format {
        QuantFormat::Int2 => copy_panel_subbyte::<2, 3, 1, 0x03, TO_PANEL>(src, dst, dims),
        QuantFormat::Int4 | QuantFormat::UInt4 => {
            copy_panel_subbyte::<1, 1, 2, 0x0F, TO_PANEL>(src, dst, dims);
        }
        QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => {
            copy_panel_bytes::<TO_PANEL>(src, dst, dims);
        }
    }
}

fn copy_panel_subbyte<
    const IDX_SHIFT: u32,
    const IDX_MASK: usize,
    const BIT_SHIFT: u32,
    const VAL_MASK: u8,
    const TO_PANEL: bool,
>(
    src: &[u8],
    dst: &mut [u8],
    dims: PanelDims,
) {
    for kt in 0..dims.k_tiles {
        let r_base = kt * dims.k_pack;
        let kr_len = (dims.rows - r_base).min(dims.k_pack);
        let k_tile_off = kt * dims.n_tiles;
        for nt in 0..dims.n_tiles {
            let c_base = nt * dims.nr;
            let nc_len = (dims.cols - c_base).min(dims.nr);
            let tile_base = (k_tile_off + nt) * dims.tile_elems;
            for kr in 0..kr_len {
                let row_base = (r_base + kr) * dims.cols + c_base;
                let panel_row_base = tile_base + kr * dims.nr;
                for nc in 0..nc_len {
                    let (src_idx, dst_idx) = if TO_PANEL {
                        (row_base + nc, panel_row_base + nc)
                    } else {
                        (panel_row_base + nc, row_base + nc)
                    };
                    let raw = (src[src_idx >> IDX_SHIFT] >> ((src_idx & IDX_MASK) << BIT_SHIFT))
                        & VAL_MASK;
                    dst[dst_idx >> IDX_SHIFT] |= raw << ((dst_idx & IDX_MASK) << BIT_SHIFT);
                }
            }
        }
    }
}

fn copy_panel_bytes<const TO_PANEL: bool>(src: &[u8], dst: &mut [u8], dims: PanelDims) {
    for kt in 0..dims.k_tiles {
        let r_base = kt * dims.k_pack;
        let kr_len = (dims.rows - r_base).min(dims.k_pack);
        let k_tile_off = kt * dims.n_tiles;
        for nt in 0..dims.n_tiles {
            let c_base = nt * dims.nr;
            let nc_len = (dims.cols - c_base).min(dims.nr);
            let tile_base = (k_tile_off + nt) * dims.tile_elems;
            for kr in 0..kr_len {
                let row_base = (r_base + kr) * dims.cols + c_base;
                let panel_row_base = tile_base + kr * dims.nr;
                if TO_PANEL {
                    dst[panel_row_base..panel_row_base + nc_len]
                        .copy_from_slice(&src[row_base..row_base + nc_len]);
                } else {
                    dst[row_base..row_base + nc_len]
                        .copy_from_slice(&src[panel_row_base..panel_row_base + nc_len]);
                }
            }
        }
    }
}

fn checked_panel_dims(
    rows: usize,
    cols: usize,
    nr: usize,
    k_pack: usize,
) -> Result<(usize, PanelDims, usize), QuantError> {
    let linear_elems = rows.checked_mul(cols).ok_or(QuantError::InvalidPanelSpec {
        reason: "matrix element count overflowed usize",
    })?;
    let k_tiles = rows.div_ceil(k_pack);
    let n_tiles = cols.div_ceil(nr);
    let tile_elems = k_pack.checked_mul(nr).ok_or(QuantError::InvalidPanelSpec {
        reason: "panel padded element count overflowed usize",
    })?;
    let padded_elems = k_tiles
        .checked_mul(n_tiles)
        .and_then(|t| t.checked_mul(tile_elems))
        .ok_or(QuantError::InvalidPanelSpec {
            reason: "panel padded element count overflowed usize",
        })?;
    let dims = PanelDims {
        rows,
        cols,
        nr,
        k_pack,
        k_tiles,
        n_tiles,
        tile_elems,
    };
    Ok((linear_elems, dims, padded_elems))
}

#[cfg(test)]
#[inline]
const fn panel_index(r: usize, c: usize, nr: usize, k_pack: usize, n_tiles: usize) -> usize {
    let kt = r / k_pack;
    let kr = r % k_pack;
    let nt = c / nr;
    let nc = c % nr;
    ((kt * n_tiles + nt) * k_pack + kr) * nr + nc
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::{QuantFormat, checked_panel_dims, copy_panel, panel_index};

    #[test]
    fn nested_tile_loops_match_panel_index() {
        for (rows, cols, nr, k_pack) in [(1, 1, 4, 8), (5, 7, 4, 2), (17, 19, 8, 4)] {
            let (linear_elems, dims, padded_elems) =
                checked_panel_dims(rows, cols, nr, k_pack).unwrap();
            let src: alloc::vec::Vec<u8> = (0..linear_elems)
                .map(|i| u8::try_from((i * 37 + 11) % 251).unwrap())
                .collect();
            let mut actual = vec![0u8; padded_elems];
            copy_panel::<true>(&src, &mut actual, dims, QuantFormat::Fp8E4M3Fn);

            let mut expected = vec![0u8; padded_elems];
            for r in 0..rows {
                for c in 0..cols {
                    let dst_idx = panel_index(r, c, nr, k_pack, dims.n_tiles);
                    expected[dst_idx] = src[r * cols + c];
                }
            }
            assert_eq!(actual, expected);

            let mut round_trip = vec![0u8; linear_elems];
            copy_panel::<false>(&actual, &mut round_trip, dims, QuantFormat::Fp8E4M3Fn);
            assert_eq!(round_trip, src);
        }
    }
}
