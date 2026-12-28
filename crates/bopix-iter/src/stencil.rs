//! Exact non-overlapping halo domain partitioner and boundary index resolver.
//!
//! The partition consists of one branch-free interior box plus at most `2 * ndim` disjoint halo
//! slabs. Every coordinate of the domain is covered exactly once, and [`resolve_halo_index`]
//! mirrors `bopix_array::NdArray::pad` boundary semantics bit-for-bit.

use alloc::vec;
use alloc::vec::Vec;

use bopix_array::PadMode;
use bopix_error::IterError;

/// Halo-aware N-D stencil region tag.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum StencilRegion {
    /// Completely inside `[lo_k, shape[k] - hi_k)` on every axis — zero boundary branches.
    Interior,
    /// Falls inside at least one halo margin `[0, lo_k)` or `[shape[k] - hi_k, shape[k])`.
    Boundary,
}

/// Axis-aligned hyper-rectangle `[start[k], end[k])`.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct DomainBox {
    /// Inclusive start coordinate per axis.
    pub start: Vec<usize>,
    /// Exclusive end coordinate per axis.
    pub end: Vec<usize>,
    /// Interior or boundary classification of this box.
    pub region: StencilRegion,
}

/// Exact non-overlapping partition of `[0, shape[0]) x ... x [0, shape[d-1])`.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct HaloPartition {
    /// Interior box when the domain is strictly larger than the halo margins on every axis.
    pub interior: Option<DomainBox>,
    /// Disjoint boundary slabs (at most `2 * ndim`).
    pub boundary_slabs: Vec<DomainBox>,
}

/// Builds exact non-overlapping interior + `<= 2*ndim` boundary slabs for asymmetric radii
/// `(before, after)`.
///
/// # Errors
///
/// Returns [`IterError::StencilRadiusMismatch`] when `radii.len() != shape.len()`.
pub fn partition_halo_domain(
    shape: &[usize],
    radii: &[(usize, usize)],
) -> Result<HaloPartition, IterError> {
    if radii.len() != shape.len() {
        return Err(IterError::StencilRadiusMismatch {
            ndim: shape.len(),
            radii_len: radii.len(),
        });
    }
    let ndim = shape.len();
    if shape.contains(&0) {
        return Ok(HaloPartition {
            interior: None,
            boundary_slabs: Vec::new(),
        });
    }
    let has_interior = radii
        .iter()
        .zip(shape.iter())
        .all(|(&(lo, hi), &dim)| lo.checked_add(hi).is_some_and(|sum| dim > sum));
    if !has_interior {
        return Ok(HaloPartition {
            interior: None,
            boundary_slabs: vec![DomainBox {
                start: vec![0usize; ndim],
                end: shape.to_vec(),
                region: StencilRegion::Boundary,
            }],
        });
    }

    let interior = DomainBox {
        start: radii.iter().map(|&(lo, _)| lo).collect(),
        end: radii
            .iter()
            .zip(shape.iter())
            .map(|(&(_, hi), &dim)| dim - hi)
            .collect(),
        region: StencilRegion::Interior,
    };
    let boundary_slabs = build_boundary_slabs(shape, radii);
    Ok(HaloPartition {
        interior: Some(interior),
        boundary_slabs,
    })
}

fn build_boundary_slabs(shape: &[usize], radii: &[(usize, usize)]) -> Vec<DomainBox> {
    let ndim = shape.len();
    let mut boundary_slabs = Vec::with_capacity(2 * ndim);
    for axis in 0..ndim {
        let (lo, hi) = radii[axis];
        let dim = shape[axis];
        let mut base_start = Vec::with_capacity(ndim);
        let mut base_end = Vec::with_capacity(ndim);
        for j in 0..ndim {
            match j.cmp(&axis) {
                core::cmp::Ordering::Less => {
                    base_start.push(radii[j].0);
                    base_end.push(shape[j] - radii[j].1);
                }
                core::cmp::Ordering::Greater => {
                    base_start.push(0);
                    base_end.push(shape[j]);
                }
                core::cmp::Ordering::Equal => {
                    base_start.push(0);
                    base_end.push(0);
                }
            }
        }
        if lo > 0 {
            let mut start = base_start.clone();
            let mut end = base_end.clone();
            start[axis] = 0;
            end[axis] = lo;
            boundary_slabs.push(DomainBox {
                start,
                end,
                region: StencilRegion::Boundary,
            });
        }
        if hi > 0 {
            let mut start = base_start;
            let mut end = base_end;
            start[axis] = dim - hi;
            end[axis] = dim;
            boundary_slabs.push(DomainBox {
                start,
                end,
                region: StencilRegion::Boundary,
            });
        }
    }
    boundary_slabs
}

/// Maps any signed coordinate `pos` (`-before <= pos < dim + after`) using `PadMode`.
///
/// Returns `None` for out-of-bounds coordinates under [`PadMode::Constant`] (constant fill), or
/// for boundary modes applied to a zero-length axis.
#[must_use]
pub fn resolve_halo_index(pos: i128, dim: usize, mode: PadMode) -> Option<usize> {
    if let (Ok(p), Ok(d)) = (isize::try_from(pos), isize::try_from(dim)) {
        if p >= 0 && p < d {
            return usize::try_from(p).ok();
        }
        return match mode {
            PadMode::Constant(_) => None,
            PadMode::Edge => {
                if dim == 0 {
                    None
                } else if p < 0 {
                    Some(0)
                } else {
                    Some(dim - 1)
                }
            }
            PadMode::Reflect => {
                if dim == 0 {
                    None
                } else if dim <= 1 {
                    Some(0)
                } else if let Some(period) = (d - 1).checked_mul(2) {
                    let m = p.rem_euclid(period);
                    let d_minus_1 = d - 1;
                    let idx = if m > d_minus_1 { period - m } else { m };
                    usize::try_from(idx).ok()
                } else {
                    resolve_halo_index_wide(pos, dim, mode)
                }
            }
            PadMode::Wrap => {
                if dim == 0 {
                    None
                } else {
                    usize::try_from(p.rem_euclid(d)).ok()
                }
            }
        };
    }
    resolve_halo_index_wide(pos, dim, mode)
}

fn resolve_halo_index_wide(pos: i128, dim: usize, mode: PadMode) -> Option<usize> {
    let dim_i = i128::try_from(dim).unwrap_or(i128::MAX);
    if pos >= 0 && pos < dim_i {
        return usize::try_from(pos).ok();
    }
    match mode {
        PadMode::Constant(_) => None,
        PadMode::Edge => {
            if dim == 0 {
                None
            } else if pos < 0 {
                Some(0)
            } else {
                Some(dim - 1)
            }
        }
        PadMode::Reflect => {
            if dim == 0 {
                return None;
            }
            if dim <= 1 {
                return Some(0);
            }
            let period = 2i128
                .checked_mul(dim_i.saturating_sub(1))
                .unwrap_or(i128::MAX);
            if period <= 0 {
                return Some(0);
            }
            let m = pos.rem_euclid(period);
            let d_minus_1 = dim_i - 1;
            let idx = if m > d_minus_1 { period - m } else { m };
            usize::try_from(idx).ok()
        }
        PadMode::Wrap => {
            if dim == 0 {
                None
            } else {
                usize::try_from(pos.rem_euclid(dim_i)).ok()
            }
        }
    }
}

/// Runs an N-D stencil callback over interior (branch-free) and boundary (mode-resolved) regions.
///
/// # Errors
///
/// Returns [`IterError::StencilRadiusMismatch`] when `radii.len() != shape.len()`,
/// [`IterError::InvalidStencilBoundary`] when a non-constant boundary mode is requested for a
/// zero-length axis with a positive radius, or propagates the callback's error.
pub fn for_each_stencil_site<F>(
    shape: &[usize],
    radii: &[(usize, usize)],
    mode: PadMode,
    mut visit: F,
) -> Result<(), IterError>
where
    F: FnMut(&[usize], StencilRegion) -> Result<(), IterError>,
{
    if radii.len() != shape.len() {
        return Err(IterError::StencilRadiusMismatch {
            ndim: shape.len(),
            radii_len: radii.len(),
        });
    }
    if !matches!(mode, PadMode::Constant(_)) {
        for (axis, (&(lo, hi), &dim)) in radii.iter().zip(shape.iter()).enumerate() {
            if dim == 0 && (lo > 0 || hi > 0) {
                return Err(IterError::InvalidStencilBoundary {
                    axis,
                    reason: "edge/reflect/wrap boundary mode cannot pad a zero-length axis",
                });
            }
        }
    }
    let partition = partition_halo_domain(shape, radii)?;
    if let Some(box_) = &partition.interior {
        visit_box(box_, &mut visit)?;
    }
    for box_ in &partition.boundary_slabs {
        visit_box(box_, &mut visit)?;
    }
    Ok(())
}

fn visit_box<F>(box_: &DomainBox, visit: &mut F) -> Result<(), IterError>
where
    F: FnMut(&[usize], StencilRegion) -> Result<(), IterError>,
{
    let ndim = box_.start.len();
    if ndim == 0 {
        return visit(&[], box_.region);
    }
    let mut coords = box_.start.clone();
    loop {
        visit(&coords, box_.region)?;
        let mut advanced = false;
        for axis in (0..ndim).rev() {
            coords[axis] += 1;
            if coords[axis] < box_.end[axis] {
                advanced = true;
                break;
            }
            coords[axis] = box_.start[axis];
        }
        if !advanced {
            break;
        }
    }
    Ok(())
}
