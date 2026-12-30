//! Scoped IEEE 754 floating-point error context (`Ignore` / `Warn` / `Raise`).
//!
//! Under `std`, policy and sticky flags live in a packed `thread_local!` `Cell<u16>`
//! (`policy | (flags << 8)`) so concurrent threads never observe each other's traps.
//! Under `no_std`, the same packed layout lives in a single process-wide `AtomicU16`
//! so observations are never torn and flag updates use atomic bit operations.
//! A guard restores the previous policy *and* the previous sticky flags on drop
//! (including during unwinding), matching trap `N31`.

use bopix_error::SimdError;

#[cfg(not(feature = "std"))]
use core::sync::atomic::{AtomicU16, Ordering};

/// Bitmask of IEEE 754 exception flags raised by arithmetic operations.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub struct IeeeFlags(u8);

impl IeeeFlags {
    /// No exception flag set.
    pub const NONE: u8 = 0;
    /// Division of a finite non-zero value by zero.
    pub const DIVIDE_BY_ZERO: u8 = 1 << 0;
    /// Result magnitude exceeded the destination format's finite range.
    pub const OVERFLOW: u8 = 1 << 1;
    /// Result magnitude fell below the destination format's normal range.
    pub const UNDERFLOW: u8 = 1 << 2;
    /// Invalid operand combination such as `0/0`, `inf - inf`, or `sqrt(-1)`.
    pub const INVALID: u8 = 1 << 3;
    /// Union of every defined flag bit.
    pub const ALL: u8 = Self::DIVIDE_BY_ZERO | Self::OVERFLOW | Self::UNDERFLOW | Self::INVALID;

    /// Wraps raw flag bits, masking off undefined high bits.
    #[inline]
    #[must_use]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL)
    }

    /// Wraps raw flag bits, returning `None` when undefined high bits are present.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if (bits & !Self::ALL) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Returns the raw flag bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` when no flag is set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when every bit in `other` is also set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when any bit in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the bitwise union of both flag sets.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Policy action applied when a specific IEEE 754 exception occurs.
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
#[repr(u8)]
pub enum ErrAction {
    /// Record the sticky flag and continue quietly.
    #[default]
    Ignore = 0,
    /// Record the sticky flag and continue (callers may inspect `current_ieee_flags`).
    Warn = 1,
    /// Record the sticky flag and return `SimdError::IeeeException`.
    Raise = 2,
}

impl ErrAction {
    /// Decodes the 2-bit action encoding used in the packed policy word.
    #[inline]
    #[must_use]
    const fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            1 => Self::Warn,
            2 => Self::Raise,
            _ => Self::Ignore,
        }
    }
}

/// Per-exception policy configuration for the scoped IEEE error context.
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
pub struct IeeeErrorPolicy {
    /// Action for division by zero.
    pub divide_by_zero: ErrAction,
    /// Action for overflow.
    pub overflow: ErrAction,
    /// Action for underflow.
    pub underflow: ErrAction,
    /// Action for invalid operations.
    pub invalid: ErrAction,
}

impl IeeeErrorPolicy {
    /// Policy that records flags without raising any exception.
    pub const IGNORE_ALL: Self = Self {
        divide_by_zero: ErrAction::Ignore,
        overflow: ErrAction::Ignore,
        underflow: ErrAction::Ignore,
        invalid: ErrAction::Ignore,
    };

    /// Policy that records flags and warns (via sticky flags) for every exception.
    pub const WARN_ALL: Self = Self {
        divide_by_zero: ErrAction::Warn,
        overflow: ErrAction::Warn,
        underflow: ErrAction::Warn,
        invalid: ErrAction::Warn,
    };

    /// Policy that raises on every exception.
    pub const RAISE_ALL: Self = Self {
        divide_by_zero: ErrAction::Raise,
        overflow: ErrAction::Raise,
        underflow: ErrAction::Raise,
        invalid: ErrAction::Raise,
    };

    /// Packs the four 2-bit actions into one byte.
    #[inline]
    #[must_use]
    const fn encode(self) -> u8 {
        (self.divide_by_zero as u8)
            | ((self.overflow as u8) << 2)
            | ((self.underflow as u8) << 4)
            | ((self.invalid as u8) << 6)
    }

    /// Unpacks a byte produced by [`Self::encode`].
    #[inline]
    #[must_use]
    const fn decode(raw: u8) -> Self {
        Self {
            divide_by_zero: ErrAction::from_bits(raw),
            overflow: ErrAction::from_bits(raw >> 2),
            underflow: ErrAction::from_bits(raw >> 4),
            invalid: ErrAction::from_bits(raw >> 6),
        }
    }

    /// Selects the action configured for a single flag bit.
    #[inline]
    #[must_use]
    const fn action_for(self, flag_bit: u8) -> ErrAction {
        if (flag_bit & IeeeFlags::DIVIDE_BY_ZERO) != 0 {
            self.divide_by_zero
        } else if (flag_bit & IeeeFlags::OVERFLOW) != 0 {
            self.overflow
        } else if (flag_bit & IeeeFlags::UNDERFLOW) != 0 {
            self.underflow
        } else {
            self.invalid
        }
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    /// Packed `policy | (flags << 8)` thread-local state.
    static IEEE_STATE: core::cell::Cell<u16> = const { core::cell::Cell::new(0) };
}

/// Process-wide packed `policy | (flags << 8)` state for `no_std` builds.
#[cfg(not(feature = "std"))]
static IEEE_STATE: AtomicU16 = AtomicU16::new(0);

/// Decodes a packed `policy | (flags << 8)` word without lossy or truncating casts.
#[inline]
#[must_use]
const fn unpack_state(packed: u16) -> (IeeeErrorPolicy, IeeeFlags) {
    let [policy_byte, flag_byte] = packed.to_le_bytes();
    let policy = IeeeErrorPolicy::decode(policy_byte);
    let flags = IeeeFlags::from_bits_truncate(flag_byte);
    (policy, flags)
}

/// Encodes `(policy, flags)` into the packed `policy | (flags << 8)` word.
#[inline]
#[must_use]
const fn pack_state(policy: IeeeErrorPolicy, flags: IeeeFlags) -> u16 {
    u16::from_le_bytes([policy.encode(), flags.bits()])
}

/// Reads the current packed state as `(policy, flags)`.
#[inline]
fn load_state() -> (IeeeErrorPolicy, IeeeFlags) {
    #[cfg(feature = "std")]
    {
        unpack_state(IEEE_STATE.with(core::cell::Cell::get))
    }
    #[cfg(not(feature = "std"))]
    {
        unpack_state(IEEE_STATE.load(Ordering::Acquire))
    }
}

/// Atomically replaces the packed state word and returns the prior `(policy, flags)`.
#[inline]
fn swap_state(policy: IeeeErrorPolicy, flags: IeeeFlags) -> (IeeeErrorPolicy, IeeeFlags) {
    let next = pack_state(policy, flags);
    #[cfg(feature = "std")]
    {
        unpack_state(IEEE_STATE.with(|cell| cell.replace(next)))
    }
    #[cfg(not(feature = "std"))]
    {
        unpack_state(IEEE_STATE.swap(next, Ordering::AcqRel))
    }
}

/// RAII guard that restores the previous IEEE policy and sticky flags when dropped.
#[derive(Debug)]
pub struct IeeeErrorGuard {
    previous_policy: IeeeErrorPolicy,
    previous_flags: IeeeFlags,
}

impl Drop for IeeeErrorGuard {
    fn drop(&mut self) {
        // Restore both packed bytes atomically so early returns and unwinds leave the
        // caller's context exactly as it was before `enter_ieee_policy` (trap `N31`:
        // inner-scope flags must not leak into an outer scope).
        let _ = swap_state(self.previous_policy, self.previous_flags);
    }
}

/// Enters a scoped IEEE 754 error policy, returning a guard that restores prior state.
///
/// Under `std`, state is thread-local. Under `no_std`, state is process-wide; nested
/// guards assume single-threaded scoping so inner flags do not overwrite another thread's
/// state.
#[must_use]
pub fn enter_ieee_policy(policy: IeeeErrorPolicy) -> IeeeErrorGuard {
    // Atomically clear sticky flags on entry and install `policy`, capturing the exact
    // prior `(policy, flags)` pair without any torn intermediate observation.
    let (previous_policy, previous_flags) = swap_state(policy, IeeeFlags(IeeeFlags::NONE));
    IeeeErrorGuard {
        previous_policy,
        previous_flags,
    }
}

/// Returns the current sticky IEEE 754 exception flags.
#[inline]
#[must_use]
pub fn current_ieee_flags() -> IeeeFlags {
    load_state().1
}

/// Returns `true` when any exception class is configured to record flags (`Warn` or `Raise`).
///
/// The slice dispatcher uses this to select scalar lane-by-lane execution when an
/// exception must be recorded or surfaced as [`SimdError::IeeeException`] (`E0601`),
/// because only scalar lanes can report the offending flag deterministically per element.
#[inline]
#[must_use]
pub(crate) fn policy_records_flags() -> bool {
    let (policy, _) = load_state();
    policy.divide_by_zero != ErrAction::Ignore
        || policy.overflow != ErrAction::Ignore
        || policy.underflow != ErrAction::Ignore
        || policy.invalid != ErrAction::Ignore
}

/// Clears all sticky IEEE 754 exception flags in the current context.
#[inline]
pub fn clear_ieee_flags() {
    #[cfg(feature = "std")]
    {
        IEEE_STATE.with(|cell| {
            cell.set(cell.get() & 0x00FF);
        });
    }
    #[cfg(not(feature = "std"))]
    {
        // Clear only the high flag byte atomically so concurrent policy updates survive.
        let _ = IEEE_STATE.fetch_and(0x00FF, Ordering::AcqRel);
    }
}

/// Records one IEEE 754 exception flag and applies the active policy.
///
/// # Errors
///
/// - Returns [`SimdError::InvalidFloatFormatParam`] when `flag` is not exactly one defined
///   `IeeeFlags` bit. Using `InvalidFloatFormatParam` rather than `IeeeException` avoids
///   conflating invalid API arguments with genuine floating-point exceptions.
/// - Returns [`SimdError::IeeeException`] carrying the offending flag bit when the active
///   policy for that flag is [`ErrAction::Raise`].
pub fn record_ieee_flag(op: &'static str, flag: u8) -> Result<(), SimdError> {
    // Exactly one defined flag bit is allowed per record call so the raise payload is
    // unambiguous and invalid masks fail fast instead of silently corrupting sticky flags.
    if flag == 0 || (flag & !IeeeFlags::ALL) != 0 || (flag & (flag - 1)) != 0 {
        return Err(SimdError::InvalidFloatFormatParam {
            reason: "flag must be a single defined IeeeFlags bit",
        });
    }
    let flag_mask = u16::from(flag) << 8;
    #[cfg(feature = "std")]
    let policy = IEEE_STATE.with(|cell| {
        let prev = cell.get();
        cell.set(prev | flag_mask);
        unpack_state(prev).0
    });
    #[cfg(not(feature = "std"))]
    let policy = {
        // Single atomic RMW prevents lost flag updates and captures the matching policy byte.
        let prev = IEEE_STATE.fetch_or(flag_mask, Ordering::AcqRel);
        unpack_state(prev).0
    };
    match policy.action_for(flag) {
        ErrAction::Raise => Err(SimdError::IeeeException { op, flags: flag }),
        ErrAction::Warn | ErrAction::Ignore => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::{
        ErrAction, IeeeErrorPolicy, IeeeFlags, clear_ieee_flags, current_ieee_flags,
        enter_ieee_policy, record_ieee_flag,
    };
    use bopix_error::SimdError;

    #[test]
    fn raise_returns_exact_flag_bit() {
        let guard = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);
        let div = record_ieee_flag("div", IeeeFlags::DIVIDE_BY_ZERO);
        assert_eq!(
            div,
            Err(SimdError::IeeeException {
                op: "div",
                flags: IeeeFlags::DIVIDE_BY_ZERO,
            })
        );
        let invalid = record_ieee_flag("sqrt", IeeeFlags::INVALID);
        assert_eq!(
            invalid,
            Err(SimdError::IeeeException {
                op: "sqrt",
                flags: IeeeFlags::INVALID,
            })
        );
        assert!(current_ieee_flags().contains(IeeeFlags::from_bits_truncate(
            IeeeFlags::DIVIDE_BY_ZERO | IeeeFlags::INVALID
        )));
        drop(guard);
    }

    #[test]
    fn nested_guard_restores_policy_and_sticky_flags() {
        clear_ieee_flags();
        let outer = enter_ieee_policy(IeeeErrorPolicy::WARN_ALL);
        assert!(record_ieee_flag("outer", IeeeFlags::OVERFLOW).is_ok());
        assert!(current_ieee_flags().contains(IeeeFlags::from_bits_truncate(IeeeFlags::OVERFLOW)));

        {
            let inner = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);
            assert!(current_ieee_flags().is_empty());
            assert!(record_ieee_flag("inner", IeeeFlags::UNDERFLOW).is_err());
            drop(inner);
        }

        // Outer sticky flags and non-raising policy are back in force.
        assert!(current_ieee_flags().contains(IeeeFlags::from_bits_truncate(IeeeFlags::OVERFLOW)));
        assert!(record_ieee_flag("outer2", IeeeFlags::INVALID).is_ok());
        drop(outer);
    }

    #[test]
    fn policy_encoding_round_trips_all_actions() {
        let policy = IeeeErrorPolicy {
            divide_by_zero: ErrAction::Raise,
            overflow: ErrAction::Warn,
            underflow: ErrAction::Ignore,
            invalid: ErrAction::Raise,
        };
        let decoded = IeeeErrorPolicy::decode(policy.encode());
        assert_eq!(decoded, policy);
    }

    #[test]
    fn invalid_flag_masks_are_rejected() {
        assert!(record_ieee_flag("bad", 0).is_err());
        assert!(record_ieee_flag("bad", 0x10).is_err());
        assert!(record_ieee_flag("bad", 0x03).is_err());
    }
}
