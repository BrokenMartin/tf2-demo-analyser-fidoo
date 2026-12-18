//! Bit-identical replacements for the slow float functions the algorithms call every tick.
//!
//! `sin`, `cos` and `acos` come from the C runtime, so their last bit can't be reproduced by other
//! code. The inputs repeat a lot though: networked angles only have a few thousand values.

/// `diff.rem_euclid(360.0)`, without the C runtime's `fmodf` for |diff| < 360.
#[inline(always)]
pub fn wrap_360(diff: f32) -> f32 {
    if diff.abs() < 360.0 {
        if diff < 0.0 {
            diff + 360.0
        } else {
            diff
        }
    } else {
        diff.rem_euclid(360.0)
    }
}

/// `helpers::viewangle_delta`
#[inline(always)]
pub fn viewangle_delta(yaw: f32, pitch: f32, prev_yaw: f32, prev_pitch: f32, tick_delta: u32) -> (f32, f32) {
    let diff = wrap_360(yaw - prev_yaw);
    let yaw_delta = if diff > 180.0 { diff - 360.0 } else { diff };
    let pitch_delta = pitch - prev_pitch;
    if tick_delta <= 1 {
        (yaw_delta, pitch_delta)
    } else {
        (yaw_delta / tick_delta as f32, pitch_delta / tick_delta as f32)
    }
}

/// Remembers the results of a function of one f32 (direct mapped, exact).
#[derive(Clone)]
pub struct Memo<T> {
    entries: Box<[(u32, T)]>,
}

/// Bits of a NaN no input has; NaN inputs are never cached.
const EMPTY: u32 = u32::MAX;

impl<T: Copy + Default> Memo<T> {
    /// `size_log2`: 12 is plenty for networked angles.
    pub fn new(size_log2: u32) -> Self {
        Memo {
            entries: vec![(EMPTY, T::default()); 1 << size_log2].into_boxed_slice(),
        }
    }

    #[inline(always)]
    pub fn get(&mut self, input: f32, f: impl FnOnce(f32) -> T) -> T {
        let bits = input.to_bits();
        let index = (bits.wrapping_mul(0x9E37_79B1) >> (32 - self.entries.len().trailing_zeros())) as usize;
        let entry = &mut self.entries[index];
        if entry.0 != bits || bits == EMPTY {
            *entry = (bits, f(input));
        }
        entry.1
    }
}

/// Unit vectors of view angles, `helpers::angles_to_unit_vec` without the repeated trigonometry.
#[derive(Clone)]
pub struct UnitVectors {
    yaw: Memo<(f32, f32)>,
    pitch: Memo<(f32, f32)>,
}

impl Default for UnitVectors {
    fn default() -> Self {
        UnitVectors {
            yaw: Memo::new(12),
            pitch: Memo::new(12),
        }
    }
}

impl UnitVectors {
    #[inline]
    pub fn get(&mut self, yaw: f32, pitch: f32) -> (f32, f32, f32) {
        let sin_cos = |degrees: f32| {
            let radians = degrees.to_radians();
            (radians.sin(), radians.cos())
        };
        let (yaw_sin, yaw_cos) = self.yaw.get(yaw, sin_cos);
        let (pitch_sin, pitch_cos) = self.pitch.get(pitch, sin_cos);
        (pitch_cos * yaw_sin, pitch_sin, pitch_cos * yaw_cos)
    }
}

/// Compares the angle between two unit vectors with a fixed limit without calling `acos`.
///
/// `helpers::unit_vec_angle_delta(a, b) > limit` is the same as `gate.above(dot(a, b))`, and
/// `>= limit` the same as `gate.at_least(dot(a, b))`: the angle never grows when the dot product does.
#[derive(Clone, Copy, Debug)]
pub struct AngleGate {
    above: f32,
    at_least: f32,
}

impl AngleGate {
    pub fn new(limit_degrees: f32) -> Self {
        AngleGate {
            above: largest_dot(|angle| angle > limit_degrees),
            at_least: largest_dot(|angle| angle >= limit_degrees),
        }
    }

    #[inline(always)]
    pub fn above(&self, dot: f32) -> bool {
        dot.clamp(-1.0, 1.0) <= self.above
    }

    #[inline(always)]
    pub fn at_least(&self, dot: f32) -> bool {
        dot.clamp(-1.0, 1.0) <= self.at_least
    }
}

/// Dot product as `unit_vec_angle_delta` computes it, before its clamp.
#[inline(always)]
pub fn dot(a: (f32, f32, f32), b: (f32, f32, f32)) -> f32 {
    a.0 * b.0 + a.1 * b.1 + a.2 * b.2
}

/// The largest dot product in [-1, 1] whose angle satisfies `f`, or a value below -1 when none does.
fn largest_dot(f: impl Fn(f32) -> bool) -> f32 {
    let angle = |dot: f32| dot.acos().to_degrees();
    // Order-preserving integers for the floats of [-1, 1]
    let to_int = |x: f32| if x.is_sign_negative() { -((x.to_bits() & 0x7FFF_FFFF) as i64) } else { x.to_bits() as i64 };
    let to_float = |i: i64| if i < 0 { -f32::from_bits((-i) as u32) } else { f32::from_bits(i as u32) };
    let (mut low, mut high) = (to_int(-1.0), to_int(1.0));
    if f(angle(1.0)) {
        return 1.0;
    }
    if !f(angle(-1.0)) {
        return -2.0;
    }
    // f(low) holds, f(high) doesn't
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if f(angle(to_float(middle))) {
            low = middle;
        } else {
            high = middle;
        }
    }
    to_float(low)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::helpers::{angles_to_unit_vec, unit_vec_angle_delta};

    #[test]
    fn viewangle_deltas_are_identical() {
        let mut angles = vec![0.0f32, -0.0, 1e-40, -1e-40, 359.999_97, 360.0, -360.0, 719.5, -1000.25, f32::NAN, f32::INFINITY];
        angles.extend((0..1500).map(|i| i as f32 * 0.351_906_16 - 270.0));
        for &a in &angles {
            for &b in &angles {
                for ticks in [0, 1, 3] {
                    let expected = crate::util::helpers::viewangle_delta(a, b, b, a, ticks);
                    let actual = viewangle_delta(a, b, b, a, ticks);
                    let same = |x: f32, y: f32| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
                    assert!(same(expected.0, actual.0) && same(expected.1, actual.1), "{a} {b} {ticks}");
                }
            }
        }
    }

    #[test]
    fn unit_vectors_are_identical() {
        let mut cache = UnitVectors::default();
        for round in 0..2 {
            for i in 0..20_000 {
                let yaw = (i % 5000) as f32 * 0.351_906_16 - 180.0;
                let pitch = (i % 1777) as f32 * 0.1 - 89.0;
                let (a, b) = (cache.get(yaw, pitch), angles_to_unit_vec(yaw, pitch));
                assert_eq!((a.0.to_bits(), a.1.to_bits(), a.2.to_bits()), (b.0.to_bits(), b.1.to_bits(), b.2.to_bits()), "{round} {yaw} {pitch}");
            }
        }
    }

    #[test]
    fn angle_gates_match_acos() {
        for limit in [0.05f32, 0.5, 1.0, 2.0, 7.5, 10.0, 45.0, 90.0, 120.0, 179.9, 180.0] {
            let gate = AngleGate::new(limit);
            // All floats around the limit plus a sweep of the whole range
            let around = (limit.to_radians().cos()).to_bits();
            let near = (around.saturating_sub(20_000)..around + 20_000).map(f32::from_bits);
            let sweep = (0..200_000).map(|i| i as f32 / 100_000.0 - 1.0);
            for dot in near.chain(sweep) {
                let angle = dot.clamp(-1.0, 1.0).acos().to_degrees();
                assert_eq!(angle > limit, gate.above(dot), "{limit} {dot}");
                assert_eq!(angle >= limit, gate.at_least(dot), "{limit} {dot}");
            }
        }
        let a = angles_to_unit_vec(10.0, 5.0);
        let b = angles_to_unit_vec(14.0, 2.0);
        assert_eq!(unit_vec_angle_delta(a, b) > 4.9, AngleGate::new(4.9).above(dot(a, b)));
    }
}
