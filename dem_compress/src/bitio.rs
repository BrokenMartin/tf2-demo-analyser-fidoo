use anyhow::{bail, Result};

/// Fast little-endian bitstream reader operating on a byte slice.
pub struct FastBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_len: usize,
}

impl<'a> FastBitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            bit_len: data.len() * 8,
        }
    }

    #[inline]
    pub fn with_bit_len(data: &'a [u8], bit_len: usize) -> Self {
        Self {
            data,
            bit_pos: 0,
            bit_len: bit_len.min(data.len() * 8),
        }
    }

    #[inline(always)]
    pub fn pos(&self) -> usize {
        self.bit_pos
    }

    #[inline(always)]
    pub fn set_pos(&mut self, pos: usize) -> Result<()> {
        if pos > self.bit_len {
            bail!("bit reader seek out of bounds: {} > {}", pos, self.bit_len);
        }
        self.bit_pos = pos;
        Ok(())
    }

    #[inline(always)]
    pub fn bits_left(&self) -> usize {
        self.bit_len.saturating_sub(self.bit_pos)
    }

    #[inline(always)]
    pub fn skip_bits(&mut self, n: usize) -> Result<()> {
        if self.bit_pos + n > self.bit_len {
            bail!(
                "bit reader EOF skipping {} bits at {}/{}",
                n,
                self.bit_pos,
                self.bit_len
            );
        }
        self.bit_pos += n;
        Ok(())
    }

    /// Reads `n` bits (0 <= n <= 57) in LSB-first (little-endian) order.
    #[inline(always)]
    pub fn read_bits(&mut self, n: u8) -> Result<u64> {
        debug_assert!(n <= 57);
        if n == 0 {
            return Ok(0);
        }
        let p = self.bit_pos;
        let end = p + n as usize;
        if end > self.bit_len {
            bail!(
                "bit reader EOF reading {} bits at {}/{}",
                n,
                p,
                self.bit_len
            );
        }
        let byte_off = p >> 3;
        let bit_off = (p & 7) as u32;
        let mask = (1u64 << n) - 1;
        let val = if byte_off + 8 <= self.data.len() {
            let word = u64::from_le_bytes(self.data[byte_off..byte_off + 8].try_into().unwrap());
            (word >> bit_off) & mask
        } else {
            self.read_tail_word(byte_off, bit_off, mask)
        };
        self.bit_pos = end;
        Ok(val)
    }

    /// Reads `n` bits (0 <= n <= 64) in LSB-first order.
    #[inline]
    pub fn read_bits_u64(&mut self, n: u8) -> Result<u64> {
        if n <= 57 {
            self.read_bits(n)
        } else {
            let lo = self.read_bits(32)?;
            let hi = self.read_bits(n - 32)?;
            Ok(lo | (hi << 32))
        }
    }

    #[inline(never)]
    fn read_tail_word(&self, byte_off: usize, bit_off: u32, mask: u64) -> u64 {
        let mut word = 0u64;
        let avail = self.data.len() - byte_off;
        for i in 0..avail.min(8) {
            word |= (self.data[byte_off + i] as u64) << (i * 8);
        }
        (word >> bit_off) & mask
    }

    #[inline(always)]
    pub fn read_bit(&mut self) -> Result<bool> {
        Ok(self.read_bits(1)? != 0)
    }

    #[inline(always)]
    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bits(8)? as u8)
    }

    #[inline(always)]
    pub fn read_u16(&mut self) -> Result<u16> {
        Ok(self.read_bits(16)? as u16)
    }

    #[inline(always)]
    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(self.read_bits(32)? as u32)
    }

    /// Reads Source's `UBitVar` (2-bit selector + 4/8/12/32-bit payload).
    /// Returns `(value, raw_selector_ty)` so callers can check canonical encoding.
    #[inline(always)]
    pub fn read_bit_var_with_ty(&mut self) -> Result<(u32, u8)> {
        let ty = self.read_bits(2)? as u8;
        let bits = match ty {
            0 => 4,
            1 => 8,
            2 => 12,
            _ => 32,
        };
        let val = self.read_bits(bits)? as u32;
        Ok((val, ty))
    }

    #[inline(always)]
    pub fn read_bit_var(&mut self) -> Result<u32> {
        Ok(self.read_bit_var_with_ty()?.0)
    }

    /// Reads Source's 7-bit LEB128 varint (max 5 bytes). Returns `(value, byte_count)`.
    #[inline]
    pub fn read_varint32_with_len(&mut self) -> Result<(u32, u8)> {
        let mut result: u32 = 0;
        for i in 0..5u8 {
            let byte = self.read_u8()?;
            result |= ((byte & 0x7F) as u32) << (i * 7);
            if (byte & 0x80) == 0 {
                return Ok((result, i + 1));
            }
        }
        Ok((result, 5))
    }

    /// Reads null-terminated byte string (exact bytes without UTF-8 validation).
    #[inline]
    pub fn read_cstr_bytes(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        loop {
            let b = self.read_u8()?;
            if b == 0 {
                break;
            }
            out.push(b);
        }
        Ok(out)
    }

    /// Copies `nbits` from current position into `dst` (byte-aligned, zero-padded in last byte).
    pub fn read_raw_bits_to_bytes(&mut self, nbits: usize, dst: &mut Vec<u8>) -> Result<()> {
        let mut rem = nbits;
        while rem >= 32 {
            let v = self.read_u32()?;
            dst.extend_from_slice(&v.to_le_bytes());
            rem -= 32;
        }
        while rem >= 8 {
            dst.push(self.read_u8()?);
            rem -= 8;
        }
        if rem > 0 {
            dst.push(self.read_bits(rem as u8)? as u8);
        }
        Ok(())
    }
}

/// Fast little-endian bitstream writer with a 64-bit shift accumulator.
pub struct FastBitWriter {
    pub buf: Vec<u8>,
    accum: u64,
    nbits: u32,
}

impl FastBitWriter {
    #[inline]
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            accum: 0,
            nbits: 0,
        }
    }

    #[inline]
    pub fn new() -> Self {
        Self::with_capacity(1024)
    }

    #[inline(always)]
    pub fn bit_len(&self) -> usize {
        self.buf.len() * 8 + self.nbits as usize
    }

    /// Writes the low `n` bits of `val` (0 <= n <= 64) in LSB-first order.
    #[inline(always)]
    pub fn write_bits(&mut self, val: u64, n: u8) {
        if n == 0 {
            return;
        }
        let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        let v = val & mask;
        let nb = self.nbits;
        self.accum |= v << nb;
        let total = nb + n as u32;
        if total >= 64 {
            self.buf.extend_from_slice(&self.accum.to_le_bytes());
            self.accum = if nb == 0 { 0 } else { v >> (64 - nb) };
            self.nbits = total - 64;
        } else {
            self.nbits = total;
        }
    }

    /// Writes an already-masked `u64` value of `n` bits (1 <= n <= 63).
    #[inline(always)]
    pub fn write_bits_masked(&mut self, v: u64, n: u8) {
        let nb = self.nbits;
        self.accum |= v << nb;
        let total = nb + n as u32;
        if total >= 64 {
            self.buf.extend_from_slice(&self.accum.to_le_bytes());
            self.accum = if nb == 0 { 0 } else { v >> (64 - nb) };
            self.nbits = total - 64;
        } else {
            self.nbits = total;
        }
    }

    #[inline(always)]
    pub fn write_bit(&mut self, b: bool) {
        self.write_bits_masked(b as u64, 1);
    }

    #[inline(always)]
    pub fn write_u8(&mut self, v: u8) {
        self.write_bits_masked(v as u64, 8);
    }

    #[inline(always)]
    pub fn write_u16(&mut self, v: u16) {
        self.write_bits_masked(v as u64, 16);
    }

    #[inline(always)]
    pub fn write_u32(&mut self, v: u32) {
        self.write_bits_masked(v as u64, 32);
    }

    #[inline(always)]
    pub fn write_bit_var(&mut self, val: u32) {
        let (code, total_bits) = encode_bit_var(val);
        self.write_bits_masked(code, total_bits);
    }

    #[inline]
    pub fn write_varint32(&mut self, mut val: u32) {
        while val > 0x7F {
            self.write_u8((val as u8 & 0x7F) | 0x80);
            val >>= 7;
        }
        self.write_u8(val as u8);
    }

    #[inline]
    pub fn write_cstr_bytes(&mut self, bytes: &[u8]) {
        self.write_aligned_bytes(bytes);
        self.write_u8(0);
    }

    #[inline]
    pub fn write_aligned_bytes(&mut self, bytes: &[u8]) {
        if self.nbits == 0 {
            self.buf.extend_from_slice(bytes);
            return;
        }
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            self.write_bits(w, 64);
            i += 8;
        }
        while i < bytes.len() {
            self.write_u8(bytes[i]);
            i += 1;
        }
    }

    pub fn write_raw_bits_from_bytes(&mut self, bytes: &[u8], nbits: usize) {
        let full_bytes = nbits >> 3;
        if full_bytes > 0 {
            self.write_aligned_bytes(&bytes[..full_bytes]);
        }
        let rem = (nbits & 7) as u8;
        if rem > 0 {
            self.write_bits(bytes[full_bytes] as u64, rem);
        }
    }

    /// Patches `n` bits (n <= 57) at an earlier `bit_pos` in the stream.
    #[inline]
    pub fn patch_bits(&mut self, bit_pos: usize, val: u64, n: u8) {
        if n == 0 {
            return;
        }
        let mask = (1u64 << n) - 1;
        let v = val & mask;
        let flushed_bits = self.buf.len() * 8;
        if bit_pos >= flushed_bits {
            let rel = bit_pos - flushed_bits;
            self.accum = (self.accum & !(mask << rel)) | (v << rel);
            return;
        }
        // Some or all bits reside in self.buf
        for i in 0..n as usize {
            let bp = bit_pos + i;
            let bit = ((v >> i) & 1) as u8;
            if bp < flushed_bits {
                let byte_idx = bp >> 3;
                let bit_idx = bp & 7;
                self.buf[byte_idx] = (self.buf[byte_idx] & !(1 << bit_idx)) | (bit << bit_idx);
            } else {
                let rel = bp - flushed_bits;
                self.accum = (self.accum & !(1u64 << rel)) | ((bit as u64) << rel);
            }
        }
    }

    /// Pads to the next byte boundary with zero bits and returns the finished buffer.
    #[inline]
    pub fn flush_byte_aligned(&mut self) {
        if self.nbits > 0 {
            let bytes = ((self.nbits + 7) >> 3) as usize;
            self.buf
                .extend_from_slice(&self.accum.to_le_bytes()[..bytes]);
            self.accum = 0;
            self.nbits = 0;
        }
    }

    #[inline]
    pub fn finish(mut self) -> Vec<u8> {
        self.flush_byte_aligned();
        self.buf
    }

    #[inline]
    pub fn finish_slice(&mut self) -> &[u8] {
        self.flush_byte_aligned();
        &self.buf
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
        self.accum = 0;
        self.nbits = 0;
    }
}

/// Zero-allocation little-endian bitstream writer writing directly into a pre-sized `&mut [u8]`.
pub struct SliceBitWriter<'a> {
    pub buf: &'a mut [u8],
    pub byte_pos: usize,
    accum: u64,
    nbits: u32,
}

impl<'a> SliceBitWriter<'a> {
    #[inline]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            byte_pos: 0,
            accum: 0,
            nbits: 0,
        }
    }

    #[inline(always)]
    pub fn remaining_bytes(&self) -> usize {
        self.buf.len().saturating_sub(self.byte_pos)
    }

    #[inline(always)]
    pub fn align_accum_to_7(&mut self) {
        let adv = (self.nbits >> 3) as usize;
        if adv > 0 && self.byte_pos + adv <= self.buf.len() {
            let le = self.accum.to_le_bytes();
            self.buf[self.byte_pos..self.byte_pos + adv].copy_from_slice(&le[..adv]);
            self.byte_pos += adv;
            self.accum >>= (adv as u32) * 8;
            self.nbits &= 7;
        }
    }

    #[inline(always)]
    pub fn into_raw_parts_le7(&mut self) -> (*mut u8, u64, u32) {
        self.align_accum_to_7();
        let ptr = unsafe { self.buf.as_mut_ptr().add(self.byte_pos) };
        (ptr, self.accum, self.nbits)
    }

    #[inline(always)]
    pub fn into_raw_parts(&mut self) -> (*mut u8, u64, u32) {
        let ptr = unsafe { self.buf.as_mut_ptr().add(self.byte_pos) };
        (ptr, self.accum, self.nbits)
    }

    #[inline(always)]
    pub fn update_from_raw_parts(&mut self, ptr: *mut u8, accum: u64, nbits: u32) {
        self.byte_pos = unsafe { ptr.offset_from(self.buf.as_ptr()) as usize };
        self.accum = accum;
        self.nbits = nbits;
    }

    #[inline(always)]
    pub fn bit_len(&self) -> usize {
        self.byte_pos * 8 + self.nbits as usize
    }

    #[inline(always)]
    pub fn write_bits_masked(&mut self, v: u64, n: u8) {
        debug_assert!(n <= 64);
        if self.byte_pos + 8 <= self.buf.len() {
            let nb = self.nbits;
            let acc = self.accum | (v << nb);
            let total = nb + n as u32;
            if total >= 64 {
                unsafe {
                    (self.buf.as_mut_ptr().add(self.byte_pos) as *mut u64)
                        .write_unaligned(acc.to_le());
                }
                self.byte_pos += 8;
                self.accum = if nb == 0 { 0 } else { v >> (64 - nb) };
                self.nbits = total - 64;
            } else {
                self.accum = acc;
                self.nbits = total;
            }
        } else {
            self.write_bits_slow(v, n);
        }
    }

    #[cold]
    #[inline(never)]
    fn write_bits_slow(&mut self, v: u64, n: u8) {
        while self.nbits >= 8 && self.byte_pos < self.buf.len() {
            self.buf[self.byte_pos] = self.accum as u8;
            self.byte_pos += 1;
            self.accum >>= 8;
            self.nbits -= 8;
        }
        if self.byte_pos >= self.buf.len() {
            self.nbits = self.nbits.saturating_add(n as u32);
            return;
        }
        if n > 56 {
            self.write_bits_slow(v & 0xFFFF_FFFF, 32);
            self.write_bits_slow(v >> 32, n - 32);
            return;
        }
        let mut acc = self.accum | (v << self.nbits);
        let mut tot = self.nbits + n as u32;
        while tot >= 8 && self.byte_pos < self.buf.len() {
            self.buf[self.byte_pos] = acc as u8;
            self.byte_pos += 1;
            acc >>= 8;
            tot -= 8;
        }
        self.accum = acc;
        self.nbits = tot;
    }

    #[inline(always)]
    pub fn write_bits(&mut self, val: u64, n: u8) {
        if n == 0 {
            return;
        }
        let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.write_bits_masked(val & mask, n);
    }

    #[inline(always)]
    pub fn write_bit(&mut self, b: bool) {
        self.write_bits_masked(b as u64, 1);
    }

    #[inline(always)]
    pub fn write_u8(&mut self, v: u8) {
        self.write_bits_masked(v as u64, 8);
    }

    #[inline(always)]
    pub fn write_u16(&mut self, v: u16) {
        self.write_bits_masked(v as u64, 16);
    }

    #[inline(always)]
    pub fn write_u32(&mut self, v: u32) {
        self.write_bits_masked(v as u64, 32);
    }

    #[inline(always)]
    pub fn write_bit_var(&mut self, val: u32) {
        let (code, total_bits) = encode_bit_var(val);
        self.write_bits_masked(code, total_bits);
    }

    #[inline]
    pub fn write_varint32(&mut self, mut val: u32) {
        while val > 0x7F {
            self.write_u8((val as u8 & 0x7F) | 0x80);
            val >>= 7;
        }
        self.write_u8(val as u8);
    }

    #[inline]
    pub fn write_aligned_bytes(&mut self, bytes: &[u8]) {
        if self.nbits >= 8 {
            self.align_accum_to_7();
        }
        if self.nbits == 0 && self.byte_pos + bytes.len() <= self.buf.len() {
            self.buf[self.byte_pos..self.byte_pos + bytes.len()].copy_from_slice(bytes);
            self.byte_pos += bytes.len();
            return;
        }
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            self.write_bits_masked(w, 64);
            i += 8;
        }
        while i < bytes.len() {
            self.write_u8(bytes[i]);
            i += 1;
        }
    }

    #[inline]
    pub fn write_raw_bits_from_bytes(&mut self, bytes: &[u8], nbits: usize) {
        let full_bytes = nbits >> 3;
        if full_bytes > 0 {
            self.write_aligned_bytes(&bytes[..full_bytes]);
        }
        let rem = (nbits & 7) as u8;
        if rem > 0 {
            self.write_bits(bytes[full_bytes] as u64, rem);
        }
    }

    #[inline]
    pub fn patch_bits(&mut self, bit_pos: usize, val: u64, n: u8) {
        if n == 0 {
            return;
        }
        let mask = (1u64 << n) - 1;
        let v = val & mask;
        let flushed_bits = self.byte_pos * 8;
        if bit_pos >= flushed_bits {
            let rel = bit_pos - flushed_bits;
            self.accum = (self.accum & !(mask << rel)) | (v << rel);
            return;
        }
        if bit_pos + (n as usize) <= flushed_bits {
            let byte_idx = bit_pos >> 3;
            let bit_off = (bit_pos & 7) as u32;
            if byte_idx + 8 <= self.buf.len() && bit_off + (n as u32) <= 64 {
                unsafe {
                    let p = self.buf.as_mut_ptr().add(byte_idx) as *mut u64;
                    let mut w = u64::from_le(p.read_unaligned());
                    w = (w & !(mask << bit_off)) | (v << bit_off);
                    p.write_unaligned(w.to_le());
                }
                return;
            }
        }
        for i in 0..n as usize {
            let bp = bit_pos + i;
            let bit = ((v >> i) & 1) as u8;
            if bp < flushed_bits {
                let byte_idx = bp >> 3;
                let bit_idx = bp & 7;
                self.buf[byte_idx] = (self.buf[byte_idx] & !(1 << bit_idx)) | (bit << bit_idx);
            } else {
                let rel = bp - flushed_bits;
                self.accum = (self.accum & !(1u64 << rel)) | ((bit as u64) << rel);
            }
        }
    }

    #[inline]
    pub fn finish_len(mut self) -> Result<usize> {
        if self.nbits > 0 {
            let bytes = ((self.nbits + 7) >> 3) as usize;
            if self.byte_pos + bytes > self.buf.len() {
                bail!("SliceBitWriter overflow");
            }
            let le = self.accum.to_le_bytes();
            self.buf[self.byte_pos..self.byte_pos + bytes].copy_from_slice(&le[..bytes]);
            self.byte_pos += bytes;
        }
        Ok(self.byte_pos)
    }
}

impl Default for FastBitWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Pre-computes `(packed_bits, total_bit_width)` for Source's `UBitVar`.
#[inline(always)]
pub const fn encode_bit_var(val: u32) -> (u64, u8) {
    if val < 16 {
        ((val as u64) << 2, 6)
    } else if val < 256 {
        (1 | ((val as u64) << 2), 10)
    } else if val < 4096 {
        (2 | ((val as u64) << 2), 14)
    } else {
        (3 | ((val as u64) << 2), 34)
    }
}

#[inline(always)]
pub const fn minimal_bit_var_ty(val: u32) -> u8 {
    if val < 16 {
        0
    } else if val < 256 {
        1
    } else if val < 4096 {
        2
    } else {
        3
    }
}

#[inline(always)]
pub const fn minimal_varint32_len(val: u32) -> u8 {
    if val < (1 << 7) {
        1
    } else if val < (1 << 14) {
        2
    } else if val < (1 << 21) {
        3
    } else if val < (1 << 28) {
        4
    } else {
        5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_arbitrary_bits() {
        let mut w = FastBitWriter::new();
        let cases: Vec<(u64, u8)> = vec![
            (1, 1),
            (0, 1),
            (0b10110, 5),
            (0x1234, 13),
            (0xDEAD_BEEF, 32),
            (0x1_ABCD_EF01_2345, 52),
            (0xFFFF_FFFF_FFFF_FFFF, 64),
            (0x0123_4567_89AB_CDEF, 64),
            (7, 3),
            (42, 6),
        ];
        for &(v, n) in &cases {
            w.write_bits(v, n);
        }
        let patch_pos = w.bit_len();
        w.write_bits(0, 20);
        w.write_bits(0xABC, 12);
        w.patch_bits(patch_pos, 0x54321, 20);
        let buf = w.finish();

        let mut r = FastBitReader::new(&buf);
        for &(v, n) in &cases {
            let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            assert_eq!(r.read_bits_u64(n).unwrap(), v & mask, "bits={n}");
        }
        assert_eq!(r.read_bits(20).unwrap(), 0x54321);
        assert_eq!(r.read_bits(12).unwrap(), 0xABC);
    }

    #[test]
    fn roundtrip_bit_var_all_boundaries() {
        let vals = [0, 1, 15, 16, 17, 255, 256, 257, 4095, 4096, 4097, u32::MAX];
        let mut w = FastBitWriter::new();
        for &v in &vals {
            w.write_bit_var(v);
        }
        let buf = w.finish();
        let mut r = FastBitReader::new(&buf);
        for &v in &vals {
            let (got, ty) = r.read_bit_var_with_ty().unwrap();
            assert_eq!(got, v);
            assert_eq!(ty, minimal_bit_var_ty(v));
        }
    }

    #[test]
    fn slice_bit_writer_roundtrip_and_tail() {
        let mut expected_w = FastBitWriter::new();
        let cases: Vec<(u64, u8)> = vec![
            (1, 1),
            (0x1F, 5),
            (0x1234_5678, 32),
            (0xDEAD_BEEF_CAFE_BABE, 64),
            (0x7FF, 11),
            (0x3FFF, 14),
            (0x123_4567_89AB_CDEF, 57),
            (0x1_FFFF, 17),
            (0x2A, 6),
        ];
        for &(v, n) in &cases {
            expected_w.write_bits(v, n);
        }
        let patch_pos = expected_w.bit_len();
        expected_w.write_bits(0, 20);
        expected_w.write_bits(0xDEAD, 16);
        expected_w.write_bits(3, 3);
        expected_w.patch_bits(patch_pos, 0x98765, 20);
        let expected = expected_w.finish();

        // Exact buffer length exercises write_bits_slow near the end of slice
        let mut out = vec![0u8; expected.len()];
        let mut sw = SliceBitWriter::new(&mut out);
        for &(v, n) in &cases {
            sw.write_bits(v, n);
        }
        let sw_patch = sw.bit_len();
        sw.write_bits(0, 20);
        sw.write_bits(0xDEAD, 16);
        sw.write_bits(3, 3);
        sw.patch_bits(sw_patch, 0x98765, 20);
        let written = sw.finish_len().unwrap();
        assert_eq!(written, expected.len());
        assert_eq!(out, expected);
    }

    #[test]
    fn slice_bit_writer_64bit_and_cross_patch() {
        let mut fw = FastBitWriter::new();
        fw.write_bits(0b101, 3);
        let p0 = fw.bit_len();
        fw.write_bits(0, 20);
        fw.write_bits(0xDEAD_BEEF_CAFE_BABE, 64);
        fw.write_bits(0x1234_5678_9ABC, 48);
        let p1 = fw.bit_len();
        fw.write_bits(0, 20);
        fw.write_bits(0x7F, 7);
        fw.patch_bits(p0, 0xABCDE, 20);
        fw.patch_bits(p1, 0x13579, 20);
        let expected = fw.finish();

        let mut out = vec![0u8; expected.len()];
        let mut sw = SliceBitWriter::new(&mut out);
        sw.write_bits(0b101, 3);
        let sp0 = sw.bit_len();
        sw.write_bits(0, 20);
        sw.write_bits_masked(0xDEAD_BEEF_CAFE_BABE, 64);
        sw.write_bits(0x1234_5678_9ABC, 48);
        let sp1 = sw.bit_len();
        sw.write_bits(0, 20);
        sw.write_bits(0x7F, 7);
        sw.patch_bits(sp0, 0xABCDE, 20);
        sw.patch_bits(sp1, 0x13579, 20);
        let written = sw.finish_len().unwrap();
        assert_eq!(written, expected.len());
        assert_eq!(out, expected);
    }
}
