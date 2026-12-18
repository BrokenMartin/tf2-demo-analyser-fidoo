//! Little-endian bit reader over the raw demo bytes.
//!
//! Reads are never bounds checked one by one: a read past the end of the data returns zero bits, and
//! the decoders compare the position with the end of the message after every prop. That check failing
//! means the packet is malformed or truncated, see `driver::Driver::parse_packet`.

#[derive(Clone, Copy)]
pub struct Bits<'a> {
    data: &'a [u8],
    pub pos: usize,
}

impl<'a> Bits<'a> {
    #[inline]
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        Bits { data, pos }
    }

    #[inline]
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// At least 57 valid bits from the current position on, without advancing.
    #[inline(always)]
    pub fn peek(&self) -> u64 {
        let byte = self.pos >> 3;
        let raw = match self.data.get(byte..byte + 8) {
            // The slice is exactly 8 bytes long
            Some(bytes) => u64::from_le_bytes(bytes.try_into().unwrap_or_default()),
            None => self.peek_end(byte),
        };
        raw >> (self.pos & 7)
    }

    #[cold]
    #[inline(never)]
    fn peek_end(&self, byte: usize) -> u64 {
        let mut bytes = [0u8; 8];
        if let Some(rest) = self.data.get(byte..) {
            let len = rest.len().min(8);
            bytes[..len].copy_from_slice(&rest[..len]);
        }
        u64::from_le_bytes(bytes)
    }

    /// Reads up to 32 bits.
    #[inline(always)]
    pub fn read(&mut self, count: u32) -> u32 {
        debug_assert!(count <= 32);
        let value = (self.peek() & ((1u64 << count) - 1)) as u32;
        self.pos += count as usize;
        value
    }

    #[inline(always)]
    pub fn read_bool(&mut self) -> bool {
        let bit = self
            .data
            .get(self.pos >> 3)
            .is_some_and(|byte| (byte >> (self.pos & 7)) & 1 != 0);
        self.pos += 1;
        bit
    }

    #[inline(always)]
    pub fn skip(&mut self, count: usize) {
        self.pos += count;
    }

    /// `read_bit_var` of the demo format: 2 bits select a 4, 8, 12 or 32 bit value.
    #[inline(always)]
    pub fn read_bit_var(&mut self) -> u32 {
        const BITS: [u32; 4] = [4, 8, 12, 32];
        let raw = self.peek();
        let bits = BITS[(raw & 3) as usize];
        self.pos += 2 + bits as usize;
        ((raw >> 2) & ((1u64 << bits) - 1)) as u32
    }

    /// LEB128 style var int, at most 5 bytes (same wrapping as the original parser).
    #[inline]
    pub fn read_var_int(&mut self) -> u32 {
        let mut result = 0u32;
        for shift in (0..35u32).step_by(7) {
            let byte = self.read(8);
            result |= (byte & 0x7F).wrapping_shl(shift);
            if byte >> 7 == 0 {
                break;
            }
        }
        result
    }

    /// `len` bytes from a position that doesn't have to be byte aligned.
    pub fn read_bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.read(8) as u8).collect()
    }
}
