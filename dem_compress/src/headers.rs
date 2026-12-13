use anyhow::{bail, Result};

use crate::bitio::{FastBitReader, SliceBitWriter};

#[inline(always)]
pub fn float_to_ordered_u32(u: u32) -> u32 {
    if (u as i32) < 0 {
        !u
    } else {
        u ^ 0x8000_0000
    }
}

#[inline(always)]
pub fn ordered_u32_to_float(o: u32) -> u32 {
    if (o as i32) < 0 {
        o ^ 0x8000_0000
    } else {
        !o
    }
}

#[inline(always)]
pub fn write_uvarint32(buf: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        buf.push((v as u8 & 0x7F) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

#[inline(always)]
pub fn read_uvarint32(data: &[u8], pos: &mut usize) -> Result<u32> {
    let p = *pos;
    if p >= data.len() {
        bail!("varint EOF");
    }
    let b0 = data[p];
    if b0 < 0x80 {
        *pos = p + 1;
        return Ok(b0 as u32);
    }
    let mut res = (b0 & 0x7F) as u32;
    let mut i = 1usize;
    loop {
        if p + i >= data.len() || i >= 5 {
            bail!("truncated/invalid varint");
        }
        let b = data[p + i];
        res |= ((b & 0x7F) as u32) << (i * 7);
        i += 1;
        if b < 0x80 {
            *pos = p + i;
            return Ok(res);
        }
    }
}

#[inline(always)]
pub fn write_svarint32(buf: &mut Vec<u8>, v: i32) {
    let zz = ((v << 1) ^ (v >> 31)) as u32;
    write_uvarint32(buf, zz);
}

#[inline(always)]
pub fn read_svarint32(data: &[u8], pos: &mut usize) -> Result<i32> {
    let zz = read_uvarint32(data, pos)?;
    Ok(((zz >> 1) as i32) ^ -((zz & 1) as i32))
}

#[inline(always)]
pub fn write_u32_bytes(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline(always)]
pub fn read_u32_bytes(data: &[u8], pos: &mut usize) -> Result<u32> {
    let p = *pos;
    if p + 4 > data.len() {
        bail!("u32 EOF");
    }
    *pos = p + 4;
    Ok(u32::from_le_bytes(data[p..p + 4].try_into().unwrap()))
}

#[inline(always)]
pub fn write_i32_bytes(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline(always)]
pub fn read_i32_bytes(data: &[u8], pos: &mut usize) -> Result<i32> {
    let p = *pos;
    if p + 4 > data.len() {
        bail!("i32 EOF");
    }
    *pos = p + 4;
    Ok(i32::from_le_bytes(data[p..p + 4].try_into().unwrap()))
}

/// Encoded streams for `cmd 2` (Message) frame headers.
#[derive(Default)]
pub struct Cmd2HeaderStreams {
    pub count: u32,
    pub mask: Vec<u8>,
    pub tick_d: Vec<u8>,
    pub flags_slot: Vec<u8>,
    pub seq_d: Vec<u8>,
    pub view_d: Vec<u8>,
}

pub struct Cmd2HeaderEncoder {
    prev_tick: i32,
    prev_slot: u8,
    prev_flags: u32,
    prev_seq_in: u32,
    prev_seq_out: u32,
    prev_v0_ord: [u32; 9],
    prev_v1_ord: [u32; 9],
    pub streams: Cmd2HeaderStreams,
}

impl Cmd2HeaderEncoder {
    pub fn new() -> Self {
        Self {
            prev_tick: 0,
            prev_slot: 0,
            prev_flags: 0,
            prev_seq_in: 0,
            prev_seq_out: 0,
            prev_v0_ord: [0x8000_0000; 9],
            prev_v1_ord: [0x8000_0000; 9],
            streams: Cmd2HeaderStreams::default(),
        }
    }

    /// `hdr` starts right after `cmd == 2` byte, length = `4 + slot_bytes + 88`.
    #[inline]
    pub fn push(&mut self, hdr: &[u8], has_slot: bool) {
        let tick = i32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let (slot, off) = if has_slot { (hdr[4], 5) } else { (0u8, 4) };
        let flags = u32::from_le_bytes(hdr[off..off + 4].try_into().unwrap());

        let mut v0_raw = [0u32; 9];
        let mut v1_raw = [0u32; 9];
        for i in 0..9 {
            let p = off + 4 + i * 4;
            v0_raw[i] = u32::from_le_bytes(hdr[p..p + 4].try_into().unwrap());
        }
        for i in 0..9 {
            let p = off + 40 + i * 4;
            v1_raw[i] = u32::from_le_bytes(hdr[p..p + 4].try_into().unwrap());
        }
        let seq_in = u32::from_le_bytes(hdr[off + 76..off + 80].try_into().unwrap());
        let seq_out = u32::from_le_bytes(hdr[off + 80..off + 84].try_into().unwrap());

        let mut m = 0u8;

        // bit 0: tick == prev_tick + 1
        let dt = tick.wrapping_sub(self.prev_tick);
        if dt == 1 {
            m |= 1;
        } else {
            write_svarint32(&mut self.streams.tick_d, dt);
        }
        self.prev_tick = tick;

        // bit 1: flags == prev_flags && slot == prev_slot
        if flags == self.prev_flags && slot == self.prev_slot {
            m |= 2;
        } else {
            if has_slot {
                self.streams.flags_slot.push(slot);
            }
            write_u32_bytes(&mut self.streams.flags_slot, flags);
            self.prev_slot = slot;
            self.prev_flags = flags;
        }

        // bits 2..3: seq_in / seq_out
        let din = seq_in.wrapping_sub(self.prev_seq_in) as i32;
        let dout = seq_out.wrapping_sub(self.prev_seq_out) as i32;
        if din == 0 && dout == 0 {
            // 00
        } else if din == 1 && dout == 1 {
            m |= 1 << 2;
        } else if din == dout && (-128..=127).contains(&din) {
            m |= 2 << 2;
            self.streams.seq_d.push(din as i8 as u8);
        } else {
            m |= 3 << 2;
            write_svarint32(&mut self.streams.seq_d, din);
            write_svarint32(&mut self.streams.seq_d, dout);
        }
        self.prev_seq_in = seq_in;
        self.prev_seq_out = seq_out;

        // view0: bit 4 = unchanged, bit 5 = local_angles == angles
        let mut v0_ord = [0u32; 9];
        for i in 0..9 {
            v0_ord[i] = float_to_ordered_u32(v0_raw[i]);
        }
        if v0_ord == self.prev_v0_ord {
            m |= 1 << 4;
        } else {
            let la_eq_a = v0_raw[6] == v0_raw[3] && v0_raw[7] == v0_raw[4] && v0_raw[8] == v0_raw[5];
            let n_write = if la_eq_a {
                m |= 1 << 5;
                6
            } else {
                9
            };
            for i in 0..n_write {
                let d = v0_ord[i].wrapping_sub(self.prev_v0_ord[i]) as i32;
                write_svarint32(&mut self.streams.view_d, d);
            }
            self.prev_v0_ord = v0_ord;
        }

        // view1: bits 6..7: 0=all zeros, 1=equals v0, 2=unchanged from prev_v1, 3=explicit
        let v1_zero = v1_raw == [0u32; 9];
        if v1_zero {
            // mode 0
            self.prev_v1_ord = [0x8000_0000; 9];
        } else if v1_raw == v0_raw {
            m |= 1 << 6;
            self.prev_v1_ord = v0_ord;
        } else {
            let mut v1_ord = [0u32; 9];
            for i in 0..9 {
                v1_ord[i] = float_to_ordered_u32(v1_raw[i]);
            }
            if v1_ord == self.prev_v1_ord {
                m |= 2 << 6;
            } else {
                m |= 3 << 6;
                for i in 0..9 {
                    let d = v1_ord[i].wrapping_sub(self.prev_v1_ord[i]) as i32;
                    write_svarint32(&mut self.streams.view_d, d);
                }
                self.prev_v1_ord = v1_ord;
            }
        }

        self.streams.mask.push(m);
        self.streams.count += 1;
    }
}

pub struct Cmd2HeaderDecoder<'a> {
    mask: &'a [u8],
    tick_d: &'a [u8],
    flags_slot: &'a [u8],
    seq_d: &'a [u8],
    view_d: &'a [u8],
    idx: usize,
    tick_pos: usize,
    fs_pos: usize,
    seq_pos: usize,
    view_pos: usize,
    prev_tick: i32,
    prev_slot: u8,
    prev_flags: u32,
    prev_seq_in: u32,
    prev_seq_out: u32,
    prev_v0_ord: [u32; 9],
    prev_v0_raw: [u32; 9],
    prev_v1_ord: [u32; 9],
    prev_v1_raw: [u32; 9],
}

impl<'a> Cmd2HeaderDecoder<'a> {
    pub fn new(
        mask: &'a [u8],
        tick_d: &'a [u8],
        flags_slot: &'a [u8],
        seq_d: &'a [u8],
        view_d: &'a [u8],
    ) -> Self {
        Self {
            mask,
            tick_d,
            flags_slot,
            seq_d,
            view_d,
            idx: 0,
            tick_pos: 0,
            fs_pos: 0,
            seq_pos: 0,
            view_pos: 0,
            prev_tick: 0,
            prev_slot: 0,
            prev_flags: 0,
            prev_seq_in: 0,
            prev_seq_out: 0,
            prev_v0_ord: [0x8000_0000; 9],
            prev_v0_raw: [0u32; 9],
            prev_v1_ord: [0x8000_0000; 9],
            prev_v1_raw: [0u32; 9],
        }
    }

    /// Writes `cmd == 2` header directly into `out[..]` and returns byte length (`93 + slot`).
    #[inline]
    pub fn decode_next_into(&mut self, out: &mut [u8], has_slot: bool, payload_len: i32) -> Result<usize> {
        let hdr_len = if has_slot { 94usize } else { 93usize };
        if out.len() < hdr_len {
            bail!("cmd2 out slice EOF");
        }
        if self.idx >= self.mask.len() {
            bail!("cmd2 mask EOF");
        }
        let m = self.mask[self.idx];
        self.idx += 1;

        let tick = if (m & 1) != 0 {
            self.prev_tick.wrapping_add(1)
        } else {
            let dt = read_svarint32(self.tick_d, &mut self.tick_pos)?;
            self.prev_tick.wrapping_add(dt)
        };
        self.prev_tick = tick;

        if (m & 2) == 0 {
            if has_slot {
                if self.fs_pos >= self.flags_slot.len() {
                    bail!("flags_slot EOF");
                }
                self.prev_slot = self.flags_slot[self.fs_pos];
                self.fs_pos += 1;
            }
            self.prev_flags = read_u32_bytes(self.flags_slot, &mut self.fs_pos)?;
        }

        match (m >> 2) & 3 {
            0 => {}
            1 => {
                self.prev_seq_in = self.prev_seq_in.wrapping_add(1);
                self.prev_seq_out = self.prev_seq_out.wrapping_add(1);
            }
            2 => {
                if self.seq_pos >= self.seq_d.len() {
                    bail!("seq_d EOF");
                }
                let d = self.seq_d[self.seq_pos] as i8 as i32;
                self.seq_pos += 1;
                self.prev_seq_in = self.prev_seq_in.wrapping_add(d as u32);
                self.prev_seq_out = self.prev_seq_out.wrapping_add(d as u32);
            }
            _ => {
                let din = read_svarint32(self.seq_d, &mut self.seq_pos)?;
                let dout = read_svarint32(self.seq_d, &mut self.seq_pos)?;
                self.prev_seq_in = self.prev_seq_in.wrapping_add(din as u32);
                self.prev_seq_out = self.prev_seq_out.wrapping_add(dout as u32);
            }
        }

        if (m & (1 << 4)) == 0 {
            let la_eq_a = (m & (1 << 5)) != 0;
            let n_read = if la_eq_a { 6 } else { 9 };
            for i in 0..n_read {
                let d = read_svarint32(self.view_d, &mut self.view_pos)?;
                let ord = self.prev_v0_ord[i].wrapping_add(d as u32);
                self.prev_v0_ord[i] = ord;
                self.prev_v0_raw[i] = ordered_u32_to_float(ord);
            }
            if la_eq_a {
                for i in 6..9 {
                    self.prev_v0_raw[i] = self.prev_v0_raw[i - 3];
                    self.prev_v0_ord[i] = self.prev_v0_ord[i - 3];
                }
            }
        }

        match (m >> 6) & 3 {
            0 => {
                self.prev_v1_raw = [0u32; 9];
                self.prev_v1_ord = [0x8000_0000; 9];
            }
            1 => {
                self.prev_v1_raw = self.prev_v0_raw;
                self.prev_v1_ord = self.prev_v0_ord;
            }
            2 => {}
            _ => {
                for i in 0..9 {
                    let d = read_svarint32(self.view_d, &mut self.view_pos)?;
                    let ord = self.prev_v1_ord[i].wrapping_add(d as u32);
                    self.prev_v1_ord[i] = ord;
                    self.prev_v1_raw[i] = ordered_u32_to_float(ord);
                }
            }
        }

        out[0] = 2;
        out[1..5].copy_from_slice(&tick.to_le_bytes());
        let mut off = 5usize;
        if has_slot {
            out[5] = self.prev_slot;
            off = 6;
        }
        out[off..off + 4].copy_from_slice(&self.prev_flags.to_le_bytes());
        off += 4;
        for &w in &self.prev_v0_raw {
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
            off += 4;
        }
        for &w in &self.prev_v1_raw {
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
            off += 4;
        }
        out[off..off + 4].copy_from_slice(&self.prev_seq_in.to_le_bytes());
        out[off + 4..off + 8].copy_from_slice(&self.prev_seq_out.to_le_bytes());
        out[off + 8..off + 12].copy_from_slice(&payload_len.to_le_bytes());
        Ok(hdr_len)
    }

    /// Writes `cmd == 2` header up through `seq_out` (caller writes `payload_len` and payload).
    #[inline]
    pub fn decode_next(&mut self, out: &mut Vec<u8>, has_slot: bool, payload_len: i32) -> Result<()> {
        let hdr_len = if has_slot { 94usize } else { 93usize };
        let old = out.len();
        out.resize(old + hdr_len, 0);
        self.decode_next_into(&mut out[old..], has_slot, payload_len)?;
        Ok(())
    }
}

/// Parsed UserCmd raw bit representation for exact byte-identical reconstruction.
#[derive(Default)]
pub struct Cmd5Streams {
    pub flags_lo: Vec<u8>,   // bits 0..8: mode/tick/seq/presence flags
    pub presence: Vec<u8>,   // 2 bytes LE when presence changed (mode != raw)
    pub tick_seq: Vec<u8>,   // tick_d / seq_d / slot
    pub vals: Vec<u8>,       // varint/raw changing fields
    pub tail_byte: Vec<u8>,  // (1 << tail_bits) | tail_val
    pub raw_fallback: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct UserCmdState {
    tick: i32,
    slot: u8,
    seq_out: u32,
    presence: u16, // bits 0..=11 for 12 fields + bit 12 for weapon subtype
    cmd_num: u32,
    tick_count: u32,
    angles: [u32; 3],
    move_: [u32; 3],
    buttons: u32,
    impulse: u8,
    wep_sel: u16,
    wep_sub: u8,
    mdx: i16,
    mdy: i16,
}

impl Default for UserCmdState {
    fn default() -> Self {
        Self {
            tick: 0,
            slot: 0,
            seq_out: 0,
            presence: 0,
            cmd_num: 0,
            tick_count: 0,
            angles: [0; 3],
            move_: [0; 3],
            buttons: 0,
            impulse: 0,
            wep_sel: 0,
            wep_sub: 0,
            mdx: 0,
            mdy: 0,
        }
    }
}

pub struct Cmd5Encoder {
    prev: UserCmdState,
    pub streams: Cmd5Streams,
}

impl Cmd5Encoder {
    pub fn new() -> Self {
        Self {
            prev: UserCmdState::default(),
            streams: Cmd5Streams::default(),
        }
    }

    pub fn push(&mut self, frame: &[u8], has_slot: bool) {
        if self.try_push(frame, has_slot).is_err() {
            // Raw fallback: flags_lo = 0xFF
            self.streams.flags_lo.push(0xFF);
            write_uvarint32(&mut self.streams.raw_fallback, frame.len() as u32);
            self.streams.raw_fallback.extend_from_slice(frame);
        }
    }

    fn try_push(&mut self, frame: &[u8], has_slot: bool) -> Result<()> {
        let mut p = 1; // skip cmd == 5
        let tick = i32::from_le_bytes(frame[p..p + 4].try_into()?);
        p += 4;
        let slot = if has_slot {
            let s = frame[p];
            p += 1;
            s
        } else {
            0
        };
        let seq_out = u32::from_le_bytes(frame[p..p + 4].try_into()?);
        let plen = i32::from_le_bytes(frame[p + 4..p + 8].try_into()?) as usize;
        p += 8;
        let payload = &frame[p..p + plen];

        let mut br = FastBitReader::new(payload);
        let mut cur = self.prev;
        cur.tick = tick;
        cur.slot = slot;
        cur.seq_out = seq_out;

        let mut pres: u16 = 0;
        if br.read_bit()? {
            pres |= 1 << 0;
            cur.cmd_num = br.read_u32()?;
        }
        if br.read_bit()? {
            pres |= 1 << 1;
            cur.tick_count = br.read_u32()?;
        }
        for i in 0..3 {
            if br.read_bit()? {
                pres |= 1 << (2 + i);
                cur.angles[i] = br.read_u32()?;
            }
        }
        for i in 0..3 {
            if br.read_bit()? {
                pres |= 1 << (5 + i);
                cur.move_[i] = br.read_u32()?;
            }
        }
        if br.read_bit()? {
            pres |= 1 << 8;
            cur.buttons = br.read_u32()?;
        }
        if br.read_bit()? {
            pres |= 1 << 9;
            cur.impulse = br.read_u8()?;
        }
        if br.read_bit()? {
            pres |= 1 << 10;
            cur.wep_sel = br.read_bits(11)? as u16;
            if br.read_bit()? {
                pres |= 1 << 13;
                cur.wep_sub = br.read_bits(6)? as u8;
            }
        }
        if br.read_bit()? {
            pres |= 1 << 11;
            cur.mdx = br.read_u16()? as i16;
        }
        if br.read_bit()? {
            pres |= 1 << 12;
            cur.mdy = br.read_u16()? as i16;
        }
        let bits_left = br.bits_left();
        if bits_left > 7 {
            bail!("cmd5 bits_left={}", bits_left);
        }
        let tail_val = br.read_bits(bits_left as u8)? as u8;
        cur.presence = pres;

        // Encode compactly!
        let mut f = 0u8;
        let dt = tick.wrapping_sub(self.prev.tick);
        if dt == 0 {
            f |= 0;
        } else if dt == 1 {
            f |= 1;
        } else {
            f |= 2;
            write_svarint32(&mut self.streams.tick_seq, dt);
        }
        let dseq = seq_out.wrapping_sub(self.prev.seq_out);
        if dseq == 1 {
            f |= 1 << 2;
        } else {
            write_svarint32(&mut self.streams.tick_seq, dseq as i32);
        }
        if has_slot && slot != self.prev.slot {
            f |= 1 << 3;
            self.streams.tick_seq.push(slot);
        }
        if pres != self.prev.presence {
            f |= 1 << 4;
            self.streams
                .presence
                .extend_from_slice(&pres.to_le_bytes());
        }

        // Write changed fields
        let mut chg: u16 = 0;
        if (pres & (1 << 0)) != 0 && cur.cmd_num != self.prev.cmd_num.wrapping_add(1) {
            chg |= 1 << 0;
        }
        if (pres & (1 << 1)) != 0 && cur.tick_count != self.prev.tick_count.wrapping_add(1) {
            chg |= 1 << 1;
        }
        for i in 0..3 {
            if (pres & (1 << (2 + i))) != 0 && cur.angles[i] != self.prev.angles[i] {
                chg |= 1 << (2 + i);
            }
        }
        for i in 0..3 {
            if (pres & (1 << (5 + i))) != 0 && cur.move_[i] != self.prev.move_[i] {
                chg |= 1 << (5 + i);
            }
        }
        if (pres & (1 << 8)) != 0 && cur.buttons != self.prev.buttons {
            chg |= 1 << 8;
        }
        if (pres & (1 << 9)) != 0 && cur.impulse != self.prev.impulse {
            chg |= 1 << 9;
        }
        if (pres & (1 << 10)) != 0
            && (cur.wep_sel != self.prev.wep_sel
                || ((pres & (1 << 13)) != 0 && cur.wep_sub != self.prev.wep_sub))
        {
            chg |= 1 << 10;
        }
        if (pres & (1 << 11)) != 0 && cur.mdx != 0 {
            chg |= 1 << 11;
        }
        if (pres & (1 << 12)) != 0 && cur.mdy != 0 {
            chg |= 1 << 12;
        }

        if chg != 0 {
            f |= 1 << 5;
            write_uvarint32(&mut self.streams.vals, chg as u32);
            if (chg & (1 << 0)) != 0 {
                write_svarint32(
                    &mut self.streams.vals,
                    cur.cmd_num.wrapping_sub(self.prev.cmd_num) as i32,
                );
            }
            if (chg & (1 << 1)) != 0 {
                write_svarint32(
                    &mut self.streams.vals,
                    cur.tick_count.wrapping_sub(self.prev.tick_count) as i32,
                );
            }
            for i in 0..3 {
                if (chg & (1 << (2 + i))) != 0 {
                    let d = float_to_ordered_u32(cur.angles[i])
                        .wrapping_sub(float_to_ordered_u32(self.prev.angles[i]))
                        as i32;
                    write_svarint32(&mut self.streams.vals, d);
                }
            }
            for i in 0..3 {
                if (chg & (1 << (5 + i))) != 0 {
                    let d = float_to_ordered_u32(cur.move_[i])
                        .wrapping_sub(float_to_ordered_u32(self.prev.move_[i]))
                        as i32;
                    write_svarint32(&mut self.streams.vals, d);
                }
            }
            if (chg & (1 << 8)) != 0 {
                write_uvarint32(&mut self.streams.vals, cur.buttons ^ self.prev.buttons);
            }
            if (chg & (1 << 9)) != 0 {
                self.streams.vals.push(cur.impulse);
            }
            if (chg & (1 << 10)) != 0 {
                self.streams
                    .vals
                    .extend_from_slice(&cur.wep_sel.to_le_bytes());
                if (pres & (1 << 13)) != 0 {
                    self.streams.vals.push(cur.wep_sub);
                }
            }
            if (chg & (1 << 11)) != 0 {
                write_svarint32(&mut self.streams.vals, cur.mdx as i32);
            }
            if (chg & (1 << 12)) != 0 {
                write_svarint32(&mut self.streams.vals, cur.mdy as i32);
            }
        }

        self.streams.flags_lo.push(f);
        self.streams.tail_byte.push((1u8 << bits_left) | tail_val);
        self.prev = cur;
        Ok(())
    }
}

pub struct Cmd5Decoder<'a> {
    flags_lo: &'a [u8],
    presence: &'a [u8],
    tick_seq: &'a [u8],
    vals: &'a [u8],
    tail_byte: &'a [u8],
    raw_fallback: &'a [u8],
    idx: usize,
    tail_idx: usize,
    pres_pos: usize,
    ts_pos: usize,
    val_pos: usize,
    raw_pos: usize,
    prev: UserCmdState,
}

impl<'a> Cmd5Decoder<'a> {
    pub fn new(
        flags_lo: &'a [u8],
        presence: &'a [u8],
        tick_seq: &'a [u8],
        vals: &'a [u8],
        tail_byte: &'a [u8],
        raw_fallback: &'a [u8],
    ) -> Self {
        Self {
            flags_lo,
            presence,
            tick_seq,
            vals,
            tail_byte,
            raw_fallback,
            idx: 0,
            tail_idx: 0,
            pres_pos: 0,
            ts_pos: 0,
            val_pos: 0,
            raw_pos: 0,
            prev: UserCmdState::default(),
        }
    }

    pub fn decode_next_into(&mut self, out: &mut [u8], has_slot: bool) -> Result<usize> {
        if self.idx >= self.flags_lo.len() {
            bail!("cmd5 flags EOF");
        }
        let f = self.flags_lo[self.idx];
        self.idx += 1;
        if f == 0xFF {
            let len = read_uvarint32(self.raw_fallback, &mut self.raw_pos)? as usize;
            if self.raw_pos + len > self.raw_fallback.len() || len > out.len() {
                bail!("cmd5 raw_fallback EOF");
            }
            out[..len].copy_from_slice(&self.raw_fallback[self.raw_pos..self.raw_pos + len]);
            self.raw_pos += len;
            return Ok(len);
        }

        let mut cur = self.prev;
        match f & 3 {
            0 => {}
            1 => cur.tick = cur.tick.wrapping_add(1),
            _ => {
                let dt = read_svarint32(self.tick_seq, &mut self.ts_pos)?;
                cur.tick = cur.tick.wrapping_add(dt);
            }
        }
        if (f & (1 << 2)) != 0 {
            cur.seq_out = cur.seq_out.wrapping_add(1);
        } else {
            let dseq = read_svarint32(self.tick_seq, &mut self.ts_pos)?;
            cur.seq_out = cur.seq_out.wrapping_add(dseq as u32);
        }
        if has_slot && (f & (1 << 3)) != 0 {
            if self.ts_pos >= self.tick_seq.len() {
                bail!("cmd5 slot EOF");
            }
            cur.slot = self.tick_seq[self.ts_pos];
            self.ts_pos += 1;
        }
        if (f & (1 << 4)) != 0 {
            if self.pres_pos + 2 > self.presence.len() {
                bail!("cmd5 presence EOF");
            }
            cur.presence = u16::from_le_bytes(
                self.presence[self.pres_pos..self.pres_pos + 2]
                    .try_into()
                    .unwrap(),
            );
            self.pres_pos += 2;
        }
        let pres = cur.presence;

        if (pres & (1 << 0)) != 0 {
            cur.cmd_num = self.prev.cmd_num.wrapping_add(1);
        }
        if (pres & (1 << 1)) != 0 {
            cur.tick_count = self.prev.tick_count.wrapping_add(1);
        }
        if (pres & (1 << 11)) != 0 {
            cur.mdx = 0;
        }
        if (pres & (1 << 12)) != 0 {
            cur.mdy = 0;
        }

        if (f & (1 << 5)) != 0 {
            let chg = read_uvarint32(self.vals, &mut self.val_pos)? as u16;
            if (chg & (1 << 0)) != 0 {
                let d = read_svarint32(self.vals, &mut self.val_pos)?;
                cur.cmd_num = self.prev.cmd_num.wrapping_add(d as u32);
            }
            if (chg & (1 << 1)) != 0 {
                let d = read_svarint32(self.vals, &mut self.val_pos)?;
                cur.tick_count = self.prev.tick_count.wrapping_add(d as u32);
            }
            for i in 0..3 {
                if (chg & (1 << (2 + i))) != 0 {
                    let d = read_svarint32(self.vals, &mut self.val_pos)?;
                    let ord = float_to_ordered_u32(self.prev.angles[i]).wrapping_add(d as u32);
                    cur.angles[i] = ordered_u32_to_float(ord);
                }
            }
            for i in 0..3 {
                if (chg & (1 << (5 + i))) != 0 {
                    let d = read_svarint32(self.vals, &mut self.val_pos)?;
                    let ord = float_to_ordered_u32(self.prev.move_[i]).wrapping_add(d as u32);
                    cur.move_[i] = ordered_u32_to_float(ord);
                }
            }
            if (chg & (1 << 8)) != 0 {
                let x = read_uvarint32(self.vals, &mut self.val_pos)?;
                cur.buttons = self.prev.buttons ^ x;
            }
            if (chg & (1 << 9)) != 0 {
                if self.val_pos >= self.vals.len() {
                    bail!("cmd5 impulse EOF");
                }
                cur.impulse = self.vals[self.val_pos];
                self.val_pos += 1;
            }
            if (chg & (1 << 10)) != 0 {
                if self.val_pos + 2 > self.vals.len() {
                    bail!("cmd5 wep EOF");
                }
                cur.wep_sel = u16::from_le_bytes(
                    self.vals[self.val_pos..self.val_pos + 2]
                        .try_into()
                        .unwrap(),
                );
                self.val_pos += 2;
                if (pres & (1 << 13)) != 0 {
                    if self.val_pos >= self.vals.len() {
                        bail!("cmd5 wep_sub EOF");
                    }
                    cur.wep_sub = self.vals[self.val_pos];
                    self.val_pos += 1;
                }
            }
            if (chg & (1 << 11)) != 0 {
                cur.mdx = read_svarint32(self.vals, &mut self.val_pos)? as i16;
            }
            if (chg & (1 << 12)) != 0 {
                cur.mdy = read_svarint32(self.vals, &mut self.val_pos)? as i16;
            }
        }

        if self.tail_idx >= self.tail_byte.len() {
            bail!("cmd5 tail EOF");
        }
        let tb = self.tail_byte[self.tail_idx];
        self.tail_idx += 1;
        let tail_bits = 7 - tb.leading_zeros() as u8;
        let tail_val = tb & ((1u8 << tail_bits) - 1);

        let hdr_len = if has_slot { 14usize } else { 13usize };
        if out.len() < hdr_len + 64 {
            // Still ensure exact size check
        }
        if out.len() < hdr_len {
            bail!("cmd5 out EOF");
        }
        out[0] = 5;
        out[1..5].copy_from_slice(&cur.tick.to_le_bytes());
        let mut p = 5usize;
        if has_slot {
            out[5] = cur.slot;
            p = 6;
        }
        out[p..p + 4].copy_from_slice(&cur.seq_out.to_le_bytes());
        p += 4;
        let plen_off = p;
        p += 4;

        let mut bw = SliceBitWriter::new(&mut out[p..]);
        if (pres & (1 << 0)) != 0 {
            bw.write_bit(true);
            bw.write_u32(cur.cmd_num);
        } else {
            bw.write_bit(false);
        }
        if (pres & (1 << 1)) != 0 {
            bw.write_bit(true);
            bw.write_u32(cur.tick_count);
        } else {
            bw.write_bit(false);
        }
        for i in 0..3 {
            if (pres & (1 << (2 + i))) != 0 {
                bw.write_bit(true);
                bw.write_u32(cur.angles[i]);
            } else {
                bw.write_bit(false);
            }
        }
        for i in 0..3 {
            if (pres & (1 << (5 + i))) != 0 {
                bw.write_bit(true);
                bw.write_u32(cur.move_[i]);
            } else {
                bw.write_bit(false);
            }
        }
        if (pres & (1 << 8)) != 0 {
            bw.write_bit(true);
            bw.write_u32(cur.buttons);
        } else {
            bw.write_bit(false);
        }
        if (pres & (1 << 9)) != 0 {
            bw.write_bit(true);
            bw.write_u8(cur.impulse);
        } else {
            bw.write_bit(false);
        }
        if (pres & (1 << 10)) != 0 {
            bw.write_bit(true);
            bw.write_bits(cur.wep_sel as u64, 11);
            if (pres & (1 << 13)) != 0 {
                bw.write_bit(true);
                bw.write_bits(cur.wep_sub as u64, 6);
            } else {
                bw.write_bit(false);
            }
        } else {
            bw.write_bit(false);
        }
        if (pres & (1 << 11)) != 0 {
            bw.write_bit(true);
            bw.write_u16(cur.mdx as u16);
        } else {
            bw.write_bit(false);
        }
        if (pres & (1 << 12)) != 0 {
            bw.write_bit(true);
            bw.write_u16(cur.mdy as u16);
        } else {
            bw.write_bit(false);
        }
        if tail_bits > 0 {
            bw.write_bits(tail_val as u64, tail_bits);
        }
        let pay_len = bw.finish_len()?;
        out[plen_off..plen_off + 4].copy_from_slice(&(pay_len as i32).to_le_bytes());

        self.prev = cur;
        Ok(p + pay_len)
    }

    pub fn decode_next(&mut self, out: &mut Vec<u8>, has_slot: bool) -> Result<()> {
        let mut scratch = [0u8; 96];
        let n = self.decode_next_into(&mut scratch, has_slot)?;
        out.extend_from_slice(&scratch[..n]);
        Ok(())
    }
}
