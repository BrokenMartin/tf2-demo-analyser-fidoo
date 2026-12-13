use anyhow::{bail, Result};

use crate::bitio::{encode_bit_var, minimal_bit_var_ty, FastBitReader, SliceBitWriter};
use crate::headers::{read_uvarint32, write_uvarint32};
use crate::packet_entities::{skip_prop_any, UNKNOWN_CLASS};
use crate::schema::DemoSchema;

const MAX_ENTITIES: usize = 2048;

#[repr(align(16))]
struct AlignedLut([[u8; 16]; 256]);

const fn build_shuf_lut() -> AlignedLut {
    let mut lut = [[0x80u8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut src_idx = 0u8;
        let mut b = 0usize;
        while b < 8 {
            if (m & (1 << b)) != 0 {
                lut[m][b] = src_idx;
                src_idx += 1;
            }
            b += 1;
        }
        m += 1;
    }
    AlignedLut(lut)
}

static SHUF_LUT: AlignedLut = build_shuf_lut();

static BOOL_LUT: [u64; 256] = {
    let mut lut = [0u64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut w = 0u64;
        let mut b = 0usize;
        while b < 8 {
            if (m & (1 << b)) != 0 {
                w |= 1u64 << (b * 8);
            }
            b += 1;
        }
        lut[m] = w;
        m += 1;
    }
    lut
};

const fn build_fast_hdr_lut() -> [(u16, u8); 48] {
    let mut lut = [(0u16, 0u8); 48];
    let mut d = 0u32;
    while d < 48 {
        if d < 16 {
            lut[d as usize] = ((d << 2) as u16, 8);
        } else {
            lut[d as usize] = ((1 | (d << 2)) as u16, 12);
        }
        d += 1;
    }
    lut
}

static FAST_HDR_LUT: [(u16, u8); 48] = build_fast_hdr_lut();

#[inline(always)]
fn read_uvarint32_opt(data: &[u8], pos: &mut usize) -> Option<u32> {
    let p = *pos;
    if p >= data.len() {
        return None;
    }
    let b0 = data[p];
    if b0 < 0x80 {
        *pos = p + 1;
        return Some(b0 as u32);
    }
    let mut res = (b0 & 0x7F) as u32;
    let mut i = 1usize;
    loop {
        if p + i >= data.len() || i >= 5 {
            return None;
        }
        let b = data[p + i];
        res |= ((b & 0x7F) as u32) << (i * 7);
        i += 1;
        if b < 0x80 {
            *pos = p + i;
            return Some(res);
        }
    }
}

/// Bit-packs `0/1` bytes in `src` (8 booleans per byte, LSB-first).
pub fn pack_bools(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; (src.len() + 7) >> 3];
    for (i, &b) in src.iter().enumerate() {
        if b != 0 {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

/// Unpacks bit-packed booleans back into `0/1` bytes of length `orig_len`.
pub fn unpack_bools(packed: &[u8], orig_len: usize, dst: &mut Vec<u8>) -> Result<()> {
    let need = (orig_len + 7) >> 3;
    if packed.len() < need {
        bail!("packed bools EOF: {} < {}", packed.len(), need);
    }
    dst.resize(orig_len + 8, 0);
    let ptr = dst.as_mut_ptr();
    for (i, &b) in packed[..need].iter().enumerate() {
        unsafe {
            (ptr.add(i * 8) as *mut u64).write_unaligned(BOOL_LUT[b as usize].to_le());
        }
    }
    dst.truncate(orig_len);
    Ok(())
}

/// Packs sparse byte array into 1 bitmask byte per 8 bytes + non-zero payload bytes.
pub fn pack_sparse_bytes(src: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let nmasks = (src.len() + 7) >> 3;
    let mut masks = Vec::with_capacity(nmasks);
    let mut nz = Vec::with_capacity(src.len() / 2);
    let mut i = 0usize;
    while i + 8 <= src.len() {
        let mut m = 0u8;
        for b in 0..8 {
            let v = src[i + b];
            if v != 0 {
                m |= 1u8 << b;
                nz.push(v);
            }
        }
        masks.push(m);
        i += 8;
    }
    if i < src.len() {
        let mut m = 0u8;
        for b in 0..(src.len() - i) {
            let v = src[i + b];
            if v != 0 {
                m |= 1u8 << b;
                nz.push(v);
            }
        }
        masks.push(m);
    }
    (masks, nz)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn unpack_sparse_ssse3(masks: &[u8], nz_bytes: &[u8], dst: &mut [u8]) -> Result<()> {
    use std::arch::x86_64::*;
    let mut src_ptr = nz_bytes.as_ptr();
    let nz_end = src_ptr.add(nz_bytes.len());
    let mut dst_ptr = dst.as_mut_ptr();
    for &m in masks {
        let cnt = m.count_ones() as usize;
        if src_ptr.add(cnt) > nz_end {
            bail!("sparse nz_bytes EOF");
        }
        if (nz_end as usize) - (src_ptr as usize) >= 8 {
            let raw = _mm_loadl_epi64(src_ptr as *const __m128i);
            let shuf = _mm_load_si128(SHUF_LUT.0.as_ptr().add(m as usize) as *const __m128i);
            let vec = _mm_shuffle_epi8(raw, shuf);
            _mm_storel_epi64(dst_ptr as *mut __m128i, vec);
            src_ptr = src_ptr.add(cnt);
        } else {
            let mut w = 0u64;
            let mut mm = m;
            while mm != 0 {
                let b = mm.trailing_zeros();
                w |= (*src_ptr as u64) << (b * 8);
                src_ptr = src_ptr.add(1);
                mm &= mm - 1;
            }
            (dst_ptr as *mut u64).write_unaligned(w.to_le());
        }
        dst_ptr = dst_ptr.add(8);
    }
    Ok(())
}

fn unpack_sparse_portable(masks: &[u8], nz_bytes: &[u8], dst: &mut [u8]) -> Result<()> {
    let mut sp = 0usize;
    for (i, &m) in masks.iter().enumerate() {
        let cnt = m.count_ones() as usize;
        if sp + cnt > nz_bytes.len() {
            bail!("sparse nz_bytes EOF");
        }
        let mut w = 0u64;
        let mut mm = m;
        while mm != 0 {
            let b = mm.trailing_zeros();
            w |= (nz_bytes[sp] as u64) << (b * 8);
            sp += 1;
            mm &= mm - 1;
        }
        unsafe {
            (dst.as_mut_ptr().add(i * 8) as *mut u64).write_unaligned(w.to_le());
        }
    }
    Ok(())
}

/// Unpacks `(masks, nz_bytes)` back into `dst` of length `orig_len`.
pub fn unpack_sparse(
    masks: &[u8],
    nz_bytes: &[u8],
    orig_len: usize,
    dst: &mut Vec<u8>,
) -> Result<()> {
    let need = (orig_len + 7) >> 3;
    if masks.len() < need {
        bail!("sparse masks EOF: {} < {}", masks.len(), need);
    }
    dst.resize(orig_len + 16, 0);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("ssse3") {
        unsafe { unpack_sparse_ssse3(&masks[..need], nz_bytes, dst)? };
        dst.truncate(orig_len);
        return Ok(());
    }
    unpack_sparse_portable(&masks[..need], nz_bytes, dst)?;
    dst.truncate(orig_len);
    Ok(())
}

#[derive(Default)]
pub struct EntityBlobStreams {
    pub pe_flags: Vec<u8>,
    pub pe_varints: Vec<u8>,
    pub ent_op: Vec<u8>,
    pub ent_diff_ext: Vec<u8>,
    pub blob_op_ext: Vec<u8>,
    pub blob_lens: Vec<u8>,
    pub pe_tails: Vec<u8>,
    pub nz_masks: Vec<u8>,
    pub xor_payload: Vec<u8>,
    pub raw_payload: Vec<u8>,
}

struct StreamLens {
    pe_flags: usize,
    pe_varints: usize,
    ent_op: usize,
    ent_diff_ext: usize,
    blob_op_ext: usize,
    blob_lens: usize,
    pe_tails: usize,
    nz_masks: usize,
    xor_payload: usize,
    raw_payload: usize,
}

pub struct EntityBlobCheckpoint {
    lens: StreamLens,
    prev_delta_tick: i32,
    seq: u32,
    undo_len: usize,
}

struct SlotUndo {
    slot_idx: usize,
    old_bits: u16,
    old_lru: u32,
    old_words: Vec<u64>,
}

pub struct EntityBlobEncoder {
    pub streams: EntityBlobStreams,
    slot_words: Vec<Vec<u64>>,
    slot_bits: Vec<u16>,
    slot_lru: Vec<u32>,
    seq: u32,
    prev_delta_tick: i32,
    undo_log: Vec<SlotUndo>,
    scratch_words: Vec<u64>,
}

#[inline(always)]
fn count_delta_nz_xor(cur: &[u64], old: &[u64], nbytes: usize) -> usize {
    let mut nz = 0usize;
    let full = nbytes >> 3;
    for i in 0..full {
        let dw = cur[i] ^ if i < old.len() { old[i] } else { 0 };
        if dw != 0 {
            for b in 0..8 {
                if ((dw >> (b * 8)) & 0xFF) != 0 {
                    nz += 1;
                }
            }
        }
    }
    let rem = nbytes & 7;
    if rem > 0 {
        let dw = cur[full] ^ if full < old.len() { old[full] } else { 0 };
        if dw != 0 {
            for b in 0..rem {
                if ((dw >> (b * 8)) & 0xFF) != 0 {
                    nz += 1;
                }
            }
        }
    }
    nz
}

fn emit_sparse_xor(
    cur: &[u64],
    old: &[u64],
    nbytes: usize,
    nz_masks: &mut Vec<u8>,
    xor_payload: &mut Vec<u8>,
) {
    let nwords = cur.len();
    for w in 0..nwords {
        let dw = cur[w] ^ if w < old.len() { old[w] } else { 0 };
        let valid_bytes = if w + 1 < nwords {
            8
        } else {
            ((nbytes - 1) & 7) + 1
        };
        let bytes = dw.to_le_bytes();
        let mut mask = 0u8;
        for b in 0..valid_bytes {
            if bytes[b] != 0 {
                mask |= 1u8 << b;
                xor_payload.push(bytes[b]);
            }
        }
        nz_masks.push(mask);
    }
}

fn extract_bits_into(br: &mut FastBitReader, start_bit: usize, bit_len: usize, dst: &mut Vec<u64>) -> Result<()> {
    dst.clear();
    if bit_len == 0 {
        return Ok(());
    }
    let saved = br.pos();
    br.set_pos(start_bit)?;
    let mut rem = bit_len;
    while rem >= 64 {
        dst.push(br.read_bits_u64(64)?);
        rem -= 64;
    }
    if rem > 0 {
        dst.push(br.read_bits_u64(rem as u8)?);
    }
    br.set_pos(saved)?;
    Ok(())
}

impl EntityBlobEncoder {
    pub fn new() -> Self {
        Self {
            streams: EntityBlobStreams::default(),
            slot_words: vec![Vec::new(); MAX_ENTITIES * 2],
            slot_bits: vec![0; MAX_ENTITIES * 2],
            slot_lru: vec![0; MAX_ENTITIES * 2],
            seq: 1,
            prev_delta_tick: 0,
            undo_log: Vec::with_capacity(256),
            scratch_words: Vec::with_capacity(128),
        }
    }

    pub fn checkpoint(&self) -> EntityBlobCheckpoint {
        EntityBlobCheckpoint {
            lens: StreamLens {
                pe_flags: self.streams.pe_flags.len(),
                pe_varints: self.streams.pe_varints.len(),
                ent_op: self.streams.ent_op.len(),
                ent_diff_ext: self.streams.ent_diff_ext.len(),
                blob_op_ext: self.streams.blob_op_ext.len(),
                blob_lens: self.streams.blob_lens.len(),
                pe_tails: self.streams.pe_tails.len(),
                nz_masks: self.streams.nz_masks.len(),
                xor_payload: self.streams.xor_payload.len(),
                raw_payload: self.streams.raw_payload.len(),
            },
            prev_delta_tick: self.prev_delta_tick,
            seq: self.seq,
            undo_len: self.undo_log.len(),
        }
    }

    pub fn commit_frame(&mut self) {
        self.undo_log.clear();
    }

    pub fn rollback(&mut self, cp: EntityBlobCheckpoint) {
        while self.undo_log.len() > cp.undo_len {
            let u = self.undo_log.pop().unwrap();
            self.slot_bits[u.slot_idx] = u.old_bits;
            self.slot_lru[u.slot_idx] = u.old_lru;
            self.slot_words[u.slot_idx] = u.old_words;
        }
        self.streams.pe_flags.truncate(cp.lens.pe_flags);
        self.streams.pe_varints.truncate(cp.lens.pe_varints);
        self.streams.ent_op.truncate(cp.lens.ent_op);
        self.streams.ent_diff_ext.truncate(cp.lens.ent_diff_ext);
        self.streams.blob_op_ext.truncate(cp.lens.blob_op_ext);
        self.streams.blob_lens.truncate(cp.lens.blob_lens);
        self.streams.pe_tails.truncate(cp.lens.pe_tails);
        self.streams.nz_masks.truncate(cp.lens.nz_masks);
        self.streams.xor_payload.truncate(cp.lens.xor_payload);
        self.streams.raw_payload.truncate(cp.lens.raw_payload);
        self.prev_delta_tick = cp.prev_delta_tick;
        self.seq = cp.seq;
    }

    #[inline(always)]
    fn push_undo_words(&mut self, slot_idx: usize) {
        self.undo_log.push(SlotUndo {
            slot_idx,
            old_bits: self.slot_bits[slot_idx],
            old_lru: self.slot_lru[slot_idx],
            old_words: self.slot_words[slot_idx].clone(),
        });
    }

    #[inline(always)]
    fn push_undo_lru(&mut self, slot_idx: usize) {
        self.undo_log.push(SlotUndo {
            slot_idx,
            old_bits: self.slot_bits[slot_idx],
            old_lru: self.slot_lru[slot_idx],
            old_words: Vec::new(),
        });
    }

    pub fn encode_message(
        &mut self,
        br: &mut FastBitReader,
        schema: &DemoSchema,
        entity_class: &mut [u16; MAX_ENTITIES],
    ) -> Result<()> {
        let max_entries = br.read_bits(11)? as u16;
        let has_delta = br.read_bit()?;
        let delta_tick = if has_delta { br.read_u32()? as i32 } else { 0 };
        let base_line = br.read_bit()?;
        let updated_entries = br.read_bits(11)? as u16;
        let length = br.read_bits(20)? as usize;
        let updated_base_line = br.read_bit()?;

        if br.bits_left() < length {
            bail!("PE length {} > bits_left {}", length, br.bits_left());
        }
        let end_pos = br.pos() + length;

        let mut fl = 0u8;
        if has_delta {
            fl |= 1;
        }
        if base_line {
            fl |= 2;
        }
        if updated_base_line {
            fl |= 4;
        }
        if max_entries == 2048 {
            fl |= 8;
        }
        if updated_entries <= 255 {
            fl |= 16;
        }
        let fl_idx = self.streams.pe_flags.len();
        self.streams.pe_flags.push(fl);

        if max_entries != 2048 {
            write_uvarint32(&mut self.streams.pe_varints, max_entries as u32);
        }
        if has_delta {
            let d = delta_tick.wrapping_sub(self.prev_delta_tick);
            self.prev_delta_tick = delta_tick;
            let zz = ((d << 1) ^ (d >> 31)) as u32;
            write_uvarint32(&mut self.streams.pe_varints, zz);
        }
        if updated_entries <= 255 {
            self.streams.pe_varints.push(updated_entries as u8);
        } else {
            write_uvarint32(&mut self.streams.pe_varints, updated_entries as u32);
        }

        let mut last_idx: i32 = -1;
        for _ in 0..updated_entries {
            let (diff, diff_ty) = br.read_bit_var_with_ty()?;
            if diff_ty != minimal_bit_var_ty(diff) {
                bail!("non-canonical entity diff");
            }
            let index = last_idx + diff as i32 + 1;
            if index < 0 || index >= MAX_ENTITIES as i32 {
                bail!("entity index {} out of range", index);
            }
            last_idx = index;
            let idx = index as usize;
            let utype = br.read_bits(2)? as u8;

            if utype == 1 {
                if diff < 32 {
                    self.streams.ent_op.push(192 + diff as u8);
                } else {
                    self.streams.ent_op.push(253);
                    write_uvarint32(&mut self.streams.ent_diff_ext, diff - 32);
                }
                continue;
            }
            if utype == 3 {
                entity_class[idx] = UNKNOWN_CLASS;
                if diff < 28 {
                    self.streams.ent_op.push(224 + diff as u8);
                } else {
                    self.streams.ent_op.push(255);
                    write_uvarint32(&mut self.streams.ent_diff_ext, diff - 28);
                }
                continue;
            }

            let body_start = br.pos();
            let cid = match utype {
                2 => {
                    let c = br.read_bits(schema.class_bits)? as u16;
                    if (c as usize) >= schema.classes.len() {
                        bail!("invalid class_id {}", c);
                    }
                    br.skip_bits(10)?;
                    entity_class[idx] = c;
                    c
                }
                _ => {
                    let c = entity_class[idx];
                    if c == UNKNOWN_CLASS {
                        bail!("Preserve on unknown entity {}", idx);
                    }
                    c
                }
            };
            let cls = &schema.classes[cid as usize];
            let mut last_prop: i32 = -1;
            while br.read_bit()? {
                let pdiff = br.read_bit_var()?;
                let pidx = last_prop + pdiff as i32 + 1;
                if pidx < 0 || (pidx as usize) >= cls.props.len() {
                    bail!("prop idx {} out of bounds", pidx);
                }
                last_prop = pidx;
                skip_prop_any(br, cls.props[pidx as usize].kind, &cls.array_defs)?;
            }
            let body_end = br.pos();
            let body_bits = body_end - body_start;
            if body_bits == 0 || body_bits > u16::MAX as usize {
                bail!("unsupported entity body_bits {}", body_bits);
            }
            extract_bits_into(br, body_start, body_bits, &mut self.scratch_words)?;

            self.seq += 1;
            let base = idx * 2;
            let cur_bits = body_bits as u16;
            let nbytes = (body_bits + 7) >> 3;
            let nwords = self.scratch_words.len();

            let mut same_slot = None;
            let mut best_same_len_slot = None;
            let mut best_same_len_nz = usize::MAX;
            for s in 0..2 {
                if self.slot_bits[base + s] == cur_bits {
                    if self.slot_words[base + s] == self.scratch_words {
                        same_slot = Some(s);
                        break;
                    }
                    let nz = count_delta_nz_xor(
                        &self.scratch_words,
                        &self.slot_words[base + s],
                        nbytes,
                    );
                    if nz < best_same_len_nz {
                        best_same_len_nz = nz;
                        best_same_len_slot = Some(s);
                    }
                }
            }

            let blob_op: u8 = if let Some(s) = same_slot {
                let si = base + s;
                self.push_undo_lru(si);
                self.slot_lru[si] = self.seq;
                s as u8
            } else if let Some(s) = best_same_len_slot {
                let si = base + s;
                self.push_undo_words(si);
                emit_sparse_xor(
                    &self.scratch_words,
                    &self.slot_words[si],
                    nbytes,
                    &mut self.streams.nz_masks,
                    &mut self.streams.xor_payload,
                );
                self.slot_words[si].clone_from(&self.scratch_words);
                self.slot_lru[si] = self.seq;
                2 + s as u8
            } else {
                let dst_s = if self.slot_bits[base] == 0 {
                    0
                } else if self.slot_bits[base + 1] == 0 || self.slot_lru[base + 1] < self.slot_lru[base] {
                    1
                } else {
                    0
                };
                let dst_si = base + dst_s;
                self.push_undo_words(dst_si);

                let mut best_src = None;
                let mut best_nz = usize::MAX;
                for s in 0..2 {
                    if self.slot_bits[base + s] == 0 {
                        continue;
                    }
                    let nz = count_delta_nz_xor(
                        &self.scratch_words,
                        &self.slot_words[base + s],
                        nbytes,
                    );
                    if nz < best_nz {
                        best_nz = nz;
                        best_src = Some(s);
                    }
                }
                let beneficial = best_nz < usize::MAX && (nwords + best_nz < nbytes);
                if beneficial {
                    let src_s = best_src.unwrap();
                    write_uvarint32(&mut self.streams.blob_lens, cur_bits as u32);
                    emit_sparse_xor(
                        &self.scratch_words,
                        &self.slot_words[base + src_s],
                        nbytes,
                        &mut self.streams.nz_masks,
                        &mut self.streams.xor_payload,
                    );
                    self.slot_words[dst_si].clone_from(&self.scratch_words);
                    self.slot_bits[dst_si] = cur_bits;
                    self.slot_lru[dst_si] = self.seq;
                    4 + ((src_s as u8) << 1) + (dst_s as u8)
                } else {
                    write_uvarint32(&mut self.streams.blob_lens, cur_bits as u32);
                    let full = nbytes >> 3;
                    for &w in &self.scratch_words[..full] {
                        self.streams.raw_payload.extend_from_slice(&w.to_le_bytes());
                    }
                    let rem = nbytes & 7;
                    if rem > 0 {
                        self.streams
                            .raw_payload
                            .extend_from_slice(&self.scratch_words[full].to_le_bytes()[..rem]);
                    }
                    self.slot_words[dst_si].clone_from(&self.scratch_words);
                    self.slot_bits[dst_si] = cur_bits;
                    self.slot_lru[dst_si] = self.seq;
                    8 + dst_s as u8
                }
            };

            if utype == 0 && diff < 48 && blob_op < 4 {
                let hi_band = ((diff >> 4) as u8) << 6;
                let lo_diff = (diff & 15) as u8;
                self.streams.ent_op.push(hi_band | (blob_op << 4) | lo_diff);
            } else {
                self.streams
                    .ent_op
                    .push(if utype == 0 { 252 } else { 254 });
                write_uvarint32(&mut self.streams.ent_diff_ext, diff);
                self.streams.blob_op_ext.push(blob_op);
            }
        }

        let tail_start = br.pos();
        if has_delta {
            while br.read_bit()? {
                let rem = br.read_bits(11)? as usize;
                if rem < MAX_ENTITIES {
                    entity_class[rem] = UNKNOWN_CLASS;
                }
            }
        }
        if br.pos() > end_pos {
            bail!("PE read past length {} > {}", br.pos(), end_pos);
        }
        let tail_bits = end_pos - tail_start;
        if tail_bits > u16::MAX as usize {
            bail!("PE tail too large {}", tail_bits);
        }
        if tail_bits == 0 {
            self.streams.pe_flags[fl_idx] |= 32;
        } else {
            write_uvarint32(&mut self.streams.pe_tails, tail_bits as u32);
            extract_bits_into(br, tail_start, tail_bits, &mut self.scratch_words)?;
            let tb = (tail_bits + 7) >> 3;
            let full = tb >> 3;
            for &w in &self.scratch_words[..full] {
                self.streams.pe_tails.extend_from_slice(&w.to_le_bytes());
            }
            let rem = tb & 7;
            if rem > 0 {
                self.streams
                    .pe_tails
                    .extend_from_slice(&self.scratch_words[full].to_le_bytes()[..rem]);
            }
        }
        br.set_pos(end_pos)?;
        Ok(())
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct InlineEnt {
    words: [[u64; 3]; 2], // 48B
    spill_off: [u32; 2],  //  8B
    bits: [u16; 2],       //  4B
    cap_words: [u16; 2],  //  4B => 64B cache line
}

impl InlineEnt {
    const EMPTY: Self = Self {
        words: [[0; 3]; 2],
        spill_off: [0; 2],
        bits: [0; 2],
        cap_words: [0; 2],
    };
}

pub struct EntityBlobDecoder<'a> {
    pe_flags: &'a [u8],
    pe_varints: &'a [u8],
    ent_op: &'a [u8],
    ent_diff_ext: &'a [u8],
    blob_op_ext: &'a [u8],
    blob_lens: &'a [u8],
    pe_tails: &'a [u8],
    nz_masks: &'a [u8],
    xor_payload: &'a [u8],
    raw_payload: &'a [u8],

    fl_pos: usize,
    var_pos: usize,
    op_pos: usize,
    ext_pos: usize,
    bop_pos: usize,
    len_pos: usize,
    tail_pos: usize,
    mask_pos: usize,
    xor_pos: usize,
    raw_pos: usize,
    prev_delta_tick: i32,

    ents: Vec<InlineEnt>,
    spill_pool: Vec<u64>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn expand_sparse_word_ssse3(mask: u8, xor_src: &mut *const u8) -> u64 {
    use std::arch::x86_64::*;
    let raw = _mm_loadl_epi64(*xor_src as *const __m128i);
    let shuf = _mm_load_si128(SHUF_LUT.0.as_ptr().add(mask as usize) as *const __m128i);
    let vec = _mm_shuffle_epi8(raw, shuf);
    *xor_src = xor_src.add(mask.count_ones() as usize);
    _mm_cvtsi128_si64(vec) as u64
}

#[inline(always)]
unsafe fn expand_sparse_word_portable(mask: u8, xor_src: &mut *const u8) -> u64 {
    if mask == 0 {
        return 0;
    }
    let mut w = 0u64;
    let mut m = mask;
    let mut src = *xor_src;
    while m != 0 {
        let b = m.trailing_zeros();
        w |= (*src as u64) << (b * 8);
        src = src.add(1);
        m &= m - 1;
    }
    *xor_src = src;
    w
}

#[inline(always)]
unsafe fn put_bits64(out_ptr: &mut *mut u8, accum: &mut u64, nbits: &mut u32, v: u64, n: u32) {
    let nb = *nbits;
    let acc = *accum | (v << nb);
    let total = nb + n;
    if total >= 64 {
        (*out_ptr as *mut u64).write_unaligned(acc.to_le());
        *out_ptr = (*out_ptr).add(8);
        *accum = if nb == 0 { 0 } else { v >> (64 - nb) };
        *nbits = total - 64;
    } else {
        *accum = acc;
        *nbits = total;
    }
}

impl<'a> EntityBlobDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pe_flags: &'a [u8],
        pe_varints: &'a [u8],
        ent_op: &'a [u8],
        ent_diff_ext: &'a [u8],
        blob_op_ext: &'a [u8],
        blob_lens: &'a [u8],
        pe_tails: &'a [u8],
        nz_masks: &'a [u8],
        xor_payload: &'a [u8],
        raw_payload: &'a [u8],
    ) -> Self {
        Self {
            pe_flags,
            pe_varints,
            ent_op,
            ent_diff_ext,
            blob_op_ext,
            blob_lens,
            pe_tails,
            nz_masks,
            xor_payload,
            raw_payload,
            fl_pos: 0,
            var_pos: 0,
            op_pos: 0,
            ext_pos: 0,
            bop_pos: 0,
            len_pos: 0,
            tail_pos: 0,
            mask_pos: 0,
            xor_pos: 0,
            raw_pos: 0,
            prev_delta_tick: 0,
            ents: vec![InlineEnt::EMPTY; MAX_ENTITIES],
            spill_pool: Vec::with_capacity(8192),
        }
    }

    #[inline(always)]
    fn alloc_spill(&mut self, ent_idx: usize, s: usize, nwords: usize) -> usize {
        let cap = self.ents[ent_idx].cap_words[s] as usize;
        if cap >= nwords {
            self.ents[ent_idx].spill_off[s] as usize
        } else {
            let off = self.spill_pool.len();
            self.spill_pool.resize(off + nwords, 0);
            self.ents[ent_idx].spill_off[s] = off as u32;
            self.ents[ent_idx].cap_words[s] = nwords as u16;
            off
        }
    }

    pub fn decode_message(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("ssse3") {
            return unsafe { self.decode_message_ssse3(bw) };
        }
        unsafe { self.decode_message_portable(bw) }
    }
}

macro_rules! define_eb_decoder_fn {
    ($fn_name:ident, $ssse3:expr, $expand_fn:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $fn_name(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        if self.fl_pos >= self.pe_flags.len() {
            bail!("eb pe_flags EOF");
        }
        let fl = self.pe_flags[self.fl_pos];
        self.fl_pos += 1;

        let has_delta = (fl & 1) != 0;
        let base_line = (fl & 2) != 0;
        let updated_base_line = (fl & 4) != 0;
        let max_entries = if (fl & 8) != 0 {
            2048u32
        } else {
            read_uvarint32(self.pe_varints, &mut self.var_pos)?
        };
        let delta_tick = if has_delta {
            let zz = read_uvarint32(self.pe_varints, &mut self.var_pos)?;
            let d = ((zz >> 1) as i32) ^ -((zz & 1) as i32);
            self.prev_delta_tick = self.prev_delta_tick.wrapping_add(d);
            self.prev_delta_tick
        } else {
            0
        };
        let updated_entries = if (fl & 16) != 0 {
            if self.var_pos >= self.pe_varints.len() {
                bail!("eb updated_entries EOF");
            }
            let b = self.pe_varints[self.var_pos] as usize;
            self.var_pos += 1;
            b
        } else {
            read_uvarint32(self.pe_varints, &mut self.var_pos)? as usize
        };

        bw.write_bits(max_entries as u64, 11);
        bw.write_bit(has_delta);
        if has_delta {
            bw.write_u32(delta_tick as u32);
        }
        bw.write_bit(base_line);
        bw.write_bits(updated_entries as u64, 11);
        let len_patch_pos = bw.bit_len();
        bw.write_bits(0, 20);
        bw.write_bit(updated_base_line);
        let body_start = bw.bit_len();

        let out_base = bw.buf.as_mut_ptr();
        let out_end = unsafe { out_base.add(bw.buf.len()) };
        let (mut out_ptr, mut accum, mut nbits) = bw.into_raw_parts();

        let mut op_pos = self.op_pos;
        let mut ext_pos = self.ext_pos;
        let mut bop_pos = self.bop_pos;
        let mut len_pos = self.len_pos;

        let mask_base = self.nz_masks.as_ptr();
        let mask_end = unsafe { mask_base.add(self.nz_masks.len()) };
        let mut mask_ptr = unsafe { mask_base.add(self.mask_pos) };

        let xor_base = self.xor_payload.as_ptr();
        let xor_end = unsafe { xor_base.add(self.xor_payload.len()) };
        let mut xor_ptr = unsafe { xor_base.add(self.xor_pos) };

        let raw_base = self.raw_payload.as_ptr();
        let raw_end = unsafe { raw_base.add(self.raw_payload.len()) };
        let mut raw_ptr = unsafe { raw_base.add(self.raw_pos) };

        macro_rules! next_sparse_delta {
            () => {{
                if mask_ptr >= mask_end {
                    bail!("eb nz_masks EOF");
                }
                let m = unsafe { *mask_ptr };
                mask_ptr = unsafe { mask_ptr.add(1) };
                let cnt = m.count_ones() as usize;
                if unsafe { xor_ptr.add(cnt) > xor_end } {
                    bail!("eb xor_payload EOF");
                }
                if $ssse3 && ((xor_end as usize) - (xor_ptr as usize) >= 8) {
                    unsafe { $expand_fn(m, &mut xor_ptr) }
                } else {
                    unsafe { expand_sparse_word_portable(m, &mut xor_ptr) }
                }
            }};
        }

        let mut last_idx: i32 = -1;
        for _ in 0..updated_entries {
            if op_pos >= self.ent_op.len() {
                bail!("eb ent_op EOF");
            }
            let b = unsafe { *self.ent_op.get_unchecked(op_pos) };
            op_pos += 1;

            if b < 192 {
                let diff = (((b as usize) >> 6) << 4) | ((b as usize) & 15);
                let next_idx = last_idx + diff as i32 + 1;
                if next_idx < 0 || next_idx >= MAX_ENTITIES as i32 {
                    bail!("eb ent_idx out of bounds");
                }
                let ent_idx = next_idx as usize;
                let op = (b >> 4) & 3;
                let s = (op & 1) as usize;
                let bbits = unsafe { self.ents.get_unchecked(ent_idx).bits[s] as usize };
                let out_avail = (out_end as usize).saturating_sub(out_ptr as usize);
                if bbits > 0 && bbits <= 192 && out_avail >= 48 {
                    let (hdr_w, hdr_nb) = unsafe { *FAST_HDR_LUT.get_unchecked(diff) };
                    let nwords = (bbits + 63) >> 6;
                    if op < 2 {
                        unsafe {
                            put_bits64(&mut out_ptr, &mut accum, &mut nbits, hdr_w as u64, hdr_nb as u32);
                            let w = &self.ents.get_unchecked(ent_idx).words[s];
                            match nwords {
                                1 => {
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, w[0], bbits as u32);
                                }
                                2 => {
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, w[0], 64);
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, w[1], (bbits - 64) as u32);
                                }
                                _ => {
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, w[0], 64);
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, w[1], 64);
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, w[2], (bbits - 128) as u32);
                                }
                            }
                        }
                        last_idx = next_idx;
                        continue;
                    } else if (mask_end as usize).saturating_sub(mask_ptr as usize) >= 3
                        && (xor_end as usize).saturating_sub(xor_ptr as usize) >= 32
                    {
                        unsafe {
                            put_bits64(&mut out_ptr, &mut accum, &mut nbits, hdr_w as u64, hdr_nb as u32);
                            match nwords {
                                1 => {
                                    let rem_bits = bbits as u32;
                                    let tail_mask = u64::MAX >> (64 - rem_bits);
                                    let m0 = *mask_ptr;
                                    mask_ptr = mask_ptr.add(1);
                                    let d0 = $expand_fn(m0, &mut xor_ptr);
                                    let ent = self.ents.get_unchecked_mut(ent_idx);
                                    let cur0 = (ent.words[s][0] ^ d0) & tail_mask;
                                    ent.words[s][0] = cur0;
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, cur0, rem_bits);
                                }
                                2 => {
                                    let rem_bits = (bbits - 64) as u32;
                                    let tail_mask = u64::MAX >> (64 - rem_bits);
                                    let m0 = *mask_ptr;
                                    let m1 = *mask_ptr.add(1);
                                    mask_ptr = mask_ptr.add(2);
                                    let d0 = $expand_fn(m0, &mut xor_ptr);
                                    let d1 = $expand_fn(m1, &mut xor_ptr);
                                    let ent = self.ents.get_unchecked_mut(ent_idx);
                                    let cur0 = ent.words[s][0] ^ d0;
                                    let cur1 = (ent.words[s][1] ^ d1) & tail_mask;
                                    ent.words[s][0] = cur0;
                                    ent.words[s][1] = cur1;
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, cur0, 64);
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, cur1, rem_bits);
                                }
                                _ => {
                                    let rem_bits = (bbits - 128) as u32;
                                    let tail_mask = u64::MAX >> (64 - rem_bits);
                                    let m0 = *mask_ptr;
                                    let m1 = *mask_ptr.add(1);
                                    let m2 = *mask_ptr.add(2);
                                    mask_ptr = mask_ptr.add(3);
                                    let d0 = $expand_fn(m0, &mut xor_ptr);
                                    let d1 = $expand_fn(m1, &mut xor_ptr);
                                    let d2 = $expand_fn(m2, &mut xor_ptr);
                                    let ent = self.ents.get_unchecked_mut(ent_idx);
                                    let cur0 = ent.words[s][0] ^ d0;
                                    let cur1 = ent.words[s][1] ^ d1;
                                    let cur2 = (ent.words[s][2] ^ d2) & tail_mask;
                                    ent.words[s] = [cur0, cur1, cur2];
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, cur0, 64);
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, cur1, 64);
                                    put_bits64(&mut out_ptr, &mut accum, &mut nbits, cur2, rem_bits);
                                }
                            }
                        }
                        last_idx = next_idx;
                        continue;
                    }
                }
            }

            let (ent_idx, op_opt): (usize, Option<u8>) = if b < 192 {
                let diff = (((b as usize) >> 6) << 4) | ((b as usize) & 15);
                let (hdr_w, hdr_nb) = unsafe { *FAST_HDR_LUT.get_unchecked(diff) };
                last_idx += diff as i32 + 1;
                if last_idx < 0 || last_idx >= MAX_ENTITIES as i32 {
                    bail!("eb ent_idx out of bounds");
                }
                if unsafe { out_end.offset_from(out_ptr) } >= 16 {
                    unsafe { put_bits64(&mut out_ptr, &mut accum, &mut nbits, hdr_w as u64, hdr_nb as u32) };
                } else {
                    bw.update_from_raw_parts(out_ptr, accum, nbits);
                    bw.write_bits_masked(hdr_w as u64, hdr_nb);
                    let p = bw.into_raw_parts();
                    out_ptr = p.0;
                    accum = p.1;
                    nbits = p.2;
                }
                (last_idx as usize, Some((b >> 4) & 3))
            } else if b < 224 {
                let diff = (b - 192) as u32;
                last_idx += diff as i32 + 1;
                if last_idx < 0 || last_idx >= MAX_ENTITIES as i32 {
                    bail!("eb ent_idx out of bounds");
                }
                let (code, code_bits) = encode_bit_var(diff);
                let val = code | (1u64 << code_bits);
                if unsafe { out_end.offset_from(out_ptr) } >= 16 {
                    unsafe { put_bits64(&mut out_ptr, &mut accum, &mut nbits, val, code_bits as u32 + 2) };
                } else {
                    bw.update_from_raw_parts(out_ptr, accum, nbits);
                    bw.write_bits_masked(val, code_bits + 2);
                    let p = bw.into_raw_parts();
                    out_ptr = p.0;
                    accum = p.1;
                    nbits = p.2;
                }
                (last_idx as usize, None)
            } else if b < 252 {
                let diff = (b - 224) as u32;
                last_idx += diff as i32 + 1;
                if last_idx < 0 || last_idx >= MAX_ENTITIES as i32 {
                    bail!("eb ent_idx out of bounds");
                }
                let (code, code_bits) = encode_bit_var(diff);
                let val = code | (3u64 << code_bits);
                if unsafe { out_end.offset_from(out_ptr) } >= 16 {
                    unsafe { put_bits64(&mut out_ptr, &mut accum, &mut nbits, val, code_bits as u32 + 2) };
                } else {
                    bw.update_from_raw_parts(out_ptr, accum, nbits);
                    bw.write_bits_masked(val, code_bits + 2);
                    let p = bw.into_raw_parts();
                    out_ptr = p.0;
                    accum = p.1;
                    nbits = p.2;
                }
                (last_idx as usize, None)
            } else if b == 253 || b == 255 {
                let utype = if b == 253 { 1u64 } else { 3u64 };
                let d = read_uvarint32_opt(self.ent_diff_ext, &mut ext_pos)
                    .ok_or_else(|| anyhow::anyhow!("eb ent_diff_ext EOF"))?;
                let diff = d + if b == 253 { 32 } else { 28 };
                last_idx += diff as i32 + 1;
                if last_idx < 0 || last_idx >= MAX_ENTITIES as i32 {
                    bail!("eb ent_idx out of bounds");
                }
                let (code, code_bits) = encode_bit_var(diff);
                let val = code | (utype << code_bits);
                if unsafe { out_end.offset_from(out_ptr) } >= 16 {
                    unsafe { put_bits64(&mut out_ptr, &mut accum, &mut nbits, val, code_bits as u32 + 2) };
                } else {
                    bw.update_from_raw_parts(out_ptr, accum, nbits);
                    bw.write_bits_masked(val, code_bits + 2);
                    let p = bw.into_raw_parts();
                    out_ptr = p.0;
                    accum = p.1;
                    nbits = p.2;
                }
                (last_idx as usize, None)
            } else {
                let utype = if b == 252 { 0u64 } else { 2u64 };
                let diff = read_uvarint32_opt(self.ent_diff_ext, &mut ext_pos)
                    .ok_or_else(|| anyhow::anyhow!("eb ent_diff_ext EOF"))?;
                if bop_pos >= self.blob_op_ext.len() {
                    bail!("eb blob_op_ext EOF");
                }
                let bop = self.blob_op_ext[bop_pos];
                bop_pos += 1;
                last_idx += diff as i32 + 1;
                if last_idx < 0 || last_idx >= MAX_ENTITIES as i32 {
                    bail!("eb ent_idx out of bounds");
                }
                let (code, code_bits) = encode_bit_var(diff);
                let val = code | (utype << code_bits);
                if unsafe { out_end.offset_from(out_ptr) } >= 16 {
                    unsafe { put_bits64(&mut out_ptr, &mut accum, &mut nbits, val, code_bits as u32 + 2) };
                } else {
                    bw.update_from_raw_parts(out_ptr, accum, nbits);
                    bw.write_bits_masked(val, code_bits + 2);
                    let p = bw.into_raw_parts();
                    out_ptr = p.0;
                    accum = p.1;
                    nbits = p.2;
                }
                (last_idx as usize, Some(bop))
            };

            let Some(op) = op_opt else {
                continue;
            };

            macro_rules! emit_word {
                ($v:expr, $nb:expr) => {
                    if unsafe { out_end.offset_from(out_ptr) } >= 16 {
                        unsafe { put_bits64(&mut out_ptr, &mut accum, &mut nbits, $v, $nb) };
                    } else {
                        bw.update_from_raw_parts(out_ptr, accum, nbits);
                        bw.write_bits_masked($v, $nb as u8);
                        let p = bw.into_raw_parts();
                        out_ptr = p.0;
                        accum = p.1;
                        nbits = p.2;
                    }
                };
            }

            if op < 2 {
                let s = op as usize;
                let ent = unsafe { self.ents.get_unchecked(ent_idx) };
                let bbits = ent.bits[s] as usize;
                if bbits == 0 {
                    bail!("eb SAME on uninitialized slot");
                }
                let nwords = (bbits + 63) >> 6;
                match nwords {
                    1 => {
                        emit_word!(ent.words[s][0], bbits as u32);
                    }
                    2 => {
                        let [w0, w1, _] = ent.words[s];
                        emit_word!(w0, 64);
                        emit_word!(w1, (bbits - 64) as u32);
                    }
                    3 => {
                        let [w0, w1, w2] = ent.words[s];
                        emit_word!(w0, 64);
                        emit_word!(w1, 64);
                        emit_word!(w2, (bbits - 128) as u32);
                    }
                    _ => {
                        let off = ent.spill_off[s] as usize;
                        if off + nwords > self.spill_pool.len() {
                            bail!("eb spill OOB");
                        }
                        for i in 0..nwords - 1 {
                            let w = unsafe { *self.spill_pool.get_unchecked(off + i) };
                            emit_word!(w, 64);
                        }
                        let w = unsafe { *self.spill_pool.get_unchecked(off + nwords - 1) };
                        emit_word!(w, (((bbits - 1) & 63) + 1) as u32);
                    }
                }
            } else if op < 4 {
                let s = (op - 2) as usize;
                let bbits = unsafe { self.ents.get_unchecked(ent_idx).bits[s] as usize };
                if bbits == 0 {
                    bail!("eb XOR_SAME on uninitialized slot");
                }
                let nwords = (bbits + 63) >> 6;
                match nwords {
                    1 => {
                        let rem_bits = bbits as u32;
                        let tail_mask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };
                        let d0 = next_sparse_delta!();
                        let ent = unsafe { self.ents.get_unchecked_mut(ent_idx) };
                        let cur0 = (ent.words[s][0] ^ d0) & tail_mask;
                        ent.words[s][0] = cur0;
                        emit_word!(cur0, rem_bits);
                    }
                    2 => {
                        let rem_bits = (bbits - 64) as u32;
                        let tail_mask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };
                        let d0 = next_sparse_delta!();
                        let d1 = next_sparse_delta!();
                        let ent = unsafe { self.ents.get_unchecked_mut(ent_idx) };
                        let cur0 = ent.words[s][0] ^ d0;
                        let cur1 = (ent.words[s][1] ^ d1) & tail_mask;
                        ent.words[s][0] = cur0;
                        ent.words[s][1] = cur1;
                        emit_word!(cur0, 64);
                        emit_word!(cur1, rem_bits);
                    }
                    3 => {
                        let rem_bits = (bbits - 128) as u32;
                        let tail_mask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };
                        let d0 = next_sparse_delta!();
                        let d1 = next_sparse_delta!();
                        let d2 = next_sparse_delta!();
                        let ent = unsafe { self.ents.get_unchecked_mut(ent_idx) };
                        let cur0 = ent.words[s][0] ^ d0;
                        let cur1 = ent.words[s][1] ^ d1;
                        let cur2 = (ent.words[s][2] ^ d2) & tail_mask;
                        ent.words[s] = [cur0, cur1, cur2];
                        emit_word!(cur0, 64);
                        emit_word!(cur1, 64);
                        emit_word!(cur2, rem_bits);
                    }
                    _ => {
                        let off = unsafe { self.ents.get_unchecked(ent_idx).spill_off[s] as usize };
                        if off + nwords > self.spill_pool.len() {
                            bail!("eb spill OOB");
                        }
                        for w in 0..nwords - 1 {
                            let d = next_sparse_delta!();
                            let cur = unsafe { *self.spill_pool.get_unchecked(off + w) ^ d };
                            unsafe { *self.spill_pool.get_unchecked_mut(off + w) = cur };
                            emit_word!(cur, 64);
                        }
                        let rem_bits = (((bbits - 1) & 63) + 1) as u32;
                        let tail_mask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };
                        let d = next_sparse_delta!();
                        let cur = unsafe { (*self.spill_pool.get_unchecked(off + nwords - 1) ^ d) & tail_mask };
                        unsafe { *self.spill_pool.get_unchecked_mut(off + nwords - 1) = cur };
                        emit_word!(cur, rem_bits);
                    }
                }
            } else if op < 8 {
                let bbits = read_uvarint32_opt(self.blob_lens, &mut len_pos)
                    .ok_or_else(|| anyhow::anyhow!("eb blob_lens EOF"))? as usize;
                if bbits == 0 || bbits > u16::MAX as usize {
                    bail!("eb bad bbits {}", bbits);
                }
                let nwords = (bbits + 63) >> 6;
                let rem_bits = (((bbits - 1) & 63) + 1) as u32;
                let tail_mask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };
                let src_s = ((op - 4) >> 1) as usize;
                let dst_s = ((op - 4) & 1) as usize;
                let old_bits = self.ents[ent_idx].bits[src_s] as usize;
                let old_nwords = (old_bits + 63) >> 6;
                let src_off = if old_nwords > 3 {
                    self.ents[ent_idx].spill_off[src_s] as usize
                } else {
                    0
                };
                let dst_off = if nwords > 3 {
                    self.alloc_spill(ent_idx, dst_s, nwords)
                } else {
                    0
                };
                for w in 0..nwords {
                    let is_last = w + 1 == nwords;
                    let tm = if is_last { tail_mask } else { u64::MAX };
                    let nb = if is_last { rem_bits } else { 64 };
                    let old_w = if w < old_nwords {
                        if old_nwords <= 3 {
                            self.ents[ent_idx].words[src_s][w]
                        } else {
                            self.spill_pool[src_off + w]
                        }
                    } else {
                        0
                    };
                    let d = next_sparse_delta!();
                    let cur_w = (old_w ^ d) & tm;
                    if nwords <= 3 {
                        self.ents[ent_idx].words[dst_s][w] = cur_w;
                    } else {
                        self.spill_pool[dst_off + w] = cur_w;
                    }
                    emit_word!(cur_w, nb);
                }
                self.ents[ent_idx].bits[dst_s] = bbits as u16;
            } else if op < 10 {
                let dst_s = (op - 8) as usize;
                let bbits = read_uvarint32_opt(self.blob_lens, &mut len_pos)
                    .ok_or_else(|| anyhow::anyhow!("eb blob_lens EOF"))? as usize;
                if bbits == 0 || bbits > u16::MAX as usize {
                    bail!("eb bad bbits {}", bbits);
                }
                let nbytes = (bbits + 7) >> 3;
                let nwords = (bbits + 63) >> 6;
                let rem_bytes = ((nbytes - 1) & 7) + 1;
                let rem_bits = (((bbits - 1) & 63) + 1) as u32;
                let tail_mask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };

                if unsafe { raw_ptr.add(nbytes) > raw_end } {
                    bail!("eb raw_payload EOF");
                }
                let dst_off = if nwords > 3 {
                    self.alloc_spill(ent_idx, dst_s, nwords)
                } else {
                    0
                };
                for w in 0..nwords - 1 {
                    let cur_w = unsafe { u64::from_le((raw_ptr as *const u64).read_unaligned()) };
                    raw_ptr = unsafe { raw_ptr.add(8) };
                    if nwords <= 3 {
                        self.ents[ent_idx].words[dst_s][w] = cur_w;
                    } else {
                        self.spill_pool[dst_off + w] = cur_w;
                    }
                    emit_word!(cur_w, 64);
                }
                let cur_w = if (raw_end as usize) - (raw_ptr as usize) >= 8 {
                    unsafe { u64::from_le((raw_ptr as *const u64).read_unaligned()) & tail_mask }
                } else {
                    let mut tmp = 0u64;
                    for bi in 0..rem_bytes {
                        tmp |= unsafe { (*raw_ptr.add(bi) as u64) << (bi * 8) };
                    }
                    tmp & tail_mask
                };
                raw_ptr = unsafe { raw_ptr.add(rem_bytes) };
                if nwords <= 3 {
                    self.ents[ent_idx].words[dst_s][nwords - 1] = cur_w;
                } else {
                    self.spill_pool[dst_off + nwords - 1] = cur_w;
                }
                emit_word!(cur_w, rem_bits);
                self.ents[ent_idx].bits[dst_s] = bbits as u16;
            } else {
                bail!("eb invalid blob op {}", op);
            }
        }

        bw.update_from_raw_parts(out_ptr, accum, nbits);

        if (fl & 32) == 0 {
            let tbits = read_uvarint32(self.pe_tails, &mut self.tail_pos)? as usize;
            if tbits > 0 {
                let tbytes = (tbits + 7) >> 3;
                if self.tail_pos + tbytes > self.pe_tails.len() {
                    bail!("eb pe_tails EOF");
                }
                bw.write_raw_bits_from_bytes(&self.pe_tails[self.tail_pos..self.tail_pos + tbytes], tbits);
                self.tail_pos += tbytes;
            }
        }

        self.op_pos = op_pos;
        self.ext_pos = ext_pos;
        self.bop_pos = bop_pos;
        self.len_pos = len_pos;
        self.mask_pos = unsafe { mask_ptr.offset_from(mask_base) as usize };
        self.xor_pos = unsafe { xor_ptr.offset_from(xor_base) as usize };
        self.raw_pos = unsafe { raw_ptr.offset_from(raw_base) as usize };

        let body_end = bw.bit_len();
        let len_bits = body_end - body_start;
        bw.patch_bits(len_patch_pos, len_bits as u64, 20);
        Ok(())
        }
    };
}

impl<'a> EntityBlobDecoder<'a> {
    #[cfg(target_arch = "x86_64")]
    define_eb_decoder_fn!(
        decode_message_ssse3,
        true,
        expand_sparse_word_ssse3,
        #[target_feature(enable = "ssse3")]
    );

    define_eb_decoder_fn!(decode_message_portable, false, expand_sparse_word_portable);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_pack_bools_and_sparse() {
        let bools: Vec<u8> = (0..137).map(|i| ((i * 7 + 3) % 5 == 0) as u8).collect();
        let packed = pack_bools(&bools);
        let mut unpacked = Vec::new();
        unpack_bools(&packed, bools.len(), &mut unpacked).unwrap();
        assert_eq!(unpacked, bools);

        let bytes: Vec<u8> = (0..259)
            .map(|i| if i % 4 == 1 { (i * 37) as u8 } else { 0 })
            .collect();
        let (masks, nz) = pack_sparse_bytes(&bytes);
        let mut out_sp = Vec::new();
        unpack_sparse(&masks, &nz, bytes.len(), &mut out_sp).unwrap();
        assert_eq!(out_sp, bytes);

        let mut out_port = vec![0u8; bytes.len() + 16];
        unpack_sparse_portable(&masks, &nz, &mut out_port).unwrap();
        assert_eq!(&out_port[..bytes.len()], bytes.as_slice());
    }
}
