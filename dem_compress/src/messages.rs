use std::collections::HashMap;

use anyhow::{bail, Result};

use crate::bitio::{FastBitReader, SliceBitWriter};
use crate::entity_blob::{EntityBlobDecoder, EntityBlobEncoder, EntityBlobStreams};
use crate::headers::{read_svarint32, read_uvarint32, write_svarint32, write_uvarint32};
use crate::packet_entities::{
    build_templates, decode_templates, scan_packet_entities_pass1, CompiledTemplates, EntityArena,
    PacketEntitiesDecoder, PacketEntitiesEncoder,
};
use crate::schema::DemoSchema;

#[inline]
fn skip_bit_coord(br: &mut FastBitReader) -> Result<()> {
    let hi = br.read_bit()?;
    let hf = br.read_bit()?;
    if hi || hf {
        br.skip_bits(1)?;
        if hi {
            br.skip_bits(14)?;
        }
        if hf {
            br.skip_bits(5)?;
        }
    }
    Ok(())
}

#[inline]
fn log2_u16(n: u16) -> u8 {
    (15u32.saturating_sub(n.leading_zeros())) as u8
}

/// Skips one message body (starting right after the 6-bit `mtype`), returning `Ok(())` on success.
pub fn skip_message_body(br: &mut FastBitReader, mtype: u8, proto: u32) -> Result<()> {
    match mtype {
        0 => {}
        2 => {
            br.skip_bits(32)?;
            let _ = br.read_cstr_bytes()?;
            br.skip_bits(1)?;
        }
        3 => br.skip_bits(64)?,
        4 => {
            let _ = br.read_cstr_bytes()?;
        }
        5 => {
            let cnt = br.read_u8()?;
            for _ in 0..cnt {
                let _ = br.read_cstr_bytes()?;
                let _ = br.read_cstr_bytes()?;
            }
        }
        6 => br.skip_bits(40)?,
        7 => {
            let _ = br.read_cstr_bytes()?;
        }
        8 => {
            br.skip_bits(16 + 32 + 1 + 1 + 32 + 16)?;
            br.skip_bits(if proto > 17 { 128 } else { 32 })?;
            br.skip_bits(8 + 8 + 32)?;
            for _ in 0..5 {
                let _ = br.read_cstr_bytes()?;
            }
            if proto > 15 {
                br.skip_bits(1)?;
            }
        }
        10 => {
            let cnt = br.read_u16()?;
            let create = br.read_bit()?;
            if !create {
                let bits = log2_u16(cnt) + 1;
                for _ in 0..cnt {
                    br.skip_bits(bits as usize)?;
                    let _ = br.read_cstr_bytes()?;
                    let _ = br.read_cstr_bytes()?;
                }
            }
        }
        11 => br.skip_bits(1)?,
        12 => {
            let _ = br.read_cstr_bytes()?;
            let max_e = br.read_u16()?;
            let ebits = log2_u16(max_e) + 1;
            br.skip_bits(ebits as usize)?;
            let len = if proto > 23 {
                br.read_varint32_with_len()?.0
            } else {
                br.read_bits(20)? as u32
            };
            if br.read_bit()? {
                br.skip_bits(16)?;
            }
            br.skip_bits(1)?;
            br.skip_bits(len as usize)?;
        }
        13 => {
            br.skip_bits(5)?;
            if br.read_bit()? {
                br.skip_bits(16)?;
            }
            let len = br.read_bits(20)? as usize;
            br.skip_bits(len)?;
        }
        14 => {
            let _ = br.read_cstr_bytes()?;
            let q = br.read_u8()?;
            if q == 255 {
                br.skip_bits(16)?;
            }
        }
        15 => {
            br.skip_bits(16)?;
            let len = br.read_u16()? as usize;
            br.skip_bits(len)?;
        }
        17 => {
            let rel = br.read_bit()?;
            if !rel {
                br.skip_bits(8)?;
            }
            let len = if rel {
                br.read_u8()? as usize
            } else {
                br.read_u16()? as usize
            };
            br.skip_bits(len)?;
        }
        18 => br.skip_bits(11)?,
        19 => br.skip_bits(49)?,
        21 => {
            let hx = br.read_bit()?;
            let hy = br.read_bit()?;
            let hz = br.read_bit()?;
            if hx {
                skip_bit_coord(br)?;
            }
            if hy {
                skip_bit_coord(br)?;
            }
            if hz {
                skip_bit_coord(br)?;
            }
            br.skip_bits(9)?;
            if br.read_bit()? {
                br.skip_bits(24)?;
            }
            br.skip_bits(1)?;
        }
        23 => {
            br.skip_bits(8)?;
            let len = br.read_bits(11)? as usize;
            br.skip_bits(len)?;
        }
        24 => {
            br.skip_bits(20)?;
            let len = br.read_bits(11)? as usize;
            br.skip_bits(len)?;
        }
        25 => {
            let len = br.read_bits(11)? as usize;
            br.skip_bits(len)?;
        }
        26 => {
            br.skip_bits(11)?;
            if br.read_bit()? {
                br.skip_bits(32)?;
            }
            br.skip_bits(1 + 11)?;
            let len = br.read_bits(20)? as usize;
            br.skip_bits(1)?;
            br.skip_bits(len)?;
        }
        27 => {
            br.skip_bits(8)?;
            let len = if proto > 23 {
                br.read_varint32_with_len()?.0 as usize
            } else {
                br.read_bits(17)? as usize
            };
            br.skip_bits(len)?;
        }
        28 => br.skip_bits(if proto > 22 { 14 } else { 13 })?,
        29 => {
            br.skip_bits(16)?;
            let len = br.read_u16()? as usize;
            br.skip_bits(len * 8)?;
        }
        30 => {
            br.skip_bits(9)?;
            let len = br.read_bits(20)? as usize;
            br.skip_bits(len)?;
        }
        31 => {
            br.skip_bits(32)?;
            let _ = br.read_cstr_bytes()?;
        }
        32 => {
            let len = br.read_u32()? as usize;
            br.skip_bits(len * 8)?;
        }
        _ => bail!("unknown mtype {}", mtype),
    }
    Ok(())
}

pub fn scan_payload_for_entities(
    pay: &[u8],
    proto: u32,
    schema: &DemoSchema,
    entity_class: &mut [u16; 2048],
    mut tpl_counts: Option<&mut HashMap<(u16, Vec<u16>), u32>>,
) -> Result<()> {
    let saved = *entity_class;
    let res = (|| -> Result<()> {
        let mut br = FastBitReader::new(pay);
        while br.bits_left() > 6 {
            let mt = br.read_bits(6)? as u8;
            if mt == 26 {
                scan_packet_entities_pass1(
                    &mut br,
                    schema,
                    entity_class,
                    tpl_counts.as_deref_mut(),
                )?;
            } else {
                skip_message_body(&mut br, mt, proto)?;
            }
        }
        Ok(())
    })();
    if res.is_err() {
        *entity_class = saved;
    }
    res
}

#[derive(Default)]
pub struct NetTickStreams {
    pub flags: Vec<u8>,
    pub vals: Vec<u8>,
}

struct NetTickEncoder {
    prev_tick: u32,
    prev_ft: u16,
    prev_sd: u16,
    pub streams: NetTickStreams,
}

impl NetTickEncoder {
    fn new() -> Self {
        Self {
            prev_tick: 0,
            prev_ft: 0,
            prev_sd: 0,
            streams: NetTickStreams::default(),
        }
    }

    #[inline]
    fn push(&mut self, br: &mut FastBitReader) -> Result<()> {
        let tick = br.read_u32()?;
        let ft = br.read_u16()?;
        let sd = br.read_u16()?;
        let mut f = 0u8;
        let dt = tick.wrapping_sub(self.prev_tick) as i32;
        if dt == 1 {
            f |= 1;
        } else {
            write_svarint32(&mut self.streams.vals, dt);
        }
        if ft == self.prev_ft {
            f |= 2;
        } else {
            let d = ft.wrapping_sub(self.prev_ft) as i16 as i32;
            write_svarint32(&mut self.streams.vals, d);
        }
        if sd == self.prev_sd {
            f |= 4;
        } else {
            let d = sd.wrapping_sub(self.prev_sd) as i16 as i32;
            write_svarint32(&mut self.streams.vals, d);
        }
        self.prev_tick = tick;
        self.prev_ft = ft;
        self.prev_sd = sd;
        self.streams.flags.push(f);
        Ok(())
    }
}

struct NetTickDecoder<'a> {
    flags: &'a [u8],
    vals: &'a [u8],
    fpos: usize,
    vpos: usize,
    prev_tick: u32,
    prev_ft: u16,
    prev_sd: u16,
}

impl<'a> NetTickDecoder<'a> {
    fn new(flags: &'a [u8], vals: &'a [u8]) -> Self {
        Self {
            flags,
            vals,
            fpos: 0,
            vpos: 0,
            prev_tick: 0,
            prev_ft: 0,
            prev_sd: 0,
        }
    }

    #[inline(always)]
    fn decode_next(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        if self.fpos >= self.flags.len() {
            bail!("NetTick flags EOF");
        }
        let f = self.flags[self.fpos];
        self.fpos += 1;
        let tick = if (f & 1) != 0 {
            self.prev_tick.wrapping_add(1)
        } else {
            let dt = read_svarint32(self.vals, &mut self.vpos)?;
            self.prev_tick.wrapping_add(dt as u32)
        };
        let ft = if (f & 2) != 0 {
            self.prev_ft
        } else {
            let d = read_svarint32(self.vals, &mut self.vpos)?;
            self.prev_ft.wrapping_add(d as u16)
        };
        let sd = if (f & 4) != 0 {
            self.prev_sd
        } else {
            let d = read_svarint32(self.vals, &mut self.vpos)?;
            self.prev_sd.wrapping_add(d as u16)
        };
        self.prev_tick = tick;
        self.prev_ft = ft;
        self.prev_sd = sd;
        bw.write_u32(tick);
        bw.write_u32((ft as u32) | ((sd as u32) << 16));
        Ok(())
    }
}

#[derive(Default)]
pub struct MessageStreams {
    pub shape: Vec<u8>,
    pub shape_ext: Vec<u8>,
    pub nt_flags: Vec<u8>,
    pub nt_vals: Vec<u8>,
    pub voice_raw: Vec<u8>,
    pub sounds: Vec<u8>,
    pub tempent: Vec<u8>,
    pub other_msgs: Vec<u8>,
    pub tail_byte: Vec<u8>,
    pub raw_fallback: Vec<u8>,
}

pub struct ChunkMessageEncoder<'a> {
    pub proto: u32,
    pub pe: PacketEntitiesEncoder<'a>,
    nt: NetTickEncoder,
    pub msg_streams: MessageStreams,
    pub tpl_dict_bytes: Vec<u8>,
    msg_types_scratch: Vec<u8>,
}

impl<'a> ChunkMessageEncoder<'a> {
    pub fn new(
        proto: u32,
        schema: &'a DemoSchema,
        tpl_lookup: &'a [HashMap<Vec<u16>, u8>],
        tpl_dict_bytes: Vec<u8>,
        arena: EntityArena,
        use_d2: bool,
        f32_shuf: bool,
    ) -> Self {
        Self {
            proto,
            pe: PacketEntitiesEncoder::new(schema, tpl_lookup, arena, use_d2, f32_shuf),
            nt: NetTickEncoder::new(),
            msg_streams: MessageStreams::default(),
            tpl_dict_bytes,
            msg_types_scratch: Vec::with_capacity(16),
        }
    }

    pub fn build_templates_for_chunk(
        schema: &DemoSchema,
        proto: u32,
        cmd2_payloads: &[&[u8]],
        start_classes: &[u16; 2048],
    ) -> (CompiledTemplates, Vec<HashMap<Vec<u16>, u8>>, Vec<u8>) {
        let mut cls_state = *start_classes;
        let mut counts: HashMap<(u16, Vec<u16>), u32> = HashMap::new();
        for pay in cmd2_payloads {
            let _ = scan_payload_for_entities(pay, proto, schema, &mut cls_state, Some(&mut counts));
        }
        build_templates(schema, counts)
    }

    pub fn push_cmd2_payload(&mut self, pay: &[u8]) {
        let pe_cp = self.pe.checkpoint();
        let saved_classes = self.pe.arena.entity_class;
        let nt_cp = (
            self.nt.prev_tick,
            self.nt.prev_ft,
            self.nt.prev_sd,
            self.nt.streams.flags.len(),
            self.nt.streams.vals.len(),
        );
        let msg_cp = (
            self.msg_streams.voice_raw.len(),
            self.msg_streams.sounds.len(),
            self.msg_streams.tempent.len(),
            self.msg_streams.other_msgs.len(),
        );

        if self.try_push_cmd2_payload(pay).is_err() {
            self.pe.rollback(pe_cp);
            self.pe.arena.entity_class = saved_classes;
            self.nt.prev_tick = nt_cp.0;
            self.nt.prev_ft = nt_cp.1;
            self.nt.prev_sd = nt_cp.2;
            self.nt.streams.flags.truncate(nt_cp.3);
            self.nt.streams.vals.truncate(nt_cp.4);
            self.msg_streams.voice_raw.truncate(msg_cp.0);
            self.msg_streams.sounds.truncate(msg_cp.1);
            self.msg_streams.tempent.truncate(msg_cp.2);
            self.msg_streams.other_msgs.truncate(msg_cp.3);

            self.msg_streams.shape.push(255);
            write_uvarint32(&mut self.msg_streams.raw_fallback, pay.len() as u32);
            self.msg_streams.raw_fallback.extend_from_slice(pay);
        }
    }

    fn try_push_cmd2_payload(&mut self, pay: &[u8]) -> Result<()> {
        let mut br = FastBitReader::new(pay);
        self.msg_types_scratch.clear();
        while br.bits_left() > 6 {
            let mt = br.read_bits(6)? as u8;
            self.msg_types_scratch.push(mt);
            match mt {
                0 => {}
                3 => self.nt.push(&mut br)?,
                26 => self.pe.encode_message(&mut br)?,
                15 => {
                    let hdr = br.read_u16()?;
                    let len = br.read_u16()?;
                    self.msg_streams.voice_raw.extend_from_slice(&hdr.to_le_bytes());
                    self.msg_streams.voice_raw.extend_from_slice(&len.to_le_bytes());
                    br.read_raw_bits_to_bytes(len as usize, &mut self.msg_streams.voice_raw)?;
                }
                17 => {
                    let body_start = br.pos();
                    skip_message_body(&mut br, 17, self.proto)?;
                    let nbits = br.pos() - body_start;
                    br.set_pos(body_start)?;
                    write_uvarint32(&mut self.msg_streams.sounds, nbits as u32);
                    br.read_raw_bits_to_bytes(nbits, &mut self.msg_streams.sounds)?;
                }
                27 => {
                    let body_start = br.pos();
                    skip_message_body(&mut br, 27, self.proto)?;
                    let nbits = br.pos() - body_start;
                    br.set_pos(body_start)?;
                    write_uvarint32(&mut self.msg_streams.tempent, nbits as u32);
                    br.read_raw_bits_to_bytes(nbits, &mut self.msg_streams.tempent)?;
                }
                _ => {
                    let body_start = br.pos();
                    skip_message_body(&mut br, mt, self.proto)?;
                    let nbits = br.pos() - body_start;
                    br.set_pos(body_start)?;
                    write_uvarint32(&mut self.msg_streams.other_msgs, nbits as u32);
                    br.read_raw_bits_to_bytes(nbits, &mut self.msg_streams.other_msgs)?;
                }
            }
        }
        let rem = br.bits_left();
        debug_assert!(rem <= 6);
        let tail_val = br.read_bits(rem as u8)? as u8;
        self.msg_streams.tail_byte.push((1u8 << rem) | tail_val);

        let shape_code = match self.msg_types_scratch.as_slice() {
            [3, 26] => 0,
            [26] => 1,
            [3, 26, 27] => 2,
            [3, 17, 26] => 3,
            [3, 26, 17] => 4,
            [3, 25, 26] => 5,
            [3, 13, 26] => 6,
            [3, 26, 0] => 7,
            [3, 26, 17, 27] => 8,
            [3, 17, 26, 27] => 9,
            [3] => 10,
            _ => 254,
        };
        self.msg_streams.shape.push(shape_code);
        if shape_code == 254 {
            write_uvarint32(
                &mut self.msg_streams.shape_ext,
                self.msg_types_scratch.len() as u32,
            );
            self.msg_streams
                .shape_ext
                .extend_from_slice(&self.msg_types_scratch);
        }
        Ok(())
    }

    pub fn finish(
        mut self,
    ) -> (
        MessageStreams,
        crate::packet_entities::PacketEntitiesStreams,
        Vec<u8>,
    ) {
        self.msg_streams.nt_flags = self.nt.streams.flags;
        self.msg_streams.nt_vals = self.nt.streams.vals;
        if self.pe.f32_shuf {
            self.pe.streams.f32_raw.extend_from_slice(&[0u8; 4]);
        } else {
            self.pe.streams.f32_1.extend_from_slice(&[0u8; 4]);
        }
        (self.msg_streams, self.pe.streams, self.tpl_dict_bytes)
    }
}

#[inline]
fn encode_non_pe_msg(
    br: &mut FastBitReader,
    mt: u8,
    proto: u32,
    nt: &mut NetTickEncoder,
    ms: &mut MessageStreams,
) -> Result<()> {
    match mt {
        0 => {}
        3 => nt.push(br)?,
        15 => {
            let hdr = br.read_u16()?;
            let len = br.read_u16()?;
            ms.voice_raw.extend_from_slice(&hdr.to_le_bytes());
            ms.voice_raw.extend_from_slice(&len.to_le_bytes());
            br.read_raw_bits_to_bytes(len as usize, &mut ms.voice_raw)?;
        }
        17 => {
            let body_start = br.pos();
            skip_message_body(br, 17, proto)?;
            let nbits = br.pos() - body_start;
            br.set_pos(body_start)?;
            write_uvarint32(&mut ms.sounds, nbits as u32);
            br.read_raw_bits_to_bytes(nbits, &mut ms.sounds)?;
        }
        27 => {
            let body_start = br.pos();
            skip_message_body(br, 27, proto)?;
            let nbits = br.pos() - body_start;
            br.set_pos(body_start)?;
            write_uvarint32(&mut ms.tempent, nbits as u32);
            br.read_raw_bits_to_bytes(nbits, &mut ms.tempent)?;
        }
        _ => {
            let body_start = br.pos();
            skip_message_body(br, mt, proto)?;
            let nbits = br.pos() - body_start;
            br.set_pos(body_start)?;
            write_uvarint32(&mut ms.other_msgs, nbits as u32);
            br.read_raw_bits_to_bytes(nbits, &mut ms.other_msgs)?;
        }
    }
    Ok(())
}

#[inline]
fn finish_msg_shape_and_tail(
    br: &mut FastBitReader,
    ms: &mut MessageStreams,
    msg_types_scratch: &[u8],
) -> Result<()> {
    let rem = br.bits_left();
    debug_assert!(rem <= 6);
    let tail_val = br.read_bits(rem as u8)? as u8;
    ms.tail_byte.push((1u8 << rem) | tail_val);

    let shape_code = match msg_types_scratch {
        [3, 26] => 0,
        [26] => 1,
        [3, 26, 27] => 2,
        [3, 17, 26] => 3,
        [3, 26, 17] => 4,
        [3, 25, 26] => 5,
        [3, 13, 26] => 6,
        [3, 26, 0] => 7,
        [3, 26, 17, 27] => 8,
        [3, 17, 26, 27] => 9,
        [3] => 10,
        _ => 254,
    };
    ms.shape.push(shape_code);
    if shape_code == 254 {
        write_uvarint32(&mut ms.shape_ext, msg_types_scratch.len() as u32);
        ms.shape_ext.extend_from_slice(msg_types_scratch);
    }
    Ok(())
}

pub struct BlobMessageEncoder<'a> {
    pub proto: u32,
    pub schema: &'a DemoSchema,
    pub entity_class: [u16; 2048],
    pub eb: EntityBlobEncoder,
    nt: NetTickEncoder,
    pub msg_streams: MessageStreams,
    msg_types_scratch: Vec<u8>,
}

impl<'a> BlobMessageEncoder<'a> {
    pub fn new(proto: u32, schema: &'a DemoSchema, start_classes: [u16; 2048]) -> Self {
        Self {
            proto,
            schema,
            entity_class: start_classes,
            eb: EntityBlobEncoder::new(),
            nt: NetTickEncoder::new(),
            msg_streams: MessageStreams::default(),
            msg_types_scratch: Vec::with_capacity(16),
        }
    }

    pub fn push_cmd2_payload(&mut self, pay: &[u8]) {
        let eb_cp = self.eb.checkpoint();
        let saved_classes = self.entity_class;
        let nt_cp = (
            self.nt.prev_tick,
            self.nt.prev_ft,
            self.nt.prev_sd,
            self.nt.streams.flags.len(),
            self.nt.streams.vals.len(),
        );
        let msg_cp = (
            self.msg_streams.voice_raw.len(),
            self.msg_streams.sounds.len(),
            self.msg_streams.tempent.len(),
            self.msg_streams.other_msgs.len(),
        );

        if self.try_push_cmd2_payload(pay).is_err() {
            self.eb.rollback(eb_cp);
            self.entity_class = saved_classes;
            self.nt.prev_tick = nt_cp.0;
            self.nt.prev_ft = nt_cp.1;
            self.nt.prev_sd = nt_cp.2;
            self.nt.streams.flags.truncate(nt_cp.3);
            self.nt.streams.vals.truncate(nt_cp.4);
            self.msg_streams.voice_raw.truncate(msg_cp.0);
            self.msg_streams.sounds.truncate(msg_cp.1);
            self.msg_streams.tempent.truncate(msg_cp.2);
            self.msg_streams.other_msgs.truncate(msg_cp.3);

            self.msg_streams.shape.push(255);
            write_uvarint32(&mut self.msg_streams.raw_fallback, pay.len() as u32);
            self.msg_streams.raw_fallback.extend_from_slice(pay);
        } else {
            self.eb.commit_frame();
        }
    }

    fn try_push_cmd2_payload(&mut self, pay: &[u8]) -> Result<()> {
        let mut br = FastBitReader::new(pay);
        self.msg_types_scratch.clear();
        while br.bits_left() > 6 {
            let mt = br.read_bits(6)? as u8;
            self.msg_types_scratch.push(mt);
            if mt == 26 {
                self.eb
                    .encode_message(&mut br, self.schema, &mut self.entity_class)?;
            } else {
                encode_non_pe_msg(&mut br, mt, self.proto, &mut self.nt, &mut self.msg_streams)?;
            }
        }
        finish_msg_shape_and_tail(&mut br, &mut self.msg_streams, &self.msg_types_scratch)
    }

    pub fn finish(mut self) -> (MessageStreams, EntityBlobStreams) {
        self.msg_streams.nt_flags = self.nt.streams.flags;
        self.msg_streams.nt_vals = self.nt.streams.vals;
        (self.msg_streams, self.eb.streams)
    }
}

pub struct ChunkMessageDecoder<'a> {
    pub pe: PacketEntitiesDecoder<'a>,
    nt: NetTickDecoder<'a>,
    shape: &'a [u8],
    shape_ext: &'a [u8],
    voice_raw: &'a [u8],
    sounds: &'a [u8],
    tempent: &'a [u8],
    other_msgs: &'a [u8],
    tail_byte: &'a [u8],
    raw_fallback: &'a [u8],

    sh_pos: usize,
    she_pos: usize,
    vr_pos: usize,
    snd_pos: usize,
    te_pos: usize,
    oth_pos: usize,
    tb_pos: usize,
    rf_pos: usize,
}

impl<'a> ChunkMessageDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        schema: &'a DemoSchema,
        templates: &'a CompiledTemplates,
        arena: EntityArena,
        use_d2: bool,
        f32_shuf: bool,
        // msg slices
        shape: &'a [u8],
        shape_ext: &'a [u8],
        nt_flags: &'a [u8],
        nt_vals: &'a [u8],
        voice_raw: &'a [u8],
        sounds: &'a [u8],
        tempent: &'a [u8],
        other_msgs: &'a [u8],
        tail_byte: &'a [u8],
        raw_fallback: &'a [u8],
        // pe slices (19)
        pe_msg_hdr: &'a [u8],
        pe_ent_ctrl: &'a [u8],
        pe_ent_ovf: &'a [u8],
        pe_enter: &'a [u8],
        pe_removed: &'a [u8],
        pe_prop_pat: &'a [u8],
        pe_custom_props: &'a [u8],
        pe_res_bool: &'a [u8],
        pe_res_small: &'a [u8],
        pe_res_small_ovf: &'a [u8],
        pe_res_coord: &'a [u8],
        pe_res_coord_ovf: &'a [u8],
        pe_f32_0: &'a [u8],
        pe_f32_1: &'a [u8],
        pe_f32_raw: &'a [u8],
        pe_strings: &'a [u8],
        pe_misc_bits: &'a [u8],
        pe_noncanon: &'a [u8],
        pe_extra_bits: &'a [u8],
    ) -> Self {
        let pe = PacketEntitiesDecoder::new(
            schema,
            templates,
            arena,
            use_d2,
            f32_shuf,
            pe_msg_hdr,
            pe_ent_ctrl,
            pe_ent_ovf,
            pe_enter,
            pe_removed,
            pe_prop_pat,
            pe_custom_props,
            pe_res_bool,
            pe_res_small,
            pe_res_small_ovf,
            pe_res_coord,
            pe_res_coord_ovf,
            pe_f32_0,
            pe_f32_1,
            pe_f32_raw,
            pe_strings,
            pe_misc_bits,
            pe_noncanon,
            pe_extra_bits,
        );
        let nt = NetTickDecoder::new(nt_flags, nt_vals);
        Self {
            pe,
            nt,
            shape,
            shape_ext,
            voice_raw,
            sounds,
            tempent,
            other_msgs,
            tail_byte,
            raw_fallback,
            sh_pos: 0,
            she_pos: 0,
            vr_pos: 0,
            snd_pos: 0,
            te_pos: 0,
            oth_pos: 0,
            tb_pos: 0,
            rf_pos: 0,
        }
    }

    #[inline]
    pub fn decode_cmd2_payload<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        out_slice: &mut [u8],
    ) -> Result<usize> {
        if self.sh_pos >= self.shape.len() {
            bail!("msg shape EOF");
        }
        let sc = self.shape[self.sh_pos];
        self.sh_pos += 1;
        if sc == 255 {
            let len = read_uvarint32(self.raw_fallback, &mut self.rf_pos)? as usize;
            if self.rf_pos + len > self.raw_fallback.len() || len > out_slice.len() {
                bail!("msg raw_fallback EOF");
            }
            out_slice[..len].copy_from_slice(&self.raw_fallback[self.rf_pos..self.rf_pos + len]);
            self.rf_pos += len;
            return Ok(len);
        }

        let mut bw = SliceBitWriter::new(out_slice);
        if sc == 0 {
            bw.write_bits_masked(3, 6);
            self.nt.decode_next(&mut bw)?;
            bw.write_bits_masked(26, 6);
            self.pe.decode_message::<USE_D2, F32_SHUF>(&mut bw)?;
            self.write_tail(&mut bw)?;
            return bw.finish_len();
        }
        if sc == 1 {
            bw.write_bits_masked(26, 6);
            self.pe.decode_message::<USE_D2, F32_SHUF>(&mut bw)?;
            self.write_tail(&mut bw)?;
            return bw.finish_len();
        }
        let static_seq: &[u8] = match sc {
            2 => &[3, 26, 27],
            3 => &[3, 17, 26],
            4 => &[3, 26, 17],
            5 => &[3, 25, 26],
            6 => &[3, 13, 26],
            7 => &[3, 26, 0],
            8 => &[3, 26, 17, 27],
            9 => &[3, 17, 26, 27],
            10 => &[3],
            254 => {
                let cnt = read_uvarint32(self.shape_ext, &mut self.she_pos)? as usize;
                if self.she_pos + cnt > self.shape_ext.len() {
                    bail!("msg shape_ext EOF");
                }
                let end = self.she_pos + cnt;
                let mut i = self.she_pos;
                self.she_pos = end;
                while i < end {
                    let mt = self.shape_ext[i];
                    i += 1;
                    self.decode_one_msg::<USE_D2, F32_SHUF>(&mut bw, mt)?;
                }
                self.write_tail(&mut bw)?;
                return bw.finish_len();
            }
            _ => bail!("unknown shape code {}", sc),
        };

        for &mt in static_seq {
            self.decode_one_msg::<USE_D2, F32_SHUF>(&mut bw, mt)?;
        }
        self.write_tail(&mut bw)?;
        bw.finish_len()
    }

    #[inline(always)]
    fn write_tail(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        if self.tb_pos >= self.tail_byte.len() {
            bail!("msg tail EOF");
        }
        let tb = self.tail_byte[self.tb_pos];
        self.tb_pos += 1;
        let rem = 7 - tb.leading_zeros() as u8;
        if rem > 0 {
            let tv = tb & ((1u8 << rem) - 1);
            bw.write_bits(tv as u64, rem);
        }
        Ok(())
    }

    #[inline(always)]
    fn decode_one_msg<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        mt: u8,
    ) -> Result<()> {
        bw.write_bits(mt as u64, 6);
        match mt {
            0 => Ok(()),
            3 => self.nt.decode_next(bw),
            26 => self.pe.decode_message::<USE_D2, F32_SHUF>(bw),
            15 => {
                if self.vr_pos + 4 > self.voice_raw.len() {
                    bail!("voice_raw hdr EOF");
                }
                let hdr = u16::from_le_bytes(
                    self.voice_raw[self.vr_pos..self.vr_pos + 2]
                        .try_into()
                        .unwrap(),
                );
                let len = u16::from_le_bytes(
                    self.voice_raw[self.vr_pos + 2..self.vr_pos + 4]
                        .try_into()
                        .unwrap(),
                );
                self.vr_pos += 4;
                let nbytes = (len as usize + 7) >> 3;
                if self.vr_pos + nbytes > self.voice_raw.len() {
                    bail!("voice_raw data EOF");
                }
                bw.write_u16(hdr);
                bw.write_u16(len);
                bw.write_raw_bits_from_bytes(
                    &self.voice_raw[self.vr_pos..self.vr_pos + nbytes],
                    len as usize,
                );
                self.vr_pos += nbytes;
                Ok(())
            }
            17 => {
                let nbits = read_uvarint32(self.sounds, &mut self.snd_pos)? as usize;
                let nbytes = (nbits + 7) >> 3;
                if self.snd_pos + nbytes > self.sounds.len() {
                    bail!("sounds EOF");
                }
                bw.write_raw_bits_from_bytes(&self.sounds[self.snd_pos..self.snd_pos + nbytes], nbits);
                self.snd_pos += nbytes;
                Ok(())
            }
            27 => {
                let nbits = read_uvarint32(self.tempent, &mut self.te_pos)? as usize;
                let nbytes = (nbits + 7) >> 3;
                if self.te_pos + nbytes > self.tempent.len() {
                    bail!("tempent EOF");
                }
                bw.write_raw_bits_from_bytes(
                    &self.tempent[self.te_pos..self.te_pos + nbytes],
                    nbits,
                );
                self.te_pos += nbytes;
                Ok(())
            }
            _ => {
                let nbits = read_uvarint32(self.other_msgs, &mut self.oth_pos)? as usize;
                let nbytes = (nbits + 7) >> 3;
                if self.oth_pos + nbytes > self.other_msgs.len() {
                    bail!("other_msgs EOF");
                }
                bw.write_raw_bits_from_bytes(
                    &self.other_msgs[self.oth_pos..self.oth_pos + nbytes],
                    nbits,
                );
                self.oth_pos += nbytes;
                Ok(())
            }
        }
    }
}

pub struct BlobMessageDecoder<'a> {
    eb: EntityBlobDecoder<'a>,
    nt: NetTickDecoder<'a>,
    shape: &'a [u8],
    shape_ext: &'a [u8],
    voice_raw: &'a [u8],
    sounds: &'a [u8],
    tempent: &'a [u8],
    other_msgs: &'a [u8],
    tail_byte: &'a [u8],
    raw_fallback: &'a [u8],

    sh_pos: usize,
    she_pos: usize,
    vr_pos: usize,
    snd_pos: usize,
    te_pos: usize,
    oth_pos: usize,
    tb_pos: usize,
    rf_pos: usize,
}

impl<'a> BlobMessageDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        shape: &'a [u8],
        shape_ext: &'a [u8],
        nt_flags: &'a [u8],
        nt_vals: &'a [u8],
        voice_raw: &'a [u8],
        sounds: &'a [u8],
        tempent: &'a [u8],
        other_msgs: &'a [u8],
        tail_byte: &'a [u8],
        raw_fallback: &'a [u8],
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
            eb: EntityBlobDecoder::new(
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
            ),
            nt: NetTickDecoder::new(nt_flags, nt_vals),
            shape,
            shape_ext,
            voice_raw,
            sounds,
            tempent,
            other_msgs,
            tail_byte,
            raw_fallback,
            sh_pos: 0,
            she_pos: 0,
            vr_pos: 0,
            snd_pos: 0,
            te_pos: 0,
            oth_pos: 0,
            tb_pos: 0,
            rf_pos: 0,
        }
    }

    #[inline]
    pub fn decode_cmd2_payload(&mut self, out_slice: &mut [u8]) -> Result<usize> {
        if self.sh_pos >= self.shape.len() {
            bail!("blob msg shape EOF");
        }
        let sc = self.shape[self.sh_pos];
        self.sh_pos += 1;
        if sc == 255 {
            let len = read_uvarint32(self.raw_fallback, &mut self.rf_pos)? as usize;
            if self.rf_pos + len > self.raw_fallback.len() || len > out_slice.len() {
                bail!("blob msg raw_fallback EOF");
            }
            out_slice[..len].copy_from_slice(&self.raw_fallback[self.rf_pos..self.rf_pos + len]);
            self.rf_pos += len;
            return Ok(len);
        }

        let mut bw = SliceBitWriter::new(out_slice);
        if sc == 0 {
            bw.write_bits_masked(3, 6);
            self.nt.decode_next(&mut bw)?;
            bw.write_bits_masked(26, 6);
            self.eb.decode_message(&mut bw)?;
            self.write_tail(&mut bw)?;
            return bw.finish_len();
        }
        if sc == 1 {
            bw.write_bits_masked(26, 6);
            self.eb.decode_message(&mut bw)?;
            self.write_tail(&mut bw)?;
            return bw.finish_len();
        }
        let static_seq: &[u8] = match sc {
            2 => &[3, 26, 27],
            3 => &[3, 17, 26],
            4 => &[3, 26, 17],
            5 => &[3, 25, 26],
            6 => &[3, 13, 26],
            7 => &[3, 26, 0],
            8 => &[3, 26, 17, 27],
            9 => &[3, 17, 26, 27],
            10 => &[3],
            254 => {
                let cnt = read_uvarint32(self.shape_ext, &mut self.she_pos)? as usize;
                if self.she_pos + cnt > self.shape_ext.len() {
                    bail!("blob msg shape_ext EOF");
                }
                let end = self.she_pos + cnt;
                let mut i = self.she_pos;
                self.she_pos = end;
                while i < end {
                    let mt = self.shape_ext[i];
                    i += 1;
                    self.decode_one_msg(&mut bw, mt)?;
                }
                self.write_tail(&mut bw)?;
                return bw.finish_len();
            }
            _ => bail!("unknown blob shape code {}", sc),
        };

        for &mt in static_seq {
            self.decode_one_msg(&mut bw, mt)?;
        }
        self.write_tail(&mut bw)?;
        bw.finish_len()
    }

    #[inline(always)]
    fn write_tail(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        if self.tb_pos >= self.tail_byte.len() {
            bail!("blob msg tail EOF");
        }
        let tb = self.tail_byte[self.tb_pos];
        self.tb_pos += 1;
        let rem = 7 - tb.leading_zeros() as u8;
        if rem > 0 {
            let tv = tb & ((1u8 << rem) - 1);
            bw.write_bits(tv as u64, rem);
        }
        Ok(())
    }

    #[inline(always)]
    fn decode_one_msg(&mut self, bw: &mut SliceBitWriter, mt: u8) -> Result<()> {
        bw.write_bits(mt as u64, 6);
        match mt {
            0 => Ok(()),
            3 => self.nt.decode_next(bw),
            26 => self.eb.decode_message(bw),
            15 => {
                if self.vr_pos + 4 > self.voice_raw.len() {
                    bail!("blob voice_raw hdr EOF");
                }
                let hdr = u16::from_le_bytes(
                    self.voice_raw[self.vr_pos..self.vr_pos + 2]
                        .try_into()
                        .unwrap(),
                );
                let len = u16::from_le_bytes(
                    self.voice_raw[self.vr_pos + 2..self.vr_pos + 4]
                        .try_into()
                        .unwrap(),
                );
                self.vr_pos += 4;
                let nbytes = (len as usize + 7) >> 3;
                if self.vr_pos + nbytes > self.voice_raw.len() {
                    bail!("blob voice_raw data EOF");
                }
                bw.write_u16(hdr);
                bw.write_u16(len);
                bw.write_raw_bits_from_bytes(
                    &self.voice_raw[self.vr_pos..self.vr_pos + nbytes],
                    len as usize,
                );
                self.vr_pos += nbytes;
                Ok(())
            }
            17 => {
                let nbits = read_uvarint32(self.sounds, &mut self.snd_pos)? as usize;
                let nbytes = (nbits + 7) >> 3;
                if self.snd_pos + nbytes > self.sounds.len() {
                    bail!("blob sounds EOF");
                }
                bw.write_raw_bits_from_bytes(&self.sounds[self.snd_pos..self.snd_pos + nbytes], nbits);
                self.snd_pos += nbytes;
                Ok(())
            }
            27 => {
                let nbits = read_uvarint32(self.tempent, &mut self.te_pos)? as usize;
                let nbytes = (nbits + 7) >> 3;
                if self.te_pos + nbytes > self.tempent.len() {
                    bail!("blob tempent EOF");
                }
                bw.write_raw_bits_from_bytes(
                    &self.tempent[self.te_pos..self.te_pos + nbytes],
                    nbits,
                );
                self.te_pos += nbytes;
                Ok(())
            }
            _ => {
                let nbits = read_uvarint32(self.other_msgs, &mut self.oth_pos)? as usize;
                let nbytes = (nbits + 7) >> 3;
                if self.oth_pos + nbytes > self.other_msgs.len() {
                    bail!("blob other_msgs EOF");
                }
                bw.write_raw_bits_from_bytes(
                    &self.other_msgs[self.oth_pos..self.oth_pos + nbytes],
                    nbits,
                );
                self.oth_pos += nbytes;
                Ok(())
            }
        }
    }
}

pub fn decode_templates_and_arena(
    schema: &DemoSchema,
    snap_bytes: &[u8],
    tpl_bytes: &[u8],
) -> Result<(EntityArena, CompiledTemplates, bool, bool)> {
    if snap_bytes.is_empty() {
        bail!("empty snap_bytes");
    }
    let pe_flags = snap_bytes[0];
    let use_d2 = (pe_flags & 1) != 0;
    let f32_shuf = (pe_flags & 2) != 0;
    let mut pos = 1usize;
    let cnt = read_uvarint32(snap_bytes, &mut pos)? as usize;
    let mut snap = Vec::with_capacity(cnt);
    for _ in 0..cnt {
        if pos + 4 > snap_bytes.len() {
            bail!("snap EOF");
        }
        let idx = u16::from_le_bytes(snap_bytes[pos..pos + 2].try_into().unwrap());
        let cid = u16::from_le_bytes(snap_bytes[pos + 2..pos + 4].try_into().unwrap());
        pos += 4;
        snap.push((idx, cid));
    }
    let arena = EntityArena::from_snapshot(&snap, use_d2);
    let templates = decode_templates(schema, tpl_bytes)?;
    Ok((arena, templates, use_d2, f32_shuf))
}

pub fn encode_snapshot(snap: &[(u16, u16)], use_d2: bool, f32_shuf: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + snap.len() * 4);
    let pe_flags = (use_d2 as u8) | ((f32_shuf as u8) << 1);
    out.push(pe_flags);
    write_uvarint32(&mut out, snap.len() as u32);
    for &(idx, cid) in snap {
        out.extend_from_slice(&idx.to_le_bytes());
        out.extend_from_slice(&cid.to_le_bytes());
    }
    out
}
