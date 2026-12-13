use std::collections::HashMap;

use anyhow::{bail, Result};

use crate::bitio::{
    encode_bit_var, minimal_bit_var_ty, minimal_varint32_len, FastBitReader, SliceBitWriter,
};
use crate::headers::{
    float_to_ordered_u32, ordered_u32_to_float, read_svarint32, read_uvarint32, write_svarint32,
    write_uvarint32,
};
use crate::schema::{float_kind_to_prop_kind, ArrayDef, ClassSchema, DemoSchema, PropKind};

pub const UNKNOWN_CLASS: u16 = u16::MAX;
const MAX_ENTITIES: usize = 2048;

pub const KIND_BOOL: u8 = 0;
pub const KIND_FIXED_U: u8 = 1;
pub const KIND_VARINT_U: u8 = 2;
pub const KIND_VARINT_S: u8 = 3;
pub const KIND_COORD: u8 = 4;
pub const KIND_COORD_MP: u8 = 5;
pub const KIND_COORD_MP_LOW: u8 = 6;
pub const KIND_COORD_MP_INT: u8 = 7;
pub const KIND_NORMAL: u8 = 8;
pub const KIND_FLOAT32: u8 = 9;
pub const KIND_STRING: u8 = 10;
pub const KIND_ARRAY: u8 = 11;
pub const KIND_VEC3_COORD: u8 = 12;
pub const KIND_VEC3_COORD_MP: u8 = 13;
pub const KIND_VEC3_COORD_MP_LOW: u8 = 14;
pub const KIND_VEC3_F32: u8 = 15;
pub const KIND_VEC2_COORD: u8 = 16;
pub const KIND_VEC2_COORD_MP: u8 = 17;
pub const KIND_VEC2_F32: u8 = 18;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BakedProp {
    pub hdr_bits: u16,
    pub state_slot: u16,
    pub hdr_nbits: u8,
    pub kind_tag: u8,
    pub param: u8,
    pub _pad: u8,
}

#[derive(Clone, Copy)]
pub struct TplMeta {
    pub start: u32,
    pub len: u16,
    pub max_out_bytes: u16,
    pub n_bool: u16,
    pub n_small: u16,
    pub n_coord: u16,
    pub n_f32: u16,
    pub has_varlen: bool,
}

pub struct CompiledTemplates {
    pub props: Vec<BakedProp>,
    pub tpl_meta: Vec<TplMeta>,
    pub class_tpl_base: Vec<u32>,
    pub slot_remap: Vec<Vec<u16>>,
    pub class_num_slots: Vec<u16>,
}

impl CompiledTemplates {
    pub fn empty(schema: &DemoSchema) -> Self {
        let num_classes = schema.classes.len();
        let class_num_slots = schema
            .classes
            .iter()
            .map(|c| c.num_slots as u16)
            .collect();
        Self {
            props: Vec::new(),
            tpl_meta: Vec::new(),
            class_tpl_base: vec![0; num_classes],
            slot_remap: vec![Vec::new(); num_classes],
            class_num_slots,
        }
    }

    #[inline(always)]
    pub fn get_tpl_with_meta(&self, cid: usize, tpl_id: u16) -> (&[BakedProp], TplMeta) {
        let base = unsafe { *self.class_tpl_base.get_unchecked(cid) as usize } + (tpl_id as usize - 1);
        let meta = unsafe { *self.tpl_meta.get_unchecked(base) };
        let s = meta.start as usize;
        let slice = unsafe { self.props.get_unchecked(s..s + meta.len as usize) };
        (slice, meta)
    }

    #[inline(always)]
    pub fn remap_slot(&self, cid: usize, pidx: usize, default_slot: u16) -> usize {
        let map = &self.slot_remap[cid];
        if map.is_empty() {
            default_slot as usize
        } else {
            map[pidx] as usize
        }
    }

    #[inline(always)]
    pub fn class_slots(&self, cid: usize) -> usize {
        self.class_num_slots[cid] as usize
    }
}

pub struct EntityArena {
    pub entity_class: [u16; MAX_ENTITIES],
    pub entity_last_tpl: [u16; MAX_ENTITIES],
    pub entity_arena_off: [u32; MAX_ENTITIES],
    pub prev1: Vec<i32>,
    pub state_d2: Vec<[i32; 2]>,
    pub use_d2: bool,
}

impl EntityArena {
    pub fn new(use_d2: bool) -> Self {
        Self {
            entity_class: [UNKNOWN_CLASS; MAX_ENTITIES],
            entity_last_tpl: [0; MAX_ENTITIES],
            entity_arena_off: [u32::MAX; MAX_ENTITIES],
            prev1: if use_d2 {
                Vec::new()
            } else {
                Vec::with_capacity(32768)
            },
            state_d2: if use_d2 {
                Vec::with_capacity(32768)
            } else {
                Vec::new()
            },
            use_d2,
        }
    }

    pub fn from_snapshot(snap: &[(u16, u16)], use_d2: bool) -> Self {
        let mut a = Self::new(use_d2);
        for &(idx, cid) in snap {
            if (idx as usize) < MAX_ENTITIES {
                a.entity_class[idx as usize] = cid;
            }
        }
        a
    }

    #[inline(always)]
    pub fn ensure_slot_existing(&self, ent_idx: usize) -> Option<usize> {
        let off = self.entity_arena_off[ent_idx];
        if off != u32::MAX {
            Some(off as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn ensure_slot(&mut self, ent_idx: usize, class_id: u16, num_slots: usize) -> usize {
        if self.entity_class[ent_idx] == class_id && self.entity_arena_off[ent_idx] != u32::MAX {
            return self.entity_arena_off[ent_idx] as usize;
        }
        self.alloc_slot_cold(ent_idx, class_id, num_slots)
    }

    #[cold]
    #[inline(never)]
    fn alloc_slot_cold(&mut self, ent_idx: usize, class_id: u16, num_slots: usize) -> usize {
        let off = if self.use_d2 {
            let o = self.state_d2.len();
            self.state_d2.resize(o + num_slots, [0, 0]);
            o
        } else {
            let o = self.prev1.len();
            self.prev1.resize(o + num_slots, 0);
            o
        };
        self.entity_class[ent_idx] = class_id;
        self.entity_last_tpl[ent_idx] = 0;
        self.entity_arena_off[ent_idx] = off as u32;
        off
    }

    #[inline(always)]
    pub fn delete_entity(&mut self, ent_idx: usize) {
        self.entity_class[ent_idx] = UNKNOWN_CLASS;
        self.entity_last_tpl[ent_idx] = 0;
        self.entity_arena_off[ent_idx] = u32::MAX;
    }
}

#[inline]
fn skip_scalar_prop(br: &mut FastBitReader, kind: PropKind) -> Result<()> {
    match kind {
        PropKind::FixedU(bits) => {
            br.skip_bits(bits as usize)?;
        }
        PropKind::VarInt { .. } => {
            let _ = br.read_varint32_with_len()?;
        }
        PropKind::Coord => {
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
        }
        PropKind::CoordMP | PropKind::CoordMPLow => {
            let in_bounds = br.read_bit()?;
            let has_int = br.read_bit()?;
            br.skip_bits(1)?;
            if has_int {
                br.skip_bits(if in_bounds { 11 } else { 14 })?;
            }
            br.skip_bits(if kind == PropKind::CoordMPLow { 3 } else { 5 })?;
        }
        PropKind::CoordMPInt => {
            let in_bounds = br.read_bit()?;
            let has_int = br.read_bit()?;
            if has_int {
                br.skip_bits(1 + if in_bounds { 11 } else { 14 })?;
            }
        }
        PropKind::Normal => {
            br.skip_bits(12)?;
        }
        PropKind::Float32 => {
            br.skip_bits(32)?;
        }
        PropKind::Vec3(fk) => {
            let sk = float_kind_to_prop_kind(fk);
            skip_scalar_prop(br, sk)?;
            skip_scalar_prop(br, sk)?;
            skip_scalar_prop(br, sk)?;
        }
        PropKind::Vec2(fk) => {
            let sk = float_kind_to_prop_kind(fk);
            skip_scalar_prop(br, sk)?;
            skip_scalar_prop(br, sk)?;
        }
        PropKind::String => {
            let len = br.read_bits(9)? as usize;
            br.skip_bits(len * 8)?;
        }
        PropKind::Array(_) => bail!("nested array unsupported"),
    }
    Ok(())
}

pub fn scan_packet_entities_pass1(
    br: &mut FastBitReader,
    schema: &DemoSchema,
    entity_class: &mut [u16; MAX_ENTITIES],
    mut tpl_counts: Option<&mut HashMap<(u16, Vec<u16>), u32>>,
) -> Result<()> {
    let _max_entries = br.read_bits(11)?;
    let has_delta = br.read_bit()?;
    if has_delta {
        br.skip_bits(32)?;
    }
    let _base_line = br.read_bit()?;
    let updated_entries = br.read_bits(11)? as usize;
    let length = br.read_bits(20)? as usize;
    let _updated_base_line = br.read_bit()?;

    if br.bits_left() < length {
        bail!("PacketEntities length {} > bits_left {}", length, br.bits_left());
    }
    let end_pos = br.pos() + length;
    let mut last_index: i32 = -1;
    let mut prop_buf: Vec<u16> = Vec::with_capacity(32);

    for _ in 0..updated_entries {
        let diff = br.read_bit_var()?;
        let index = last_index + diff as i32 + 1;
        if index < 0 || index >= MAX_ENTITIES as i32 {
            bail!("invalid entity index {}", index);
        }
        last_index = index;
        let idx = index as usize;
        let utype = br.read_bits(2)? as u8;
        match utype {
            2 => {
                let cid = br.read_bits(schema.class_bits)? as u16;
                if (cid as usize) >= schema.classes.len() {
                    bail!("invalid class_id {}", cid);
                }
                let _serial = br.read_bits(10)?;
                entity_class[idx] = cid;
                let cls = &schema.classes[cid as usize];
                read_update_pass1(br, cls, &mut prop_buf)?;
                if let Some(ref mut map) = tpl_counts {
                    if !prop_buf.is_empty() {
                        *map.entry((cid, prop_buf.clone())).or_insert(0) += 1;
                    }
                }
            }
            0 => {
                let cid = entity_class[idx];
                if cid == UNKNOWN_CLASS {
                    bail!("Preserve on unknown entity {}", idx);
                }
                let cls = &schema.classes[cid as usize];
                read_update_pass1(br, cls, &mut prop_buf)?;
                if let Some(ref mut map) = tpl_counts {
                    if !prop_buf.is_empty() {
                        *map.entry((cid, prop_buf.clone())).or_insert(0) += 1;
                    }
                }
            }
            1 => {}
            _ => {
                entity_class[idx] = UNKNOWN_CLASS;
            }
        }
    }

    if has_delta {
        while br.read_bit()? {
            let rem = br.read_bits(11)? as usize;
            if rem < MAX_ENTITIES {
                entity_class[rem] = UNKNOWN_CLASS;
            }
        }
    }

    if br.pos() > end_pos {
        bail!("PacketEntities read past length ({} > {})", br.pos(), end_pos);
    }
    br.set_pos(end_pos)?;
    Ok(())
}

fn read_update_pass1(
    br: &mut FastBitReader,
    cls: &ClassSchema,
    out_props: &mut Vec<u16>,
) -> Result<()> {
    out_props.clear();
    let mut last_prop: i32 = -1;
    let mut all_canon = true;
    while br.read_bit()? {
        let (pdiff, pdiff_ty) = br.read_bit_var_with_ty()?;
        if pdiff_ty != minimal_bit_var_ty(pdiff) || pdiff >= 4096 {
            all_canon = false;
        }
        let pidx = last_prop + pdiff as i32 + 1;
        if pidx < 0 || (pidx as usize) >= cls.props.len() {
            bail!("prop idx {} out of bounds {}", pidx, cls.props.len());
        }
        last_prop = pidx;
        let pdef = &cls.props[pidx as usize];
        if matches!(pdef.kind, PropKind::Array(ai) if ai >= 256) {
            all_canon = false;
        }
        out_props.push(pidx as u16);
        skip_prop_any(br, pdef.kind, &cls.array_defs)?;
    }
    if !all_canon {
        out_props.clear();
    }
    Ok(())
}

pub(crate) fn skip_prop_any(br: &mut FastBitReader, kind: PropKind, array_defs: &[ArrayDef]) -> Result<()> {
    match kind {
        PropKind::Array(ai) => {
            let ad = &array_defs[ai as usize];
            let count = br.read_bits(ad.count_bits)?;
            for _ in 0..count {
                skip_scalar_prop(br, ad.elem_kind)?;
            }
            Ok(())
        }
        other => skip_scalar_prop(br, other),
    }
}

#[inline]
fn scalar_kind_to_tag(k: PropKind) -> (u8, u8) {
    match k {
        PropKind::FixedU(1) => (KIND_BOOL, 1),
        PropKind::FixedU(b) => (KIND_FIXED_U, b),
        PropKind::VarInt { signed: false } => (KIND_VARINT_U, 0),
        PropKind::VarInt { signed: true } => (KIND_VARINT_S, 1),
        PropKind::Coord => (KIND_COORD, 0),
        PropKind::CoordMP => (KIND_COORD_MP, 0),
        PropKind::CoordMPLow => (KIND_COORD_MP_LOW, 0),
        PropKind::CoordMPInt => (KIND_COORD_MP_INT, 0),
        PropKind::Normal => (KIND_NORMAL, 0),
        PropKind::Float32 => (KIND_FLOAT32, 0),
        PropKind::String => (KIND_STRING, 0),
        PropKind::Array(ai) => (KIND_ARRAY, ai as u8),
        PropKind::Vec3(_) | PropKind::Vec2(_) => unreachable!(),
    }
}

#[inline]
fn slot_width(k: PropKind) -> u16 {
    match k {
        PropKind::FixedU(0) | PropKind::FixedU(1) | PropKind::String | PropKind::Array(_) => 0,
        PropKind::Vec3(_) => 3,
        PropKind::Vec2(_) => 2,
        _ => 1,
    }
}

#[derive(Default)]
struct TplMetaAcc {
    max_out_bytes: u32,
    n_bool: u16,
    n_small: u16,
    n_coord: u16,
    n_f32: u16,
    has_varlen: bool,
}

impl TplMetaAcc {
    #[inline]
    fn add_tag(&mut self, tag: u8) {
        match tag {
            KIND_BOOL => {
                self.n_bool += 1;
                self.max_out_bytes += 2;
            }
            KIND_FIXED_U | KIND_VARINT_U | KIND_VARINT_S | KIND_NORMAL => {
                self.n_small += 1;
                self.max_out_bytes += 10;
            }
            KIND_COORD | KIND_COORD_MP | KIND_COORD_MP_LOW | KIND_COORD_MP_INT => {
                self.n_coord += 1;
                self.max_out_bytes += 10;
            }
            KIND_FLOAT32 => {
                self.n_f32 += 1;
                self.max_out_bytes += 6;
            }
            KIND_VEC3_COORD | KIND_VEC3_COORD_MP | KIND_VEC3_COORD_MP_LOW => {
                self.n_coord += 3;
                self.max_out_bytes += 18;
            }
            KIND_VEC3_F32 => {
                self.n_f32 += 3;
                self.max_out_bytes += 14;
            }
            KIND_VEC2_COORD | KIND_VEC2_COORD_MP => {
                self.n_coord += 2;
                self.max_out_bytes += 14;
            }
            KIND_VEC2_F32 => {
                self.n_f32 += 2;
                self.max_out_bytes += 10;
            }
            KIND_STRING | KIND_ARRAY => {
                self.has_varlen = true;
                self.max_out_bytes += 600;
            }
            _ => {
                self.has_varlen = true;
            }
        }
    }

    #[inline]
    fn finish(self, start: u32, len: u16) -> TplMeta {
        TplMeta {
            start,
            len,
            max_out_bytes: self.max_out_bytes.min(u16::MAX as u32) as u16,
            n_bool: self.n_bool,
            n_small: self.n_small,
            n_coord: self.n_coord,
            n_f32: self.n_f32,
            has_varlen: self.has_varlen,
        }
    }
}

fn push_baked_prop(
    out: &mut Vec<BakedProp>,
    acc: &mut TplMetaAcc,
    hdr_bits: u16,
    hdr_nbits: u8,
    kind: PropKind,
    state_slot: u16,
) {
    match kind {
        PropKind::Vec3(fk) => {
            let sk = float_kind_to_prop_kind(fk);
            let fused = match sk {
                PropKind::Coord => Some(KIND_VEC3_COORD),
                PropKind::CoordMP => Some(KIND_VEC3_COORD_MP),
                PropKind::CoordMPLow => Some(KIND_VEC3_COORD_MP_LOW),
                PropKind::Float32 => Some(KIND_VEC3_F32),
                _ => None,
            };
            if let Some(tag) = fused {
                out.push(BakedProp { hdr_bits, state_slot, hdr_nbits, kind_tag: tag, param: 0, _pad: 0 });
                acc.add_tag(tag);
            } else {
                let (tag, param) = scalar_kind_to_tag(sk);
                out.push(BakedProp { hdr_bits, state_slot, hdr_nbits, kind_tag: tag, param, _pad: 0 });
                out.push(BakedProp { hdr_bits: 0, state_slot: state_slot + 1, hdr_nbits: 0, kind_tag: tag, param, _pad: 0 });
                out.push(BakedProp { hdr_bits: 0, state_slot: state_slot + 2, hdr_nbits: 0, kind_tag: tag, param, _pad: 0 });
                acc.add_tag(tag);
                acc.add_tag(tag);
                acc.add_tag(tag);
            }
        }
        PropKind::Vec2(fk) => {
            let sk = float_kind_to_prop_kind(fk);
            let fused = match sk {
                PropKind::Coord => Some(KIND_VEC2_COORD),
                PropKind::CoordMP => Some(KIND_VEC2_COORD_MP),
                PropKind::Float32 => Some(KIND_VEC2_F32),
                _ => None,
            };
            if let Some(tag) = fused {
                out.push(BakedProp { hdr_bits, state_slot, hdr_nbits, kind_tag: tag, param: 0, _pad: 0 });
                acc.add_tag(tag);
            } else {
                let (tag, param) = scalar_kind_to_tag(sk);
                out.push(BakedProp { hdr_bits, state_slot, hdr_nbits, kind_tag: tag, param, _pad: 0 });
                out.push(BakedProp { hdr_bits: 0, state_slot: state_slot + 1, hdr_nbits: 0, kind_tag: tag, param, _pad: 0 });
                acc.add_tag(tag);
                acc.add_tag(tag);
            }
        }
        other => {
            let (tag, param) = scalar_kind_to_tag(other);
            out.push(BakedProp { hdr_bits, state_slot, hdr_nbits, kind_tag: tag, param, _pad: 0 });
            acc.add_tag(tag);
        }
    }
}

pub fn build_templates(
    schema: &DemoSchema,
    counts: HashMap<(u16, Vec<u16>), u32>,
) -> (CompiledTemplates, Vec<HashMap<Vec<u16>, u8>>, Vec<u8>) {
    let num_classes = schema.classes.len();
    let mut per_class: Vec<Vec<(Vec<u16>, u32)>> = vec![Vec::new(); num_classes];
    for ((cid, props), cnt) in counts {
        if cnt >= 2 && !props.is_empty() && (cid as usize) < num_classes {
            per_class[cid as usize].push((props, cnt));
        }
    }

    let mut compiled = CompiledTemplates::empty(schema);
    let mut lookup: Vec<HashMap<Vec<u16>, u8>> = vec![HashMap::new(); num_classes];
    let mut dict_bytes = Vec::new();
    let mut total_tpls = 0u32;

    dict_bytes.extend_from_slice(&0u32.to_le_bytes());

    for (cid, mut list) in per_class.into_iter().enumerate() {
        compiled.class_tpl_base[cid] = compiled.tpl_meta.len() as u32;
        if list.is_empty() {
            continue;
        }
        list.sort_by(|a, b| (b.1 * b.0.len() as u32).cmp(&(a.1 * a.0.len() as u32)));
        list.truncate(253);
        let cls = &schema.classes[cid];

        for (i, (props, _)) in list.into_iter().enumerate() {
            let tpl_id = (i + 1) as u8;
            write_uvarint32(&mut dict_bytes, cid as u32);
            write_uvarint32(&mut dict_bytes, props.len() as u32);
            let mut last_p: i32 = -1;
            let start = compiled.props.len() as u32;
            let mut acc = TplMetaAcc::default();
            for &pidx in &props {
                let diff = pidx as i32 - last_p - 1;
                last_p = pidx as i32;
                write_uvarint32(&mut dict_bytes, diff as u32);
                let (bv_bits, bv_nbits) = encode_bit_var(diff as u32);
                let pdef = &cls.props[pidx as usize];
                let hdr_bits = (1 | (bv_bits << 1)) as u16;
                let hdr_nbits = 1 + bv_nbits;
                push_baked_prop(
                    &mut compiled.props,
                    &mut acc,
                    hdr_bits,
                    hdr_nbits,
                    pdef.kind,
                    pdef.state_slot,
                );
            }
            let len = (compiled.props.len() as u32 - start) as u16;
            compiled.tpl_meta.push(acc.finish(start, len));
            lookup[cid].insert(props, tpl_id);
            total_tpls += 1;
        }
    }

    dict_bytes[0..4].copy_from_slice(&total_tpls.to_le_bytes());
    (compiled, lookup, dict_bytes)
}

pub fn decode_templates(schema: &DemoSchema, dict_bytes: &[u8]) -> Result<CompiledTemplates> {
    if dict_bytes.len() < 4 {
        bail!("truncated template dict");
    }
    let total_tpls = u32::from_le_bytes(dict_bytes[0..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let num_classes = schema.classes.len();
    let mut compiled = CompiledTemplates::empty(schema);
    compiled.tpl_meta.reserve(total_tpls);
    compiled.props.reserve(total_tpls * 12);

    let mut items_buf: Vec<(u16, u32)> = Vec::with_capacity(total_tpls * 8);
    let mut tpl_spans: Vec<(u16, u32, u16)> = Vec::with_capacity(total_tpls);
    let mut prev_cid = 0usize;
    for _ in 0..total_tpls {
        let cid = read_uvarint32(dict_bytes, &mut pos)? as usize;
        let nprops = read_uvarint32(dict_bytes, &mut pos)? as usize;
        if cid >= num_classes || cid < prev_cid {
            bail!("tpl dict class_id {} OOB/unsorted", cid);
        }
        prev_cid = cid;
        let cls = &schema.classes[cid];
        let item_start = items_buf.len() as u32;
        let mut last_p: i32 = -1;
        for _ in 0..nprops {
            let diff = read_uvarint32(dict_bytes, &mut pos)?;
            let pidx = last_p + diff as i32 + 1;
            if pidx < 0 || (pidx as usize) >= cls.props.len() {
                bail!("tpl dict pidx OOB");
            }
            last_p = pidx;
            items_buf.push((pidx as u16, diff));
        }
        tpl_spans.push((cid as u16, item_start, nprops as u16));
    }

    let mut hot: Vec<bool> = Vec::new();
    let mut span_idx = 0usize;
    for cid in 0..num_classes {
        compiled.class_tpl_base[cid] = compiled.tpl_meta.len() as u32;
        let c_start = span_idx;
        while span_idx < tpl_spans.len() && tpl_spans[span_idx].0 as usize == cid {
            span_idx += 1;
        }
        if c_start == span_idx {
            continue;
        }
        let cls = &schema.classes[cid];
        hot.clear();
        hot.resize(cls.props.len(), false);
        for &(_, item_start, len) in &tpl_spans[c_start..span_idx] {
            for &(pidx, _) in &items_buf[item_start as usize..item_start as usize + len as usize] {
                hot[pidx as usize] = true;
            }
        }
        let mut remap = vec![0u16; cls.props.len()];
        let mut next_slot = 0u16;
        for (pidx, pdef) in cls.props.iter().enumerate() {
            if hot[pidx] {
                remap[pidx] = next_slot;
                next_slot += slot_width(pdef.kind);
            }
        }
        for (pidx, pdef) in cls.props.iter().enumerate() {
            if !hot[pidx] {
                remap[pidx] = next_slot;
                next_slot += slot_width(pdef.kind);
            }
        }
        compiled.class_num_slots[cid] = next_slot;

        for &(_, item_start, len) in &tpl_spans[c_start..span_idx] {
            let start = compiled.props.len() as u32;
            let mut acc = TplMetaAcc::default();
            for &(pidx, diff) in &items_buf[item_start as usize..item_start as usize + len as usize] {
                let (bv_bits, bv_nbits) = encode_bit_var(diff);
                let pdef = &cls.props[pidx as usize];
                let slot = remap[pidx as usize];
                push_baked_prop(
                    &mut compiled.props,
                    &mut acc,
                    (1 | (bv_bits << 1)) as u16,
                    1 + bv_nbits,
                    pdef.kind,
                    slot,
                );
            }
            let blen = (compiled.props.len() as u32 - start) as u16;
            compiled.tpl_meta.push(acc.finish(start, blen));
        }
        compiled.slot_remap[cid] = remap;
    }
    Ok(compiled)
}

#[derive(Default)]
pub struct PacketEntitiesStreams {
    pub msg_hdr: Vec<u8>,
    pub ent_ctrl: Vec<u8>,
    pub ent_ovf: Vec<u8>,
    pub enter_meta: Vec<u8>,
    pub removed: Vec<u8>,
    pub prop_pat: Vec<u8>,
    pub custom_props: Vec<u8>,
    pub res_bool: Vec<u8>,
    pub res_small: Vec<u8>,
    pub res_small_ovf: Vec<u8>,
    pub res_coord: Vec<u8>,
    pub res_coord_ovf: Vec<u8>,
    /// Packed 2-bit tags per float (`0`=0B, `1`=2B, `2`=3B, `3`=4B), 4 tags per byte LSB-first.
    pub f32_0: Vec<u8>,
    /// When `f32_shuf == false` (POV): 0/2/3/4-byte LE zigzag `ord_delta` payloads.
    pub f32_1: Vec<u8>,
    /// When `f32_shuf == true` (STV): uncompressed 0/2/3/4-byte LE `raw ^ pred` payloads.
    pub f32_raw: Vec<u8>,
    pub strings: Vec<u8>,
    pub misc_bits: Vec<u8>,
    pub noncanon: Vec<u8>,
    pub extra_bits: Vec<u8>,
}

pub struct StreamCheckpoint {
    msg_hdr: usize,
    ent_ctrl: usize,
    ent_ovf: usize,
    enter_meta: usize,
    removed: usize,
    prop_pat: usize,
    custom_props: usize,
    res_bool: usize,
    res_small: usize,
    res_small_ovf: usize,
    res_coord: usize,
    res_coord_ovf: usize,
    f32_1: usize,
    f32_raw: usize,
    f32_tag_count: usize,
    strings: usize,
    misc_bits: usize,
    noncanon: usize,
    extra_bits: usize,
}

impl PacketEntitiesStreams {
    fn checkpoint(&self, f32_tag_count: usize) -> StreamCheckpoint {
        StreamCheckpoint {
            msg_hdr: self.msg_hdr.len(),
            ent_ctrl: self.ent_ctrl.len(),
            ent_ovf: self.ent_ovf.len(),
            enter_meta: self.enter_meta.len(),
            removed: self.removed.len(),
            prop_pat: self.prop_pat.len(),
            custom_props: self.custom_props.len(),
            res_bool: self.res_bool.len(),
            res_small: self.res_small.len(),
            res_small_ovf: self.res_small_ovf.len(),
            res_coord: self.res_coord.len(),
            res_coord_ovf: self.res_coord_ovf.len(),
            f32_1: self.f32_1.len(),
            f32_raw: self.f32_raw.len(),
            f32_tag_count,
            strings: self.strings.len(),
            misc_bits: self.misc_bits.len(),
            noncanon: self.noncanon.len(),
            extra_bits: self.extra_bits.len(),
        }
    }

    pub fn rollback(&mut self, cp: &StreamCheckpoint) {
        self.msg_hdr.truncate(cp.msg_hdr);
        self.ent_ctrl.truncate(cp.ent_ctrl);
        self.ent_ovf.truncate(cp.ent_ovf);
        self.enter_meta.truncate(cp.enter_meta);
        self.removed.truncate(cp.removed);
        self.prop_pat.truncate(cp.prop_pat);
        self.custom_props.truncate(cp.custom_props);
        self.res_bool.truncate(cp.res_bool);
        self.res_small.truncate(cp.res_small);
        self.res_small_ovf.truncate(cp.res_small_ovf);
        self.res_coord.truncate(cp.res_coord);
        self.res_coord_ovf.truncate(cp.res_coord_ovf);
        self.f32_0.truncate((cp.f32_tag_count + 3) >> 2);
        let rem = cp.f32_tag_count & 3;
        if rem != 0 {
            let mask = (1u8 << (rem * 2)) - 1;
            if let Some(last) = self.f32_0.last_mut() {
                *last &= mask;
            }
        }
        self.f32_1.truncate(cp.f32_1);
        self.f32_raw.truncate(cp.f32_raw);
        self.strings.truncate(cp.strings);
        self.misc_bits.truncate(cp.misc_bits);
        self.noncanon.truncate(cp.noncanon);
        self.extra_bits.truncate(cp.extra_bits);
    }
}

#[inline(always)]
fn predict_f32_d2(p1: i32, p2: i32) -> u32 {
    let u1 = p1 as u32;
    let u2 = p2 as u32;
    let both_finite = ((u1 & 0x7F80_0000) != 0x7F80_0000) & ((u2 & 0x7F80_0000) != 0x7F80_0000);
    let d2 = ((f32::from_bits(u1) + f32::from_bits(u1)) - f32::from_bits(u2)).to_bits();
    if both_finite { d2 } else { u1 }
}

#[inline(always)]
fn encode_coord_wire(fp: i32) -> (u64, u32) {
    let mag = fp.unsigned_abs() as u64;
    let int_val = mag >> 5;
    let frac = mag & 31;
    let has_int = (int_val != 0) as u64;
    let has_frac = (frac != 0) as u64;
    let nonzero = has_int | has_frac;
    let sign = ((fp < 0) as u64) & nonzero;
    let int_bits = has_int * 14;
    let frac_bits = has_frac * 5;
    let int_field = int_val.wrapping_sub(1) & ((1u64 << int_bits) - 1);
    let w = has_int | (has_frac << 1) | (sign << 2) | (int_field << 3) | (frac << (3 + int_bits));
    (w, (2 + nonzero + int_bits + frac_bits) as u32)
}

#[inline(always)]
fn encode_coord_mp_wire<const FRAC_BITS: u32>(fp: i32) -> (u64, u32) {
    let mag = fp.unsigned_abs() as u64;
    let int_val = mag >> FRAC_BITS;
    let frac = mag & ((1u64 << FRAC_BITS) - 1);
    let in_bounds = (int_val < 2048) as u64;
    let has_int = (int_val != 0) as u64;
    let sign = (fp < 0) as u64;
    let int_bits = has_int * (14 - 3 * in_bounds);
    let int_field = int_val.wrapping_sub(1) & ((1u64 << int_bits) - 1);
    let w = in_bounds | (has_int << 1) | (sign << 2) | (int_field << 3) | (frac << (3 + int_bits));
    (w, 3 + int_bits as u32 + FRAC_BITS)
}

#[inline(always)]
fn encode_coord_mp_int_wire(fp: i32) -> (u64, u32) {
    let mag = fp.unsigned_abs() as u64;
    let has_int = (mag != 0) as u64;
    let in_bounds = (mag < 2048) as u64;
    let sign = (fp < 0) as u64;
    let int_bits = has_int * (14 - 3 * in_bounds);
    let int_field = mag.wrapping_sub(1) & ((1u64 << int_bits) - 1);
    let w = in_bounds | (has_int << 1) | (sign << 2) | (int_field << 3);
    (w, (2 + has_int + int_bits) as u32)
}

pub struct PacketEntitiesEncoder<'a> {
    pub schema: &'a DemoSchema,
    pub tpl_lookup: &'a [HashMap<Vec<u16>, u8>],
    pub arena: EntityArena,
    pub streams: PacketEntitiesStreams,
    pub use_d2: bool,
    pub f32_shuf: bool,
    prev_max_entries: u16,
    prev_delta: u32,
    f32_tag_count: usize,
    scratch_props: Vec<(u16, u8)>,
    scratch_indices: Vec<u16>,
}

impl<'a> PacketEntitiesEncoder<'a> {
    pub fn new(
        schema: &'a DemoSchema,
        tpl_lookup: &'a [HashMap<Vec<u16>, u8>],
        arena: EntityArena,
        use_d2: bool,
        f32_shuf: bool,
    ) -> Self {
        Self {
            schema,
            tpl_lookup,
            arena,
            streams: PacketEntitiesStreams::default(),
            use_d2,
            f32_shuf,
            prev_max_entries: 0,
            prev_delta: 0,
            f32_tag_count: 0,
            scratch_props: Vec::with_capacity(64),
            scratch_indices: Vec::with_capacity(64),
        }
    }

    pub fn checkpoint(&self) -> (StreamCheckpoint, u16, u32) {
        (
            self.streams.checkpoint(self.f32_tag_count),
            self.prev_max_entries,
            self.prev_delta,
        )
    }

    pub fn rollback(&mut self, cp: (StreamCheckpoint, u16, u32)) {
        self.f32_tag_count = cp.0.f32_tag_count;
        self.streams.rollback(&cp.0);
        self.prev_max_entries = cp.1;
        self.prev_delta = cp.2;
    }

    pub fn encode_message(&mut self, br: &mut FastBitReader) -> Result<()> {
        let max_entries = br.read_bits(11)? as u16;
        let has_delta = br.read_bit()?;
        let delta = if has_delta { br.read_u32()? } else { 0 };
        let base_line = br.read_bit()?;
        let updated_entries = br.read_bits(11)? as u16;
        let length = br.read_bits(20)? as usize;
        let updated_base_line = br.read_bit()?;

        if br.bits_left() < length {
            bail!("PacketEntities length {} > bits_left {}", length, br.bits_left());
        }
        let end_pos = br.pos() + length;

        let mut hflags = 0u8;
        if has_delta {
            hflags |= 1;
        }
        if base_line {
            hflags |= 2;
        }
        if updated_base_line {
            hflags |= 4;
        }
        if max_entries == self.prev_max_entries {
            hflags |= 8;
        }
        if has_delta && delta == self.prev_delta.wrapping_add(1) {
            hflags |= 16;
        }
        let hflags_pos = self.streams.msg_hdr.len();
        self.streams.msg_hdr.push(hflags);
        if max_entries != self.prev_max_entries {
            self.streams
                .msg_hdr
                .extend_from_slice(&max_entries.to_le_bytes());
            self.prev_max_entries = max_entries;
        }
        if has_delta && (hflags & 16) == 0 {
            write_svarint32(
                &mut self.streams.msg_hdr,
                delta.wrapping_sub(self.prev_delta) as i32,
            );
        }
        if has_delta {
            self.prev_delta = delta;
        }
        write_uvarint32(&mut self.streams.msg_hdr, updated_entries as u32);

        let mut last_index: i32 = -1;
        for _ in 0..updated_entries {
            let (diff, diff_ty) = br.read_bit_var_with_ty()?;
            let index = last_index + diff as i32 + 1;
            if index < 0 || index >= MAX_ENTITIES as i32 {
                bail!("invalid entity index {}", index);
            }
            last_index = index;
            let idx = index as usize;
            let utype = br.read_bits(2)? as u8;
            let diff_canon = diff_ty == minimal_bit_var_ty(diff);

            let ec_idx = self.streams.ent_ctrl.len();
            let mut can_fuse = false;
            if diff_canon && diff < 64 && utype < 3 {
                self.streams.ent_ctrl.push((utype << 6) | diff as u8);
                can_fuse = utype == 0 && diff < 48;
            } else if diff_canon && utype == 3 {
                self.streams.ent_ctrl.push(252);
                write_uvarint32(&mut self.streams.ent_ovf, diff);
            } else if diff_canon && utype < 3 {
                self.streams.ent_ctrl.push(253 + utype);
                write_uvarint32(&mut self.streams.ent_ovf, diff);
            } else {
                self.streams.ent_ctrl.push(192);
                self.streams.ent_ovf.push((utype << 2) | diff_ty);
                write_uvarint32(&mut self.streams.ent_ovf, diff);
            }

            match utype {
                2 => {
                    let cid = br.read_bits(self.schema.class_bits)? as u16;
                    if (cid as usize) >= self.schema.classes.len() {
                        bail!("invalid class_id {}", cid);
                    }
                    let serial = br.read_bits(10)? as u16;
                    self.streams.enter_meta.extend_from_slice(&cid.to_le_bytes());
                    self.streams
                        .enter_meta
                        .extend_from_slice(&serial.to_le_bytes());
                    let num_slots = self.schema.classes[cid as usize].num_slots;
                    let slot_base = self.arena.ensure_slot(idx, cid, num_slots);
                    let _ = self.encode_entity_update(br, idx, cid, slot_base, false)?;
                }
                0 => {
                    let cid = self.arena.entity_class[idx];
                    if cid == UNKNOWN_CLASS {
                        bail!("Preserve on unknown entity {}", idx);
                    }
                    let num_slots = self.schema.classes[cid as usize].num_slots;
                    let slot_base = self.arena.ensure_slot(idx, cid, num_slots);
                    if self.encode_entity_update(br, idx, cid, slot_base, can_fuse)? {
                        self.streams.ent_ctrl[ec_idx] = 193 + diff as u8;
                    }
                }
                1 => {}
                _ => {
                    self.arena.delete_entity(idx);
                }
            }
        }

        if has_delta {
            let mut rem_list: Vec<u16> = Vec::new();
            while br.read_bit()? {
                let r = br.read_bits(11)? as u16;
                rem_list.push(r);
                if (r as usize) < MAX_ENTITIES {
                    self.arena.delete_entity(r as usize);
                }
            }
            write_uvarint32(&mut self.streams.removed, rem_list.len() as u32);
            for r in rem_list {
                self.streams.removed.extend_from_slice(&r.to_le_bytes());
            }
        }

        if br.pos() > end_pos {
            bail!(
                "PacketEntities read past end_pos {} > {}",
                br.pos(),
                end_pos
            );
        }
        let extra = end_pos - br.pos();
        if extra > 0 {
            self.streams.msg_hdr[hflags_pos] |= 32;
            write_uvarint32(&mut self.streams.extra_bits, extra as u32);
            br.read_raw_bits_to_bytes(extra, &mut self.streams.extra_bits)?;
        }
        Ok(())
    }

    fn encode_entity_update(
        &mut self,
        br: &mut FastBitReader,
        ent_idx: usize,
        cid: u16,
        slot_base: usize,
        allow_fuse: bool,
    ) -> Result<bool> {
        let cls = &self.schema.classes[cid as usize];
        self.scratch_props.clear();
        self.scratch_indices.clear();

        let mut last_prop: i32 = -1;
        let mut all_canon_hdrs = true;
        while br.read_bit()? {
            let (pdiff, pdiff_ty) = br.read_bit_var_with_ty()?;
            if pdiff_ty != minimal_bit_var_ty(pdiff) || pdiff >= 4096 {
                all_canon_hdrs = false;
            }
            let pidx = last_prop + pdiff as i32 + 1;
            if pidx < 0 || (pidx as usize) >= cls.props.len() {
                bail!("prop idx {} OOB", pidx);
            }
            last_prop = pidx;
            let pdef = &cls.props[pidx as usize];
            if matches!(pdef.kind, PropKind::Array(ai) if ai >= 256) {
                all_canon_hdrs = false;
            }
            let pidx_u16 = pidx as u16;
            self.scratch_props.push((pidx_u16, pdiff_ty));
            self.scratch_indices.push(pidx_u16);

            self.encode_prop_value(
                br,
                slot_base + pdef.state_slot as usize,
                pdef.kind,
                &cls.array_defs,
            )?;
        }

        if self.scratch_props.is_empty() {
            self.streams.prop_pat.push(254);
            return Ok(false);
        }

        if all_canon_hdrs {
            if let Some(&tpl_id) = self.tpl_lookup[cid as usize].get(self.scratch_indices.as_slice()) {
                if self.arena.entity_last_tpl[ent_idx] == tpl_id as u16 {
                    if allow_fuse {
                        return Ok(true);
                    }
                    self.streams.prop_pat.push(0);
                } else {
                    self.streams.prop_pat.push(tpl_id);
                    self.arena.entity_last_tpl[ent_idx] = tpl_id as u16;
                }
                return Ok(false);
            }
        }

        self.streams.prop_pat.push(255);
        write_uvarint32(
            &mut self.streams.custom_props,
            self.scratch_props.len() as u32,
        );
        let mut prev_p: i32 = -1;
        for &(pidx, pdiff_ty) in &self.scratch_props {
            let diff = (pidx as i32 - prev_p - 1) as u32;
            prev_p = pidx as i32;
            if pdiff_ty == minimal_bit_var_ty(diff) {
                write_uvarint32(&mut self.streams.custom_props, diff << 1);
            } else {
                write_uvarint32(&mut self.streams.custom_props, (diff << 1) | 1);
                self.streams.custom_props.push(pdiff_ty);
            }
        }
        Ok(false)
    }

    fn encode_prop_value(
        &mut self,
        br: &mut FastBitReader,
        abs_slot: usize,
        kind: PropKind,
        array_defs: &[ArrayDef],
    ) -> Result<()> {
        match kind {
            PropKind::FixedU(bits) => self.encode_fixed_u(br, abs_slot, bits),
            PropKind::VarInt { signed } => self.encode_varint_prop(br, abs_slot, signed),
            PropKind::Coord => self.encode_coord(br, abs_slot),
            PropKind::CoordMP => self.encode_coord_mp(br, abs_slot, false),
            PropKind::CoordMPLow => self.encode_coord_mp(br, abs_slot, true),
            PropKind::CoordMPInt => self.encode_coord_mp_int(br, abs_slot),
            PropKind::Normal => self.encode_normal(br, abs_slot),
            PropKind::Float32 => self.encode_float32(br, abs_slot),
            PropKind::Vec3(fk) => {
                let sk = float_kind_to_prop_kind(fk);
                self.encode_prop_value(br, abs_slot, sk, array_defs)?;
                self.encode_prop_value(br, abs_slot + 1, sk, array_defs)?;
                self.encode_prop_value(br, abs_slot + 2, sk, array_defs)
            }
            PropKind::Vec2(fk) => {
                let sk = float_kind_to_prop_kind(fk);
                self.encode_prop_value(br, abs_slot, sk, array_defs)?;
                self.encode_prop_value(br, abs_slot + 1, sk, array_defs)
            }
            PropKind::String => {
                let len = br.read_bits(9)? as usize;
                write_uvarint32(&mut self.streams.strings, len as u32);
                for _ in 0..len {
                    self.streams.strings.push(br.read_u8()?);
                }
                Ok(())
            }
            PropKind::Array(ai) => {
                let ad = &array_defs[ai as usize];
                let start = br.pos();
                let count = br.read_bits(ad.count_bits)?;
                for _ in 0..count {
                    skip_scalar_prop(br, ad.elem_kind)?;
                }
                let nbits = br.pos() - start;
                br.set_pos(start)?;
                write_uvarint32(&mut self.streams.misc_bits, nbits as u32);
                br.read_raw_bits_to_bytes(nbits, &mut self.streams.misc_bits)?;
                Ok(())
            }
        }
    }

    #[inline(always)]
    fn push_small_delta(&mut self, delta: i32) {
        if (-127..=127).contains(&delta) {
            self.streams.res_small.push(delta as i8 as u8);
        } else {
            self.streams.res_small.push(0x80);
            self.streams.res_small_ovf.push(0);
            write_svarint32(&mut self.streams.res_small_ovf, delta);
        }
    }

    #[inline(always)]
    fn push_small_noncanon(&mut self, nbits: u8, raw_bits: u64) {
        self.streams.res_small.push(0x80);
        self.streams.res_small_ovf.push(1);
        self.streams.noncanon.push(nbits);
        let nbytes = ((nbits + 7) >> 3) as usize;
        self.streams
            .noncanon
            .extend_from_slice(&raw_bits.to_le_bytes()[..nbytes]);
    }

    #[inline(always)]
    fn push_coord_delta(&mut self, delta: i32) {
        if (-127..=127).contains(&delta) {
            self.streams.res_coord.push(delta as i8 as u8);
        } else {
            self.streams.res_coord.push(0x80);
            self.streams.res_coord_ovf.push(0);
            write_svarint32(&mut self.streams.res_coord_ovf, delta);
        }
    }

    #[inline(always)]
    fn push_coord_noncanon(&mut self, nbits: u8, raw_bits: u64) {
        self.streams.res_coord.push(0x80);
        self.streams.res_coord_ovf.push(1);
        self.streams.noncanon.push(nbits);
        let nbytes = ((nbits + 7) >> 3) as usize;
        self.streams
            .noncanon
            .extend_from_slice(&raw_bits.to_le_bytes()[..nbytes]);
    }

    #[inline]
    fn encode_fixed_u(&mut self, br: &mut FastBitReader, abs_slot: usize, bits: u8) -> Result<()> {
        if bits == 0 {
            return Ok(());
        }
        if bits == 1 {
            let b = br.read_bit()? as u8;
            self.streams.res_bool.push(b);
            return Ok(());
        }
        let raw = br.read_bits(bits)? as u32;
        let delta = if self.use_d2 {
            let [p1_i, p2_i] = self.arena.state_d2[abs_slot];
            let p1 = p1_i as u32;
            let d = if bits == 32 {
                raw.wrapping_sub(p1) as i32
            } else {
                let mask = (1u32 << bits) - 1;
                let pred = if (8..=16).contains(&bits) {
                    p1.wrapping_mul(2).wrapping_sub(p2_i as u32) & mask
                } else {
                    p1
                };
                let d_u = raw.wrapping_sub(pred) & mask;
                let shift = 32 - bits;
                ((d_u << shift) as i32) >> shift
            };
            self.arena.state_d2[abs_slot] = [raw as i32, p1_i];
            d
        } else {
            let p1 = self.arena.prev1[abs_slot] as u32;
            let d = if bits == 32 {
                raw.wrapping_sub(p1) as i32
            } else {
                let mask = (1u32 << bits) - 1;
                let d_u = raw.wrapping_sub(p1) & mask;
                let shift = 32 - bits;
                ((d_u << shift) as i32) >> shift
            };
            self.arena.prev1[abs_slot] = raw as i32;
            d
        };
        self.push_small_delta(delta);
        Ok(())
    }

    #[inline]
    fn encode_varint_prop(
        &mut self,
        br: &mut FastBitReader,
        abs_slot: usize,
        signed: bool,
    ) -> Result<()> {
        let start = br.pos();
        let (raw_u32, blen) = br.read_varint32_with_len()?;
        if blen != minimal_varint32_len(raw_u32) {
            let end = br.pos();
            br.set_pos(start)?;
            let nbits = (end - start) as u8;
            let raw_bits = br.read_bits(nbits)?;
            self.push_small_noncanon(nbits, raw_bits);
            return Ok(());
        }
        let val: i32 = if signed {
            ((raw_u32 >> 1) as i32) ^ -((raw_u32 & 1) as i32)
        } else {
            raw_u32 as i32
        };
        let prev = if self.use_d2 {
            let p = self.arena.state_d2[abs_slot][0];
            self.arena.state_d2[abs_slot] = [val, p];
            p
        } else {
            let p = self.arena.prev1[abs_slot];
            self.arena.prev1[abs_slot] = val;
            p
        };
        self.push_small_delta(val.wrapping_sub(prev));
        Ok(())
    }

    #[inline(always)]
    fn push_coord_fp(&mut self, abs_slot: usize, fp: i32) {
        let pred = if self.use_d2 {
            let [p1, p2] = self.arena.state_d2[abs_slot];
            self.arena.state_d2[abs_slot] = [fp, p1];
            p1.wrapping_mul(2).wrapping_sub(p2)
        } else {
            let p1 = self.arena.prev1[abs_slot];
            self.arena.prev1[abs_slot] = fp;
            p1
        };
        self.push_coord_delta(fp.wrapping_sub(pred));
    }

    #[inline]
    fn encode_coord(&mut self, br: &mut FastBitReader, abs_slot: usize) -> Result<()> {
        let start = br.pos();
        let has_int = br.read_bit()?;
        let has_frac = br.read_bit()?;
        if !has_int && !has_frac {
            self.push_coord_fp(abs_slot, 0);
            return Ok(());
        }
        let sign = br.read_bit()?;
        let int_val = if has_int {
            br.read_bits(14)? as i32 + 1
        } else {
            0
        };
        let frac = if has_frac { br.read_bits(5)? as i32 } else { 0 };
        if has_frac && frac == 0 {
            let nbits = (br.pos() - start) as u8;
            br.set_pos(start)?;
            let raw_bits = br.read_bits(nbits)?;
            self.push_coord_noncanon(nbits, raw_bits);
            return Ok(());
        }
        let mag = (int_val << 5) | frac;
        let fp = if sign { -mag } else { mag };
        self.push_coord_fp(abs_slot, fp);
        Ok(())
    }

    #[inline]
    fn encode_coord_mp(
        &mut self,
        br: &mut FastBitReader,
        abs_slot: usize,
        low_prec: bool,
    ) -> Result<()> {
        let start = br.pos();
        let in_bounds = br.read_bit()?;
        let has_int = br.read_bit()?;
        let sign = br.read_bit()?;
        let int_val = if has_int {
            br.read_bits(if in_bounds { 11 } else { 14 })? as i32 + 1
        } else {
            0
        };
        let frac_bits = if low_prec { 3 } else { 5 };
        let frac = br.read_bits(frac_bits)? as i32;
        if in_bounds != (int_val < 2048) || (int_val == 0 && frac == 0 && sign) {
            let nbits = (br.pos() - start) as u8;
            br.set_pos(start)?;
            let raw_bits = br.read_bits(nbits)?;
            self.push_coord_noncanon(nbits, raw_bits);
            return Ok(());
        }
        let mag = (int_val << frac_bits) | frac;
        let fp = if sign { -mag } else { mag };
        self.push_coord_fp(abs_slot, fp);
        Ok(())
    }

    #[inline]
    fn encode_coord_mp_int(&mut self, br: &mut FastBitReader, abs_slot: usize) -> Result<()> {
        let start = br.pos();
        let in_bounds = br.read_bit()?;
        let has_int = br.read_bit()?;
        if !has_int {
            if !in_bounds {
                let nbits = (br.pos() - start) as u8;
                br.set_pos(start)?;
                let raw_bits = br.read_bits(nbits)?;
                self.push_coord_noncanon(nbits, raw_bits);
                return Ok(());
            }
            self.push_coord_fp(abs_slot, 0);
            return Ok(());
        }
        let sign = br.read_bit()?;
        let int_val = br.read_bits(if in_bounds { 11 } else { 14 })? as i32 + 1;
        if in_bounds != (int_val < 2048) {
            let nbits = (br.pos() - start) as u8;
            br.set_pos(start)?;
            let raw_bits = br.read_bits(nbits)?;
            self.push_coord_noncanon(nbits, raw_bits);
            return Ok(());
        }
        let fp = if sign { -int_val } else { int_val };
        self.push_coord_fp(abs_slot, fp);
        Ok(())
    }

    #[inline]
    fn encode_normal(&mut self, br: &mut FastBitReader, abs_slot: usize) -> Result<()> {
        let raw = br.read_bits(12)? as u32;
        let sign = (raw & 1) != 0;
        let frac = (raw >> 1) as i32;
        if sign && frac == 0 {
            self.push_small_noncanon(12, raw as u64);
            return Ok(());
        }
        let fp = if sign { -frac } else { frac };
        let prev = if self.use_d2 {
            let p = self.arena.state_d2[abs_slot][0];
            self.arena.state_d2[abs_slot] = [fp, p];
            p
        } else {
            let p = self.arena.prev1[abs_slot];
            self.arena.prev1[abs_slot] = fp;
            p
        };
        self.push_small_delta(fp.wrapping_sub(prev));
        Ok(())
    }

    #[inline]
    fn encode_float32(&mut self, br: &mut FastBitReader, abs_slot: usize) -> Result<()> {
        let raw = br.read_u32()?;
        let val: u32 = if self.f32_shuf {
            let [p1, p2] = if self.use_d2 {
                let st = self.arena.state_d2[abs_slot];
                self.arena.state_d2[abs_slot] = [raw as i32, st[0]];
                st
            } else {
                let p = self.arena.prev1[abs_slot];
                self.arena.prev1[abs_slot] = raw as i32;
                [p, p]
            };
            raw ^ predict_f32_d2(p1, p2)
        } else {
            let ord = float_to_ordered_u32(raw) as i32;
            let prev = if self.use_d2 {
                let p = self.arena.state_d2[abs_slot][0];
                self.arena.state_d2[abs_slot] = [ord, p];
                p
            } else {
                let p = self.arena.prev1[abs_slot];
                self.arena.prev1[abs_slot] = ord;
                p
            };
            let delta = ord.wrapping_sub(prev);
            ((delta << 1) ^ (delta >> 31)) as u32
        };

        let tag = if val == 0 {
            0u8
        } else if val <= 0xFFFF {
            1u8
        } else if val <= 0x00FF_FFFF {
            2u8
        } else {
            3u8
        };
        let shift = (self.f32_tag_count & 3) * 2;
        if shift == 0 {
            self.streams.f32_0.push(tag);
        } else {
            *self.streams.f32_0.last_mut().unwrap() |= tag << shift;
        }
        self.f32_tag_count += 1;

        let dst = if self.f32_shuf {
            &mut self.streams.f32_raw
        } else {
            &mut self.streams.f32_1
        };
        let le = val.to_le_bytes();
        match tag {
            0 => {}
            1 => dst.extend_from_slice(&le[..2]),
            2 => dst.extend_from_slice(&le[..3]),
            _ => dst.extend_from_slice(&le),
        }
        Ok(())
    }
}

pub struct PacketEntitiesDecoder<'a> {
    pub schema: &'a DemoSchema,
    pub templates: &'a CompiledTemplates,
    pub arena: EntityArena,
    pub use_d2: bool,
    pub f32_shuf: bool,
    msg_hdr: &'a [u8],
    ent_ctrl: &'a [u8],
    ent_ovf: &'a [u8],
    enter_meta: &'a [u8],
    removed: &'a [u8],
    prop_pat: &'a [u8],
    custom_props: &'a [u8],
    res_bool: &'a [u8],
    res_small: &'a [u8],
    res_small_ovf: &'a [u8],
    res_coord: &'a [u8],
    res_coord_ovf: &'a [u8],
    f32_0: &'a [u8],
    f32_1: &'a [u8],
    f32_raw: &'a [u8],
    strings: &'a [u8],
    misc_bits: &'a [u8],
    noncanon: &'a [u8],
    extra_bits: &'a [u8],

    mh_pos: usize,
    ec_pos: usize,
    eo_pos: usize,
    em_pos: usize,
    rm_pos: usize,
    pp_pos: usize,
    cp_pos: usize,
    rb_pos: usize,
    rs_pos: usize,
    rso_pos: usize,
    rc_pos: usize,
    rco_pos: usize,
    f32_idx: usize,
    f32_pay_pos: usize,
    str_pos: usize,
    mb_pos: usize,
    nc_pos: usize,
    eb_pos: usize,

    prev_max_entries: u16,
    prev_delta: u32,
}

#[derive(Clone, Copy)]
enum OvfRes {
    Delta(i32),
    Noncanon(u64, u8),
    Eof,
}

#[inline(always)]
unsafe fn put_bits_raw(out_ptr: &mut *mut u8, accum: &mut u64, nbits: &mut u32, v: u64, n_b: u32) {
    let nb = *nbits;
    let acc = *accum | (v << nb);
    let total = nb + n_b;
    if total >= 64 {
        ((*out_ptr) as *mut u64).write_unaligned(acc.to_le());
        *out_ptr = (*out_ptr).add(8);
        *accum = if nb == 0 { 0 } else { v >> (64 - nb) };
        *nbits = total - 64;
    } else {
        *accum = acc;
        *nbits = total;
    }
}

#[inline(always)]
unsafe fn put_hdr_and_any_raw(
    out_ptr: &mut *mut u8,
    accum: &mut u64,
    nbits: &mut u32,
    hb: u16,
    hnb: u8,
    v: u64,
    vnb: u8,
) {
    let hnb32 = hnb as u32;
    let vnb32 = vnb as u32;
    if hnb32 + vnb32 <= 56 {
        put_bits_raw(out_ptr, accum, nbits, (hb as u64) | (v << hnb32), hnb32 + vnb32);
    } else {
        put_bits_raw(out_ptr, accum, nbits, hb as u64, hnb32);
        if vnb32 <= 56 {
            put_bits_raw(out_ptr, accum, nbits, v, vnb32);
        } else {
            put_bits_raw(out_ptr, accum, nbits, v & 0xFFFF_FFFF, 32);
            put_bits_raw(out_ptr, accum, nbits, v >> 32, vnb32 - 32);
        }
    }
}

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

#[inline(always)]
fn read_svarint32_opt(data: &[u8], pos: &mut usize) -> Option<i32> {
    let zz = read_uvarint32_opt(data, pos)?;
    Some(((zz >> 1) as i32) ^ -((zz & 1) as i32))
}

#[cold]
#[inline(never)]
fn read_noncanon_bits_slice(noncanon: &[u8], nc_pos: &mut usize) -> Option<(u64, u8)> {
    let p = *nc_pos;
    if p >= noncanon.len() {
        return None;
    }
    let nbits = noncanon[p];
    let nbytes = ((nbits + 7) >> 3) as usize;
    if p + 1 + nbytes > noncanon.len() {
        return None;
    }
    let mut raw = 0u64;
    for i in 0..nbytes {
        raw |= (noncanon[p + 1 + i] as u64) << (i * 8);
    }
    *nc_pos = p + 1 + nbytes;
    Some((raw, nbits))
}

#[inline(always)]
fn read_ovf_inline(ovf: &[u8], opos: &mut usize, noncanon: &[u8], nc_pos: &mut usize) -> OvfRes {
    let p = *opos;
    if p >= ovf.len() {
        return OvfRes::Eof;
    }
    let tag = ovf[p];
    *opos = p + 1;
    if tag == 0 {
        match read_svarint32_opt(ovf, opos) {
            Some(d) => OvfRes::Delta(d),
            None => OvfRes::Eof,
        }
    } else {
        match read_noncanon_bits_slice(noncanon, nc_pos) {
            Some((r, nb)) => OvfRes::Noncanon(r, nb),
            None => OvfRes::Eof,
        }
    }
}

#[inline(always)]
fn update_arena_val<const USE_D2: bool>(
    p1_base: *mut i32,
    sd2_base: *mut [i32; 2],
    slot: usize,
    val: i32,
) {
    unsafe {
        if USE_D2 {
            let p1 = (*sd2_base.add(slot))[0];
            *sd2_base.add(slot) = [val, p1];
        } else {
            *p1_base.add(slot) = val;
        }
    }
}

#[inline(always)]
fn dec_coord_mp_one<const USE_D2: bool, const FRAC_BITS: u32>(
    out_ptr: &mut *mut u8,
    accum: &mut u64,
    nbits: &mut u32,
    p1_base: *mut i32,
    sd2_base: *mut [i32; 2],
    slot: usize,
    is_first: bool,
    hbits: u16,
    hnb: u8,
    res_coord: &[u8],
    rc_pos: &mut usize,
    res_coord_ovf: &[u8],
    rco_pos: &mut usize,
    noncanon: &[u8],
    nc_pos: &mut usize,
) -> bool {
    let b = unsafe { *res_coord.get_unchecked(*rc_pos) as i8 };
    *rc_pos += 1;
    let delta = if b != -128 {
        b as i32
    } else {
        match read_ovf_inline(res_coord_ovf, rco_pos, noncanon, nc_pos) {
            OvfRes::Delta(d) => d,
            OvfRes::Noncanon(nc_raw, nc_nb) => {
                unsafe {
                    if is_first {
                        put_hdr_and_any_raw(out_ptr, accum, nbits, hbits, hnb, nc_raw, nc_nb);
                    } else {
                        put_hdr_and_any_raw(out_ptr, accum, nbits, 0, 0, nc_raw, nc_nb);
                    }
                }
                return true;
            }
            OvfRes::Eof => return false,
        }
    };
    let fp = unsafe {
        if USE_D2 {
            let [p1, p2] = *sd2_base.add(slot);
            let v = p1.wrapping_mul(2).wrapping_sub(p2).wrapping_add(delta);
            *sd2_base.add(slot) = [v, p1];
            v
        } else {
            let p1 = *p1_base.add(slot);
            let v = p1.wrapping_add(delta);
            *p1_base.add(slot) = v;
            v
        }
    };
    let (w, nb) = encode_coord_mp_wire::<FRAC_BITS>(fp);
    unsafe {
        if is_first {
            put_bits_raw(out_ptr, accum, nbits, (hbits as u64) | (w << hnb), hnb as u32 + nb);
        } else {
            put_bits_raw(out_ptr, accum, nbits, w, nb);
        }
    }
    true
}

#[inline(always)]
fn dec_f32_one<const USE_D2: bool, const F32_SHUF: bool>(
    p1_base: *mut i32,
    sd2_base: *mut [i32; 2],
    slot: usize,
    f32_tags: &[u8],
    f32_idx: &mut usize,
    f32_pay: &[u8],
    f32_pay_pos: &mut usize,
) -> u32 {
    const F32_MASK: [u32; 4] = [0, 0xFFFF, 0x00FF_FFFF, 0xFFFF_FFFF];
    const F32_LEN: [usize; 4] = [0, 2, 3, 4];
    let idx = *f32_idx;
    *f32_idx = idx + 1;
    let tag = ((unsafe { *f32_tags.get_unchecked(idx >> 2) } >> ((idx & 3) * 2)) & 3) as usize;
    let pos = *f32_pay_pos;
    let raw4 = unsafe { (f32_pay.as_ptr().add(pos) as *const u32).read_unaligned().to_le() };
    let val = raw4 & F32_MASK[tag];
    *f32_pay_pos = pos + F32_LEN[tag];
    if F32_SHUF {
        let [p1, p2] = unsafe {
            if USE_D2 {
                *sd2_base.add(slot)
            } else {
                let p = *p1_base.add(slot);
                [p, p]
            }
        };
        let r = predict_f32_d2(p1, p2) ^ val;
        unsafe {
            if USE_D2 {
                *sd2_base.add(slot) = [r as i32, p1];
            } else {
                *p1_base.add(slot) = r as i32;
            }
        }
        r
    } else {
        let delta = ((val >> 1) as i32) ^ -((val & 1) as i32);
        let ord = unsafe {
            if USE_D2 {
                let prev = (*sd2_base.add(slot))[0];
                let o = prev.wrapping_add(delta);
                *sd2_base.add(slot) = [o, prev];
                o
            } else {
                let prev = *p1_base.add(slot);
                let o = prev.wrapping_add(delta);
                *p1_base.add(slot) = o;
                o
            }
        };
        ordered_u32_to_float(ord as u32)
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_rare_prop_cold<const USE_D2: bool>(
    bp: BakedProp,
    out_ptr: &mut *mut u8,
    accum: &mut u64,
    nbits: &mut u32,
    p1_base: *mut i32,
    sd2_base: *mut [i32; 2],
    res_small: &[u8],
    rs_pos: &mut usize,
    res_small_ovf: &[u8],
    rso_pos: &mut usize,
    res_coord: &[u8],
    rc_pos: &mut usize,
    res_coord_ovf: &[u8],
    rco_pos: &mut usize,
    noncanon: &[u8],
    nc_pos: &mut usize,
) -> bool {
    let slot = bp.state_slot as usize;
    let mut dec_coord_one = |sl: usize, is_first: bool| -> bool {
        let b = unsafe { *res_coord.get_unchecked(*rc_pos) as i8 };
        *rc_pos += 1;
        let delta = if b != -128 {
            b as i32
        } else {
            match read_ovf_inline(res_coord_ovf, rco_pos, noncanon, nc_pos) {
                OvfRes::Delta(d) => d,
                OvfRes::Noncanon(r, nb) => {
                    unsafe {
                        if is_first {
                            put_hdr_and_any_raw(out_ptr, accum, nbits, bp.hdr_bits, bp.hdr_nbits, r, nb);
                        } else {
                            put_hdr_and_any_raw(out_ptr, accum, nbits, 0, 0, r, nb);
                        }
                    }
                    return true;
                }
                OvfRes::Eof => return false,
            }
        };
        let fp = unsafe {
            if USE_D2 {
                let [p1, p2] = *sd2_base.add(sl);
                let v = p1.wrapping_mul(2).wrapping_sub(p2).wrapping_add(delta);
                *sd2_base.add(sl) = [v, p1];
                v
            } else {
                let p1 = *p1_base.add(sl);
                let v = p1.wrapping_add(delta);
                *p1_base.add(sl) = v;
                v
            }
        };
        let (w, nb) = encode_coord_wire(fp);
        unsafe {
            if is_first {
                put_bits_raw(
                    out_ptr,
                    accum,
                    nbits,
                    (bp.hdr_bits as u64) | (w << bp.hdr_nbits),
                    bp.hdr_nbits as u32 + nb,
                );
            } else {
                put_bits_raw(out_ptr, accum, nbits, w, nb);
            }
        }
        true
    };

    match bp.kind_tag {
        KIND_COORD => dec_coord_one(slot, true),
        KIND_VEC2_COORD => dec_coord_one(slot, true) && dec_coord_one(slot + 1, false),
        KIND_VEC3_COORD => {
            dec_coord_one(slot, true)
                && dec_coord_one(slot + 1, false)
                && dec_coord_one(slot + 2, false)
        }
        KIND_VEC2_COORD_MP => {
            dec_coord_mp_one::<USE_D2, 5>(
                out_ptr, accum, nbits, p1_base, sd2_base, slot, true, bp.hdr_bits, bp.hdr_nbits,
                res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
            ) && dec_coord_mp_one::<USE_D2, 5>(
                out_ptr, accum, nbits, p1_base, sd2_base, slot + 1, false, 0, 0,
                res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
            )
        }
        KIND_VEC3_COORD_MP_LOW => {
            dec_coord_mp_one::<USE_D2, 3>(
                out_ptr, accum, nbits, p1_base, sd2_base, slot, true, bp.hdr_bits, bp.hdr_nbits,
                res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
            ) && dec_coord_mp_one::<USE_D2, 3>(
                out_ptr, accum, nbits, p1_base, sd2_base, slot + 1, false, 0, 0,
                res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
            ) && dec_coord_mp_one::<USE_D2, 3>(
                out_ptr, accum, nbits, p1_base, sd2_base, slot + 2, false, 0, 0,
                res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
            )
        }
        KIND_NORMAL => {
            let b = unsafe { *res_small.get_unchecked(*rs_pos) as i8 };
            *rs_pos += 1;
            let delta = if b != -128 {
                b as i32
            } else {
                match read_ovf_inline(res_small_ovf, rso_pos, noncanon, nc_pos) {
                    OvfRes::Delta(d) => d,
                    OvfRes::Noncanon(r, nb) => {
                        unsafe {
                            put_hdr_and_any_raw(
                                out_ptr, accum, nbits, bp.hdr_bits, bp.hdr_nbits, r, nb,
                            );
                        }
                        return true;
                    }
                    OvfRes::Eof => return false,
                }
            };
            let prev = unsafe {
                if USE_D2 {
                    (*sd2_base.add(slot))[0]
                } else {
                    *p1_base.add(slot)
                }
            };
            let fp = prev.wrapping_add(delta);
            update_arena_val::<USE_D2>(p1_base, sd2_base, slot, fp);
            let w = ((fp < 0) as u64) | ((fp.unsigned_abs() as u64) << 1);
            unsafe {
                put_bits_raw(
                    out_ptr,
                    accum,
                    nbits,
                    (bp.hdr_bits as u64) | (w << bp.hdr_nbits),
                    bp.hdr_nbits as u32 + 12,
                );
            }
            true
        }
        _ => false,
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_tpl_inner<const USE_D2: bool, const F32_SHUF: bool>(
    tpl: &[BakedProp],
    out_ptr: &mut *mut u8,
    accum: &mut u64,
    nbits: &mut u32,
    p1_base: *mut i32,
    sd2_base: *mut [i32; 2],
    res_bool: &[u8],
    rb_pos: &mut usize,
    res_small: &[u8],
    rs_pos: &mut usize,
    res_small_ovf: &[u8],
    rso_pos: &mut usize,
    res_coord: &[u8],
    rc_pos: &mut usize,
    res_coord_ovf: &[u8],
    rco_pos: &mut usize,
    f32_tags: &[u8],
    f32_idx: &mut usize,
    f32_pay: &[u8],
    f32_pay_pos: &mut usize,
    noncanon: &[u8],
    nc_pos: &mut usize,
) -> bool {
    for &bp in tpl {
        let slot = bp.state_slot as usize;
        match bp.kind_tag {
            KIND_FIXED_U => {
                let bits = bp.param;
                if bits == 0 {
                    unsafe { put_bits_raw(out_ptr, accum, nbits, bp.hdr_bits as u64, bp.hdr_nbits as u32) };
                    continue;
                }
                let b = unsafe { *res_small.get_unchecked(*rs_pos) as i8 };
                *rs_pos += 1;
                let delta = if b != -128 {
                    b as i32
                } else {
                    match read_ovf_inline(res_small_ovf, rso_pos, noncanon, nc_pos) {
                        OvfRes::Delta(d) => d,
                        OvfRes::Noncanon(nc_raw, nc_nb) => {
                            unsafe {
                                put_hdr_and_any_raw(
                                    out_ptr, accum, nbits, bp.hdr_bits, bp.hdr_nbits, nc_raw, nc_nb,
                                );
                            }
                            continue;
                        }
                        OvfRes::Eof => return false,
                    }
                };
                let raw = if USE_D2 {
                    let [p1_i, p2_i] = unsafe { *sd2_base.add(slot) };
                    let p1 = p1_i as u32;
                    let r = if bits == 32 {
                        p1.wrapping_add(delta as u32)
                    } else {
                        let mask = (1u32 << bits) - 1;
                        let pred = if (8..=16).contains(&bits) {
                            p1.wrapping_mul(2).wrapping_sub(p2_i as u32) & mask
                        } else {
                            p1
                        };
                        pred.wrapping_add(delta as u32) & mask
                    };
                    unsafe { *sd2_base.add(slot) = [r as i32, p1_i] };
                    r
                } else {
                    let p1 = unsafe { *p1_base.add(slot) } as u32;
                    let r = if bits == 32 {
                        p1.wrapping_add(delta as u32)
                    } else {
                        let mask = (1u32 << bits) - 1;
                        p1.wrapping_add(delta as u32) & mask
                    };
                    unsafe { *p1_base.add(slot) = r as i32 };
                    r
                };
                unsafe {
                    put_bits_raw(
                        out_ptr,
                        accum,
                        nbits,
                        (bp.hdr_bits as u64) | ((raw as u64) << bp.hdr_nbits),
                        bp.hdr_nbits as u32 + bits as u32,
                    );
                }
            }
            KIND_COORD_MP_LOW => {
                if !dec_coord_mp_one::<USE_D2, 3>(
                    out_ptr, accum, nbits, p1_base, sd2_base, slot, true, bp.hdr_bits, bp.hdr_nbits,
                    res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
                ) {
                    return false;
                }
            }
            KIND_FLOAT32 => {
                let raw = dec_f32_one::<USE_D2, F32_SHUF>(
                    p1_base, sd2_base, slot, f32_tags, f32_idx, f32_pay, f32_pay_pos,
                );
                unsafe {
                    put_bits_raw(
                        out_ptr,
                        accum,
                        nbits,
                        (bp.hdr_bits as u64) | ((raw as u64) << bp.hdr_nbits),
                        bp.hdr_nbits as u32 + 32,
                    );
                }
            }
            KIND_VEC2_F32 => {
                let r0 = dec_f32_one::<USE_D2, F32_SHUF>(
                    p1_base, sd2_base, slot, f32_tags, f32_idx, f32_pay, f32_pay_pos,
                );
                unsafe {
                    put_bits_raw(
                        out_ptr,
                        accum,
                        nbits,
                        (bp.hdr_bits as u64) | ((r0 as u64) << bp.hdr_nbits),
                        bp.hdr_nbits as u32 + 32,
                    );
                }
                let r1 = dec_f32_one::<USE_D2, F32_SHUF>(
                    p1_base, sd2_base, slot + 1, f32_tags, f32_idx, f32_pay, f32_pay_pos,
                );
                unsafe { put_bits_raw(out_ptr, accum, nbits, r1 as u64, 32) };
            }
            KIND_VEC3_F32 => {
                let r0 = dec_f32_one::<USE_D2, F32_SHUF>(
                    p1_base, sd2_base, slot, f32_tags, f32_idx, f32_pay, f32_pay_pos,
                );
                unsafe {
                    put_bits_raw(
                        out_ptr,
                        accum,
                        nbits,
                        (bp.hdr_bits as u64) | ((r0 as u64) << bp.hdr_nbits),
                        bp.hdr_nbits as u32 + 32,
                    );
                }
                let r1 = dec_f32_one::<USE_D2, F32_SHUF>(
                    p1_base, sd2_base, slot + 1, f32_tags, f32_idx, f32_pay, f32_pay_pos,
                );
                unsafe { put_bits_raw(out_ptr, accum, nbits, r1 as u64, 32) };
                let r2 = dec_f32_one::<USE_D2, F32_SHUF>(
                    p1_base, sd2_base, slot + 2, f32_tags, f32_idx, f32_pay, f32_pay_pos,
                );
                unsafe { put_bits_raw(out_ptr, accum, nbits, r2 as u64, 32) };
            }
            KIND_VEC3_COORD_MP => {
                if !dec_coord_mp_one::<USE_D2, 5>(
                    out_ptr, accum, nbits, p1_base, sd2_base, slot, true, bp.hdr_bits, bp.hdr_nbits,
                    res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
                ) || !dec_coord_mp_one::<USE_D2, 5>(
                    out_ptr, accum, nbits, p1_base, sd2_base, slot + 1, false, 0, 0,
                    res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
                ) || !dec_coord_mp_one::<USE_D2, 5>(
                    out_ptr, accum, nbits, p1_base, sd2_base, slot + 2, false, 0, 0,
                    res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
                ) {
                    return false;
                }
            }
            KIND_COORD_MP => {
                if !dec_coord_mp_one::<USE_D2, 5>(
                    out_ptr, accum, nbits, p1_base, sd2_base, slot, true, bp.hdr_bits, bp.hdr_nbits,
                    res_coord, rc_pos, res_coord_ovf, rco_pos, noncanon, nc_pos,
                ) {
                    return false;
                }
            }
            KIND_COORD_MP_INT => {
                let b = unsafe { *res_coord.get_unchecked(*rc_pos) as i8 };
                *rc_pos += 1;
                let delta = if b != -128 {
                    b as i32
                } else {
                    match read_ovf_inline(res_coord_ovf, rco_pos, noncanon, nc_pos) {
                        OvfRes::Delta(d) => d,
                        OvfRes::Noncanon(r, nb) => {
                            unsafe {
                                put_hdr_and_any_raw(
                                    out_ptr, accum, nbits, bp.hdr_bits, bp.hdr_nbits, r, nb,
                                );
                            }
                            continue;
                        }
                        OvfRes::Eof => return false,
                    }
                };
                let fp = unsafe {
                    if USE_D2 {
                        let [p1, p2] = *sd2_base.add(slot);
                        let v = p1.wrapping_mul(2).wrapping_sub(p2).wrapping_add(delta);
                        *sd2_base.add(slot) = [v, p1];
                        v
                    } else {
                        let p1 = *p1_base.add(slot);
                        let v = p1.wrapping_add(delta);
                        *p1_base.add(slot) = v;
                        v
                    }
                };
                let (w, nb) = encode_coord_mp_int_wire(fp);
                unsafe {
                    put_bits_raw(
                        out_ptr,
                        accum,
                        nbits,
                        (bp.hdr_bits as u64) | (w << bp.hdr_nbits),
                        bp.hdr_nbits as u32 + nb,
                    );
                }
            }
            KIND_BOOL => {
                let b = unsafe { *res_bool.get_unchecked(*rb_pos) };
                *rb_pos += 1;
                unsafe {
                    put_bits_raw(
                        out_ptr,
                        accum,
                        nbits,
                        (bp.hdr_bits as u64) | ((b as u64) << bp.hdr_nbits),
                        bp.hdr_nbits as u32 + 1,
                    );
                }
            }
            KIND_VARINT_U | KIND_VARINT_S => {
                let b = unsafe { *res_small.get_unchecked(*rs_pos) as i8 };
                *rs_pos += 1;
                let delta = if b != -128 {
                    b as i32
                } else {
                    match read_ovf_inline(res_small_ovf, rso_pos, noncanon, nc_pos) {
                        OvfRes::Delta(d) => d,
                        OvfRes::Noncanon(r, nb) => {
                            unsafe {
                                put_hdr_and_any_raw(
                                    out_ptr, accum, nbits, bp.hdr_bits, bp.hdr_nbits, r, nb,
                                );
                            }
                            continue;
                        }
                        OvfRes::Eof => return false,
                    }
                };
                let prev = unsafe {
                    if USE_D2 {
                        (*sd2_base.add(slot))[0]
                    } else {
                        *p1_base.add(slot)
                    }
                };
                let val = prev.wrapping_add(delta);
                update_arena_val::<USE_D2>(p1_base, sd2_base, slot, val);
                let mut raw_u32 = if bp.kind_tag == KIND_VARINT_S {
                    ((val << 1) ^ (val >> 31)) as u32
                } else {
                    val as u32
                };
                if raw_u32 < 0x80 {
                    unsafe {
                        put_bits_raw(
                            out_ptr,
                            accum,
                            nbits,
                            (bp.hdr_bits as u64) | ((raw_u32 as u64) << bp.hdr_nbits),
                            bp.hdr_nbits as u32 + 8,
                        );
                    }
                } else {
                    unsafe {
                        put_bits_raw(out_ptr, accum, nbits, bp.hdr_bits as u64, bp.hdr_nbits as u32);
                        while raw_u32 > 0x7F {
                            put_bits_raw(out_ptr, accum, nbits, ((raw_u32 & 0x7F) | 0x80) as u64, 8);
                            raw_u32 >>= 7;
                        }
                        put_bits_raw(out_ptr, accum, nbits, raw_u32 as u64, 8);
                    }
                }
            }
            _ => {
                if !decode_rare_prop_cold::<USE_D2>(
                    bp, out_ptr, accum, nbits, p1_base, sd2_base,
                    res_small, rs_pos, res_small_ovf, rso_pos,
                    res_coord, rc_pos, res_coord_ovf, rco_pos,
                    noncanon, nc_pos,
                ) {
                    return false;
                }
            }
        }
    }
    unsafe { put_bits_raw(out_ptr, accum, nbits, 0, 1) };
    true
}

impl<'a> PacketEntitiesDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        schema: &'a DemoSchema,
        templates: &'a CompiledTemplates,
        arena: EntityArena,
        use_d2: bool,
        f32_shuf: bool,
        msg_hdr: &'a [u8],
        ent_ctrl: &'a [u8],
        ent_ovf: &'a [u8],
        enter_meta: &'a [u8],
        removed: &'a [u8],
        prop_pat: &'a [u8],
        custom_props: &'a [u8],
        res_bool: &'a [u8],
        res_small: &'a [u8],
        res_small_ovf: &'a [u8],
        res_coord: &'a [u8],
        res_coord_ovf: &'a [u8],
        f32_0: &'a [u8],
        f32_1: &'a [u8],
        f32_raw: &'a [u8],
        strings: &'a [u8],
        misc_bits: &'a [u8],
        noncanon: &'a [u8],
        extra_bits: &'a [u8],
    ) -> Self {
        Self {
            schema,
            templates,
            arena,
            use_d2,
            f32_shuf,
            msg_hdr,
            ent_ctrl,
            ent_ovf,
            enter_meta,
            removed,
            prop_pat,
            custom_props,
            res_bool,
            res_small,
            res_small_ovf,
            res_coord,
            res_coord_ovf,
            f32_0,
            f32_1,
            f32_raw,
            strings,
            misc_bits,
            noncanon,
            extra_bits,
            mh_pos: 0,
            ec_pos: 0,
            eo_pos: 0,
            em_pos: 0,
            rm_pos: 0,
            pp_pos: 0,
            cp_pos: 0,
            rb_pos: 0,
            rs_pos: 0,
            rso_pos: 0,
            rc_pos: 0,
            rco_pos: 0,
            f32_idx: 0,
            f32_pay_pos: 0,
            str_pos: 0,
            mb_pos: 0,
            nc_pos: 0,
            eb_pos: 0,
            prev_max_entries: 0,
            prev_delta: 0,
        }
    }

    pub fn decode_message<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
    ) -> Result<()> {
        if self.mh_pos >= self.msg_hdr.len() {
            bail!("pe msg_hdr EOF");
        }
        let hflags = self.msg_hdr[self.mh_pos];
        self.mh_pos += 1;
        let has_delta = (hflags & 1) != 0;
        let base_line = (hflags & 2) != 0;
        let updated_base_line = (hflags & 4) != 0;
        let max_entries = if (hflags & 8) != 0 {
            self.prev_max_entries
        } else {
            let v = u16::from_le_bytes(
                self.msg_hdr[self.mh_pos..self.mh_pos + 2]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("pe max_entries EOF"))?,
            );
            self.mh_pos += 2;
            self.prev_max_entries = v;
            v
        };
        let delta = if !has_delta {
            0
        } else if (hflags & 16) != 0 {
            self.prev_delta = self.prev_delta.wrapping_add(1);
            self.prev_delta
        } else {
            let d = read_svarint32(self.msg_hdr, &mut self.mh_pos)?;
            self.prev_delta = self.prev_delta.wrapping_add(d as u32);
            self.prev_delta
        };
        let updated_entries = read_uvarint32(self.msg_hdr, &mut self.mh_pos)? as usize;

        bw.write_bits(max_entries as u64, 11);
        bw.write_bit(has_delta);
        if has_delta {
            bw.write_u32(delta);
        }
        bw.write_bit(base_line);
        bw.write_bits(updated_entries as u64, 11);
        let len_patch_pos = bw.bit_len();
        bw.write_bits(0, 20);
        bw.write_bit(updated_base_line);
        let body_start = bw.bit_len();

        let (mut out_ptr, mut accum, mut nbits) = bw.into_raw_parts();
        let out_end = unsafe { bw.buf.as_mut_ptr().add(bw.buf.len()) };
        let mut ec_pos = self.ec_pos;
        let mut eo_pos = self.eo_pos;
        let mut em_pos = self.em_pos;
        let mut pp_pos = self.pp_pos;
        let mut rb_pos = self.rb_pos;
        let mut rs_pos = self.rs_pos;
        let mut rso_pos = self.rso_pos;
        let mut rc_pos = self.rc_pos;
        let mut rco_pos = self.rco_pos;
        let mut f32_idx = self.f32_idx;
        let mut f32_pay_pos = self.f32_pay_pos;
        let mut nc_pos = self.nc_pos;
        let mut last_index: i32 = -1;
        let f32_pay = if F32_SHUF { self.f32_raw } else { self.f32_1 };

        macro_rules! sync_all {
            () => {
                bw.update_from_raw_parts(out_ptr, accum, nbits);
                self.ec_pos = ec_pos;
                self.eo_pos = eo_pos;
                self.em_pos = em_pos;
                self.pp_pos = pp_pos;
                self.rb_pos = rb_pos;
                self.rs_pos = rs_pos;
                self.rso_pos = rso_pos;
                self.rc_pos = rc_pos;
                self.rco_pos = rco_pos;
                self.f32_idx = f32_idx;
                self.f32_pay_pos = f32_pay_pos;
                self.nc_pos = nc_pos;
            };
        }

        macro_rules! reload_all {
            () => {
                let p = bw.into_raw_parts();
                out_ptr = p.0;
                accum = p.1;
                nbits = p.2;
                ec_pos = self.ec_pos;
                eo_pos = self.eo_pos;
                em_pos = self.em_pos;
                pp_pos = self.pp_pos;
                rb_pos = self.rb_pos;
                rs_pos = self.rs_pos;
                rso_pos = self.rso_pos;
                rc_pos = self.rc_pos;
                rco_pos = self.rco_pos;
                f32_idx = self.f32_idx;
                f32_pay_pos = self.f32_pay_pos;
                nc_pos = self.nc_pos;
            };
        }

        for _ in 0..updated_entries {
            if ec_pos >= self.ent_ctrl.len() {
                bail!("pe ent_ctrl EOF");
            }
            let ec = unsafe { *self.ent_ctrl.get_unchecked(ec_pos) };
            ec_pos += 1;

            if ec == 192 || unsafe { out_end.offset_from(out_ptr) } < 24 {
                sync_all!();
                self.decode_entity_slow::<USE_D2, F32_SHUF>(bw, &mut last_index, ec)?;
                reload_all!();
                continue;
            }

            let mut fused_pat0 = false;
            let (utype, diff) = if (193..=240).contains(&ec) {
                fused_pat0 = true;
                (0u8, (ec - 193) as u32)
            } else if ec < 192 {
                (ec >> 6, (ec & 63) as u32)
            } else if ec == 252 {
                let d = match read_uvarint32_opt(self.ent_ovf, &mut eo_pos) {
                    Some(v) => v,
                    None => bail!("pe ent_ovf EOF"),
                };
                (3u8, d)
            } else if ec >= 253 {
                let d = match read_uvarint32_opt(self.ent_ovf, &mut eo_pos) {
                    Some(v) => v,
                    None => bail!("pe ent_ovf EOF"),
                };
                (ec - 253, d)
            } else {
                bail!("invalid ent_ctrl {}", ec);
            };

            let index = last_index + diff as i32 + 1;
            if index < 0 || index >= MAX_ENTITIES as i32 {
                bail!("decoded invalid entity index {}", index);
            }
            last_index = index;
            let idx = index as usize;

            let (bv_bits, bv_nbits) = encode_bit_var(diff);
            unsafe {
                put_bits_raw(
                    &mut out_ptr,
                    &mut accum,
                    &mut nbits,
                    bv_bits | ((utype as u64) << bv_nbits),
                    bv_nbits as u32 + 2,
                );
            }

            let (cid, slot_base) = match utype {
                0 => {
                    let cid = self.arena.entity_class[idx];
                    if cid == UNKNOWN_CLASS {
                        bail!("decoded Preserve on unknown entity {}", idx);
                    }
                    let sb = match self.arena.ensure_slot_existing(idx) {
                        Some(o) => o,
                        None => {
                            let ns = self.templates.class_slots(cid as usize);
                            self.arena.ensure_slot(idx, cid, ns)
                        }
                    };
                    (cid, sb)
                }
                2 => {
                    if em_pos + 4 > self.enter_meta.len() {
                        bail!("pe enter_meta EOF");
                    }
                    let cid = u16::from_le_bytes(
                        self.enter_meta[em_pos..em_pos + 2].try_into().unwrap(),
                    );
                    let serial = u16::from_le_bytes(
                        self.enter_meta[em_pos + 2..em_pos + 4].try_into().unwrap(),
                    );
                    em_pos += 4;
                    let cbits = self.schema.class_bits;
                    unsafe {
                        put_bits_raw(
                            &mut out_ptr,
                            &mut accum,
                            &mut nbits,
                            (cid as u64) | ((serial as u64) << cbits),
                            cbits as u32 + 10,
                        );
                    }
                    let ns = self.templates.class_slots(cid as usize);
                    let sb = self.arena.ensure_slot(idx, cid, ns);
                    (cid, sb)
                }
                1 => continue,
                _ => {
                    self.arena.delete_entity(idx);
                    continue;
                }
            };

            let tpl_id = if fused_pat0 {
                let last = self.arena.entity_last_tpl[idx];
                if last == 0 {
                    bail!("fused pat0 with no last_tpl for ent {}", idx);
                }
                last
            } else {
                if pp_pos >= self.prop_pat.len() {
                    bail!("pe prop_pat EOF");
                }
                let pat = unsafe { *self.prop_pat.get_unchecked(pp_pos) };
                pp_pos += 1;

                if pat == 254 {
                    unsafe { put_bits_raw(&mut out_ptr, &mut accum, &mut nbits, 0, 1) };
                    continue;
                }
                if pat == 255 {
                    sync_all!();
                    self.decode_custom_props::<USE_D2, F32_SHUF>(bw, cid, slot_base)?;
                    reload_all!();
                    continue;
                }
                if pat == 0 {
                    let last = self.arena.entity_last_tpl[idx];
                    if last == 0 {
                        bail!("pat==0 with no last_tpl for ent {}", idx);
                    }
                    last
                } else {
                    self.arena.entity_last_tpl[idx] = pat as u16;
                    pat as u16
                }
            };

            let (tpl, meta) = self.templates.get_tpl_with_meta(cid as usize, tpl_id);
            let f32_ok = meta.n_f32 == 0
                || (((f32_idx + meta.n_f32 as usize + 3) >> 2) <= self.f32_0.len()
                    && f32_pay_pos + meta.n_f32 as usize * 4 + 4 <= f32_pay.len());

            let has_headroom = !meta.has_varlen
                && unsafe { out_end.offset_from(out_ptr) } >= (meta.max_out_bytes as isize + 24)
                && rb_pos + meta.n_bool as usize <= self.res_bool.len()
                && rs_pos + meta.n_small as usize <= self.res_small.len()
                && rc_pos + meta.n_coord as usize <= self.res_coord.len()
                && f32_ok;

            if !has_headroom {
                sync_all!();
                self.decode_tpl_checked::<USE_D2, F32_SHUF>(bw, tpl, slot_base)?;
                reload_all!();
                continue;
            }

            let p1_base = if USE_D2 {
                std::ptr::null_mut()
            } else {
                unsafe { self.arena.prev1.as_mut_ptr().add(slot_base) }
            };
            let sd2_base = if USE_D2 {
                unsafe { self.arena.state_d2.as_mut_ptr().add(slot_base) }
            } else {
                std::ptr::null_mut()
            };

            if !decode_tpl_inner::<USE_D2, F32_SHUF>(
                tpl,
                &mut out_ptr,
                &mut accum,
                &mut nbits,
                p1_base,
                sd2_base,
                self.res_bool,
                &mut rb_pos,
                self.res_small,
                &mut rs_pos,
                self.res_small_ovf,
                &mut rso_pos,
                self.res_coord,
                &mut rc_pos,
                self.res_coord_ovf,
                &mut rco_pos,
                self.f32_0,
                &mut f32_idx,
                f32_pay,
                &mut f32_pay_pos,
                self.noncanon,
                &mut nc_pos,
            ) {
                bail!("pe stream EOF in fast tpl");
            }
        }

        sync_all!();

        if has_delta {
            let rcount = read_uvarint32(self.removed, &mut self.rm_pos)? as usize;
            if self.rm_pos + rcount * 2 > self.removed.len() {
                bail!("pe removed EOF");
            }
            for _ in 0..rcount {
                let r = u16::from_le_bytes(
                    self.removed[self.rm_pos..self.rm_pos + 2]
                        .try_into()
                        .unwrap(),
                );
                self.rm_pos += 2;
                bw.write_bit(true);
                bw.write_bits(r as u64, 11);
                if (r as usize) < MAX_ENTITIES {
                    self.arena.delete_entity(r as usize);
                }
            }
            bw.write_bit(false);
        }

        if (hflags & 32) != 0 {
            let extra = read_uvarint32(self.extra_bits, &mut self.eb_pos)? as usize;
            let nbytes = (extra + 7) >> 3;
            if self.eb_pos + nbytes > self.extra_bits.len() {
                bail!("pe extra_bits EOF");
            }
            bw.write_raw_bits_from_bytes(&self.extra_bits[self.eb_pos..self.eb_pos + nbytes], extra);
            self.eb_pos += nbytes;
        }

        let body_len = (bw.bit_len() - body_start) as u64;
        bw.patch_bits(len_patch_pos, body_len, 20);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn decode_entity_slow<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        last_index: &mut i32,
        ec: u8,
    ) -> Result<()> {
        let mut fused_pat0 = false;
        let (utype, diff, raw_ty_opt) = if (193..=240).contains(&ec) {
            fused_pat0 = true;
            (0u8, (ec - 193) as u32, None)
        } else if ec < 192 {
            (ec >> 6, (ec & 63) as u32, None)
        } else if ec == 252 {
            (3, read_uvarint32(self.ent_ovf, &mut self.eo_pos)?, None)
        } else if ec >= 253 {
            (
                ec - 253,
                read_uvarint32(self.ent_ovf, &mut self.eo_pos)?,
                None,
            )
        } else {
            if self.eo_pos >= self.ent_ovf.len() {
                bail!("pe ent_ovf EOF");
            }
            let packed = self.ent_ovf[self.eo_pos];
            self.eo_pos += 1;
            let diff = read_uvarint32(self.ent_ovf, &mut self.eo_pos)?;
            (packed >> 2, diff, Some(packed & 3))
        };

        let index = *last_index + diff as i32 + 1;
        if index < 0 || index >= MAX_ENTITIES as i32 {
            bail!("decoded invalid entity index {}", index);
        }
        *last_index = index;
        let idx = index as usize;

        if let Some(raw_ty) = raw_ty_opt {
            bw.write_bits(raw_ty as u64, 2);
            let nbits = match raw_ty {
                0 => 4,
                1 => 8,
                2 => 12,
                _ => 32,
            };
            bw.write_bits(diff as u64, nbits);
        } else {
            bw.write_bit_var(diff);
        }
        bw.write_bits(utype as u64, 2);

        match utype {
            2 => {
                if self.em_pos + 4 > self.enter_meta.len() {
                    bail!("pe enter_meta EOF");
                }
                let cid = u16::from_le_bytes(
                    self.enter_meta[self.em_pos..self.em_pos + 2]
                        .try_into()
                        .unwrap(),
                );
                let serial = u16::from_le_bytes(
                    self.enter_meta[self.em_pos + 2..self.em_pos + 4]
                        .try_into()
                        .unwrap(),
                );
                self.em_pos += 4;
                bw.write_bits(cid as u64, self.schema.class_bits);
                bw.write_bits(serial as u64, 10);
                let num_slots = self.templates.class_slots(cid as usize);
                let slot_base = self.arena.ensure_slot(idx, cid, num_slots);
                self.decode_entity_update::<USE_D2, F32_SHUF>(bw, idx, cid, slot_base, false)?;
            }
            0 => {
                let cid = self.arena.entity_class[idx];
                if cid == UNKNOWN_CLASS {
                    bail!("decoded Preserve on unknown entity {}", idx);
                }
                let num_slots = self.templates.class_slots(cid as usize);
                let slot_base = self.arena.ensure_slot(idx, cid, num_slots);
                self.decode_entity_update::<USE_D2, F32_SHUF>(
                    bw, idx, cid, slot_base, fused_pat0,
                )?;
            }
            1 => {}
            _ => {
                self.arena.delete_entity(idx);
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn decode_custom_props<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        cid: u16,
        slot_base: usize,
    ) -> Result<()> {
        let cls = &self.schema.classes[cid as usize];
        let count = read_uvarint32(self.custom_props, &mut self.cp_pos)? as usize;
        let mut prev_p: i32 = -1;
        for _ in 0..count {
            let code = read_uvarint32(self.custom_props, &mut self.cp_pos)?;
            let diff = code >> 1;
            let pidx = (prev_p + diff as i32 + 1) as usize;
            prev_p = pidx as i32;
            bw.write_bit(true);
            if (code & 1) == 0 {
                bw.write_bit_var(diff);
            } else {
                if self.cp_pos >= self.custom_props.len() {
                    bail!("custom_props ty EOF");
                }
                let raw_ty = self.custom_props[self.cp_pos];
                self.cp_pos += 1;
                bw.write_bits(raw_ty as u64, 2);
                let nbits = match raw_ty {
                    0 => 4,
                    1 => 8,
                    2 => 12,
                    _ => 32,
                };
                bw.write_bits(diff as u64, nbits);
            }
            let pdef = &cls.props[pidx];
            let mapped = self.templates.remap_slot(cid as usize, pidx, pdef.state_slot);
            self.decode_prop_kind::<USE_D2, F32_SHUF>(bw, slot_base + mapped, pdef.kind)?;
        }
        bw.write_bit(false);
        Ok(())
    }

    #[inline]
    fn decode_entity_update<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        ent_idx: usize,
        cid: u16,
        slot_base: usize,
        fused_pat0: bool,
    ) -> Result<()> {
        let pat = if fused_pat0 {
            0
        } else {
            if self.pp_pos >= self.prop_pat.len() {
                bail!("pe prop_pat EOF");
            }
            let p = self.prop_pat[self.pp_pos];
            self.pp_pos += 1;
            p
        };

        if pat == 254 {
            bw.write_bit(false);
            return Ok(());
        }

        if pat != 255 {
            let tpl_id = if pat == 0 {
                let last = self.arena.entity_last_tpl[ent_idx];
                if last == 0 {
                    bail!("pat==0 with no last_tpl for ent {}", ent_idx);
                }
                last
            } else {
                self.arena.entity_last_tpl[ent_idx] = pat as u16;
                pat as u16
            };
            let (tpl, _) = self.templates.get_tpl_with_meta(cid as usize, tpl_id);
            return self.decode_tpl_checked::<USE_D2, F32_SHUF>(bw, tpl, slot_base);
        }

        self.decode_custom_props::<USE_D2, F32_SHUF>(bw, cid, slot_base)
    }

    #[cold]
    #[inline(never)]
    fn decode_tpl_checked<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        tpl: &[BakedProp],
        slot_base: usize,
    ) -> Result<()> {
        for bp in tpl {
            bw.write_bits_masked(bp.hdr_bits as u64, bp.hdr_nbits);
            self.decode_baked_prop::<USE_D2, F32_SHUF>(
                bw,
                slot_base + bp.state_slot as usize,
                bp.kind_tag,
                bp.param,
            )?;
        }
        bw.write_bit(false);
        Ok(())
    }

    #[inline(always)]
    fn decode_baked_prop<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        abs_slot: usize,
        kind_tag: u8,
        param: u8,
    ) -> Result<()> {
        match kind_tag {
            KIND_BOOL => {
                if self.rb_pos >= self.res_bool.len() {
                    bail!("pe res_bool EOF");
                }
                let b = self.res_bool[self.rb_pos];
                self.rb_pos += 1;
                bw.write_bits_masked(b as u64, 1);
                Ok(())
            }
            KIND_FIXED_U => self.decode_fixed_u::<USE_D2>(bw, abs_slot, param),
            KIND_VARINT_U => self.decode_varint_prop::<USE_D2>(bw, abs_slot, false),
            KIND_VARINT_S => self.decode_varint_prop::<USE_D2>(bw, abs_slot, true),
            KIND_COORD => self.decode_coord::<USE_D2>(bw, abs_slot),
            KIND_COORD_MP => self.decode_coord_mp::<USE_D2>(bw, abs_slot, false),
            KIND_COORD_MP_LOW => self.decode_coord_mp::<USE_D2>(bw, abs_slot, true),
            KIND_COORD_MP_INT => self.decode_coord_mp_int::<USE_D2>(bw, abs_slot),
            KIND_NORMAL => self.decode_normal::<USE_D2>(bw, abs_slot),
            KIND_FLOAT32 => self.decode_float32::<USE_D2, F32_SHUF>(bw, abs_slot),
            KIND_STRING => self.decode_string(bw),
            KIND_ARRAY => self.decode_array(bw),
            KIND_VEC3_COORD => {
                self.decode_coord::<USE_D2>(bw, abs_slot)?;
                self.decode_coord::<USE_D2>(bw, abs_slot + 1)?;
                self.decode_coord::<USE_D2>(bw, abs_slot + 2)
            }
            KIND_VEC3_COORD_MP => {
                self.decode_coord_mp::<USE_D2>(bw, abs_slot, false)?;
                self.decode_coord_mp::<USE_D2>(bw, abs_slot + 1, false)?;
                self.decode_coord_mp::<USE_D2>(bw, abs_slot + 2, false)
            }
            KIND_VEC3_COORD_MP_LOW => {
                self.decode_coord_mp::<USE_D2>(bw, abs_slot, true)?;
                self.decode_coord_mp::<USE_D2>(bw, abs_slot + 1, true)?;
                self.decode_coord_mp::<USE_D2>(bw, abs_slot + 2, true)
            }
            KIND_VEC3_F32 => {
                self.decode_float32::<USE_D2, F32_SHUF>(bw, abs_slot)?;
                self.decode_float32::<USE_D2, F32_SHUF>(bw, abs_slot + 1)?;
                self.decode_float32::<USE_D2, F32_SHUF>(bw, abs_slot + 2)
            }
            KIND_VEC2_COORD => {
                self.decode_coord::<USE_D2>(bw, abs_slot)?;
                self.decode_coord::<USE_D2>(bw, abs_slot + 1)
            }
            KIND_VEC2_COORD_MP => {
                self.decode_coord_mp::<USE_D2>(bw, abs_slot, false)?;
                self.decode_coord_mp::<USE_D2>(bw, abs_slot + 1, false)
            }
            KIND_VEC2_F32 => {
                self.decode_float32::<USE_D2, F32_SHUF>(bw, abs_slot)?;
                self.decode_float32::<USE_D2, F32_SHUF>(bw, abs_slot + 1)
            }
            _ => bail!("unknown kind_tag {}", kind_tag),
        }
    }

    #[inline]
    fn decode_prop_kind<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        abs_slot: usize,
        kind: PropKind,
    ) -> Result<()> {
        match kind {
            PropKind::Vec3(fk) => {
                let sk = float_kind_to_prop_kind(fk);
                let (tag, param) = scalar_kind_to_tag(sk);
                self.decode_baked_prop::<USE_D2, F32_SHUF>(bw, abs_slot, tag, param)?;
                self.decode_baked_prop::<USE_D2, F32_SHUF>(bw, abs_slot + 1, tag, param)?;
                self.decode_baked_prop::<USE_D2, F32_SHUF>(bw, abs_slot + 2, tag, param)
            }
            PropKind::Vec2(fk) => {
                let sk = float_kind_to_prop_kind(fk);
                let (tag, param) = scalar_kind_to_tag(sk);
                self.decode_baked_prop::<USE_D2, F32_SHUF>(bw, abs_slot, tag, param)?;
                self.decode_baked_prop::<USE_D2, F32_SHUF>(bw, abs_slot + 1, tag, param)
            }
            other => {
                let (tag, param) = scalar_kind_to_tag(other);
                self.decode_baked_prop::<USE_D2, F32_SHUF>(bw, abs_slot, tag, param)
            }
        }
    }

    #[inline]
    fn decode_string(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        let len = read_uvarint32(self.strings, &mut self.str_pos)? as usize;
        if self.str_pos + len > self.strings.len() {
            bail!("pe strings EOF");
        }
        bw.write_bits(len as u64, 9);
        bw.write_aligned_bytes(&self.strings[self.str_pos..self.str_pos + len]);
        self.str_pos += len;
        Ok(())
    }

    #[inline]
    fn decode_array(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        let nbits = read_uvarint32(self.misc_bits, &mut self.mb_pos)? as usize;
        let nbytes = (nbits + 7) >> 3;
        if self.mb_pos + nbytes > self.misc_bits.len() {
            bail!("pe misc_bits EOF");
        }
        bw.write_raw_bits_from_bytes(&self.misc_bits[self.mb_pos..self.mb_pos + nbytes], nbits);
        self.mb_pos += nbytes;
        Ok(())
    }

    #[inline(never)]
    fn write_noncanon(&mut self, bw: &mut SliceBitWriter) -> Result<()> {
        if self.nc_pos >= self.noncanon.len() {
            bail!("pe noncanon EOF");
        }
        let nbits = self.noncanon[self.nc_pos];
        self.nc_pos += 1;
        let nbytes = ((nbits + 7) >> 3) as usize;
        if self.nc_pos + nbytes > self.noncanon.len() {
            bail!("pe noncanon payload EOF");
        }
        let mut raw = 0u64;
        for i in 0..nbytes {
            raw |= (self.noncanon[self.nc_pos + i] as u64) << (i * 8);
        }
        self.nc_pos += nbytes;
        bw.write_bits(raw, nbits);
        Ok(())
    }

    #[inline(always)]
    fn read_small_delta(&mut self) -> Result<Option<i32>> {
        if self.rs_pos >= self.res_small.len() {
            bail!("pe res_small EOF");
        }
        let b = self.res_small[self.rs_pos] as i8;
        self.rs_pos += 1;
        if b != -128 {
            return Ok(Some(b as i32));
        }
        if self.rso_pos >= self.res_small_ovf.len() {
            bail!("pe res_small_ovf EOF");
        }
        let tag = self.res_small_ovf[self.rso_pos];
        self.rso_pos += 1;
        if tag == 0 {
            Ok(Some(read_svarint32(self.res_small_ovf, &mut self.rso_pos)?))
        } else {
            Ok(None)
        }
    }

    #[inline(always)]
    fn read_coord_delta(&mut self) -> Result<Option<i32>> {
        if self.rc_pos >= self.res_coord.len() {
            bail!("pe res_coord EOF");
        }
        let b = self.res_coord[self.rc_pos] as i8;
        self.rc_pos += 1;
        if b != -128 {
            return Ok(Some(b as i32));
        }
        if self.rco_pos >= self.res_coord_ovf.len() {
            bail!("pe res_coord_ovf EOF");
        }
        let tag = self.res_coord_ovf[self.rco_pos];
        self.rco_pos += 1;
        if tag == 0 {
            Ok(Some(read_svarint32(self.res_coord_ovf, &mut self.rco_pos)?))
        } else {
            Ok(None)
        }
    }

    #[inline(always)]
    fn update_coord_fp<const USE_D2: bool>(&mut self, abs_slot: usize, delta: i32) -> i32 {
        if USE_D2 {
            let [p1, p2] = self.arena.state_d2[abs_slot];
            let pred = p1.wrapping_mul(2).wrapping_sub(p2);
            let fp = pred.wrapping_add(delta);
            self.arena.state_d2[abs_slot] = [fp, p1];
            fp
        } else {
            let p1 = self.arena.prev1[abs_slot];
            let fp = p1.wrapping_add(delta);
            self.arena.prev1[abs_slot] = fp;
            fp
        }
    }

    #[inline(always)]
    fn decode_fixed_u<const USE_D2: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        abs_slot: usize,
        bits: u8,
    ) -> Result<()> {
        if bits == 0 {
            return Ok(());
        }
        let delta = match self.read_small_delta()? {
            Some(d) => d,
            None => return self.write_noncanon(bw),
        };
        let raw = if USE_D2 {
            let [p1_i, p2_i] = self.arena.state_d2[abs_slot];
            let p1 = p1_i as u32;
            let r = if bits == 32 {
                p1.wrapping_add(delta as u32)
            } else {
                let mask = (1u32 << bits) - 1;
                let pred = if (8..=16).contains(&bits) {
                    p1.wrapping_mul(2).wrapping_sub(p2_i as u32) & mask
                } else {
                    p1
                };
                pred.wrapping_add(delta as u32) & mask
            };
            self.arena.state_d2[abs_slot] = [r as i32, p1_i];
            r
        } else {
            let p1 = self.arena.prev1[abs_slot] as u32;
            let r = if bits == 32 {
                p1.wrapping_add(delta as u32)
            } else {
                let mask = (1u32 << bits) - 1;
                p1.wrapping_add(delta as u32) & mask
            };
            self.arena.prev1[abs_slot] = r as i32;
            r
        };
        bw.write_bits_masked(raw as u64, bits);
        Ok(())
    }

    #[inline]
    fn decode_varint_prop<const USE_D2: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        abs_slot: usize,
        signed: bool,
    ) -> Result<()> {
        let delta = match self.read_small_delta()? {
            Some(d) => d,
            None => return self.write_noncanon(bw),
        };
        let val = if USE_D2 {
            let prev = self.arena.state_d2[abs_slot][0];
            let v = prev.wrapping_add(delta);
            self.arena.state_d2[abs_slot] = [v, prev];
            v
        } else {
            let prev = self.arena.prev1[abs_slot];
            let v = prev.wrapping_add(delta);
            self.arena.prev1[abs_slot] = v;
            v
        };
        let raw_u32 = if signed {
            ((val << 1) ^ (val >> 31)) as u32
        } else {
            val as u32
        };
        bw.write_varint32(raw_u32);
        Ok(())
    }

    #[inline(always)]
    fn decode_coord<const USE_D2: bool>(&mut self, bw: &mut SliceBitWriter, abs_slot: usize) -> Result<()> {
        let delta = match self.read_coord_delta()? {
            Some(d) => d,
            None => return self.write_noncanon(bw),
        };
        let fp = self.update_coord_fp::<USE_D2>(abs_slot, delta);
        let (w, nb) = encode_coord_wire(fp);
        bw.write_bits_masked(w, nb as u8);
        Ok(())
    }

    #[inline(always)]
    fn decode_coord_mp<const USE_D2: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        abs_slot: usize,
        low_prec: bool,
    ) -> Result<()> {
        let delta = match self.read_coord_delta()? {
            Some(d) => d,
            None => return self.write_noncanon(bw),
        };
        let fp = self.update_coord_fp::<USE_D2>(abs_slot, delta);
        let (w, nb) = if low_prec {
            encode_coord_mp_wire::<3>(fp)
        } else {
            encode_coord_mp_wire::<5>(fp)
        };
        bw.write_bits_masked(w, nb as u8);
        Ok(())
    }

    #[inline]
    fn decode_coord_mp_int<const USE_D2: bool>(&mut self, bw: &mut SliceBitWriter, abs_slot: usize) -> Result<()> {
        let delta = match self.read_coord_delta()? {
            Some(d) => d,
            None => return self.write_noncanon(bw),
        };
        let fp = self.update_coord_fp::<USE_D2>(abs_slot, delta);
        let (w, nb) = encode_coord_mp_int_wire(fp);
        bw.write_bits_masked(w, nb as u8);
        Ok(())
    }

    #[inline]
    fn decode_normal<const USE_D2: bool>(&mut self, bw: &mut SliceBitWriter, abs_slot: usize) -> Result<()> {
        let delta = match self.read_small_delta()? {
            Some(d) => d,
            None => return self.write_noncanon(bw),
        };
        let fp = if USE_D2 {
            let prev = self.arena.state_d2[abs_slot][0];
            let f = prev.wrapping_add(delta);
            self.arena.state_d2[abs_slot] = [f, prev];
            f
        } else {
            let prev = self.arena.prev1[abs_slot];
            let f = prev.wrapping_add(delta);
            self.arena.prev1[abs_slot] = f;
            f
        };
        let sign = (fp < 0) as u64;
        let frac = fp.unsigned_abs() as u64;
        bw.write_bits_masked(sign | (frac << 1), 12);
        Ok(())
    }

    #[inline(always)]
    fn decode_float32<const USE_D2: bool, const F32_SHUF: bool>(
        &mut self,
        bw: &mut SliceBitWriter,
        abs_slot: usize,
    ) -> Result<()> {
        const F32_LEN: [usize; 4] = [0, 2, 3, 4];
        let idx = self.f32_idx;
        if (idx >> 2) >= self.f32_0.len() {
            bail!("pe f32_0 EOF");
        }
        self.f32_idx = idx + 1;
        let tag = ((self.f32_0[idx >> 2] >> ((idx & 3) * 2)) & 3) as usize;
        let len = F32_LEN[tag];
        let pay = if F32_SHUF { self.f32_raw } else { self.f32_1 };
        let pos = self.f32_pay_pos;
        if pos + len > pay.len() {
            bail!("pe f32 pay EOF");
        }
        let mut val = 0u32;
        for i in 0..len {
            val |= (pay[pos + i] as u32) << (i * 8);
        }
        self.f32_pay_pos = pos + len;

        let raw = if F32_SHUF {
            let [p1, p2] = if USE_D2 {
                self.arena.state_d2[abs_slot]
            } else {
                let p = self.arena.prev1[abs_slot];
                [p, p]
            };
            let r = predict_f32_d2(p1, p2) ^ val;
            if USE_D2 {
                self.arena.state_d2[abs_slot] = [r as i32, p1];
            } else {
                self.arena.prev1[abs_slot] = r as i32;
            }
            r
        } else {
            let delta = ((val >> 1) as i32) ^ -((val & 1) as i32);
            let ord = if USE_D2 {
                let prev = self.arena.state_d2[abs_slot][0];
                let o = prev.wrapping_add(delta);
                self.arena.state_d2[abs_slot] = [o, prev];
                o
            } else {
                let prev = self.arena.prev1[abs_slot];
                let o = prev.wrapping_add(delta);
                self.arena.prev1[abs_slot] = o;
                o
            };
            ordered_u32_to_float(ord as u32)
        };
        bw.write_bits_masked(raw as u64, 32);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_coord_wire(fp: i32) -> (u64, u32) {
        if fp == 0 {
            return (0, 2);
        }
        let sign = (fp < 0) as u64;
        let mag = fp.unsigned_abs();
        let int_val = mag >> 5;
        let frac = (mag & 31) as u64;
        if int_val > 0 && frac > 0 {
            let w = 3 | (sign << 2) | ((((int_val as u64) - 1) & 0x3FFF) << 3) | (frac << 17);
            (w, 22)
        } else if int_val > 0 {
            let w = 1 | (sign << 2) | ((((int_val as u64) - 1) & 0x3FFF) << 3);
            (w, 17)
        } else {
            let w = 2 | (sign << 2) | (frac << 3);
            (w, 8)
        }
    }

    fn ref_coord_mp_wire(fp: i32, frac_bits: u32) -> (u64, u32) {
        let sign = (fp < 0) as u64;
        let mag = fp.unsigned_abs();
        let int_val = mag >> frac_bits;
        let frac = (mag & ((1 << frac_bits) - 1)) as u64;
        let in_bounds = (int_val < 2048) as u64;
        if int_val == 0 {
            let w = in_bounds | (sign << 2) | (frac << 3);
            (w, 3 + frac_bits)
        } else {
            let int_bits = if in_bounds != 0 { 11u32 } else { 14u32 };
            let mask = (1u64 << int_bits) - 1;
            let w = in_bounds
                | (1 << 1)
                | (sign << 2)
                | ((((int_val as u64) - 1) & mask) << 3)
                | (frac << (3 + int_bits));
            (w, 3 + int_bits + frac_bits)
        }
    }

    #[test]
    fn branchless_coord_matches_reference() {
        let cases = [
            0,
            1,
            -1,
            31,
            -31,
            32,
            -32,
            33,
            -33,
            2047 * 32,
            -(2047 * 32),
            2047 * 32 + 31,
            2048 * 32,
            -(2048 * 32),
            16383 * 32 + 31,
            -(16383 * 32 + 31),
            16384 * 32 + 31,
            -(16384 * 32 + 31),
            i32::MIN,
        ];
        for &fp in &cases {
            assert_eq!(encode_coord_wire(fp), ref_coord_wire(fp), "coord fp={fp}");
            assert_eq!(
                encode_coord_mp_wire::<5>(fp),
                ref_coord_mp_wire(fp, 5),
                "coord_mp fp={fp}"
            );
            assert_eq!(
                encode_coord_mp_wire::<3>(fp),
                ref_coord_mp_wire(fp, 3),
                "coord_mp_low fp={fp}"
            );
        }
    }
}
