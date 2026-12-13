use anyhow::{bail, Result};
use bitbuffer::{BitReadBuffer, BitReadStream, LittleEndian};
use tf_demo_parser::demo::message::stringtable::log_base2;
use tf_demo_parser::demo::packet::datatable::{DataTablePacket, ParseSendTable, ServerClass};
use tf_demo_parser::demo::sendprop::{FloatDefinition, SendPropFlag, SendPropParseDefinition};
use tf_demo_parser::{Parse, ParserState};

use crate::headers::{read_uvarint32, write_uvarint32};

const MAX_DATATABLES: usize = 2048;
const MAX_SERVER_CLASSES: usize = 2048;
const MAX_DATATABLE_PROPS: usize = 4096;
const MAX_DATATABLE_DEPTH: usize = 32;
const MAX_TOTAL_DATATABLE_PROPS: usize = 250_000;

fn validate_send_tables(tables: &[ParseSendTable], server_classes: &[ServerClass]) -> Result<()> {
    if tables.len() > MAX_DATATABLES || server_classes.len() > MAX_SERVER_CLASSES {
        bail!("DataTables exceed Source limits");
    }
    let mut total_props: usize = 0;
    for table in tables {
        let mut count: usize = 0;
        let mut stack: Vec<&str> = Vec::with_capacity(MAX_DATATABLE_DEPTH);
        count_table_props(table, tables, &mut stack, &mut count)?;
        total_props = total_props.saturating_add(count);
        if total_props > MAX_TOTAL_DATATABLE_PROPS {
            bail!("Total DataTable props exceed safe limit");
        }
    }
    Ok(())
}

fn count_table_props<'a>(
    table: &'a ParseSendTable,
    tables: &'a [ParseSendTable],
    stack: &mut Vec<&'a str>,
    count: &mut usize,
) -> Result<()> {
    if stack.len() >= MAX_DATATABLE_DEPTH {
        bail!("DataTable depth exceeded");
    }
    let tname = table.name.as_str();
    if stack.contains(&tname) {
        bail!("Cyclic DataTable reference");
    }
    stack.push(tname);
    for prop in &table.props {
        if prop.flags.contains(SendPropFlag::Exclude) {
            continue;
        }
        if let Some(target) = prop.get_data_table(tables) {
            count_table_props(target, tables, stack, count)?;
        } else {
            *count += 1;
            if *count > MAX_DATATABLE_PROPS {
                bail!("DataTable prop limit exceeded");
            }
        }
    }
    stack.pop();
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatKind {
    Coord,
    CoordMP,
    CoordMPLow,
    CoordMPInt,
    Normal,
    Float32,
    Scaled(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropKind {
    FixedU(u8),
    VarInt { signed: bool },
    Coord,
    CoordMP,
    CoordMPLow,
    CoordMPInt,
    Normal,
    Float32,
    Vec3(FloatKind),
    Vec2(FloatKind),
    String,
    Array(u16),
}

#[derive(Debug, Clone, Copy)]
pub struct ArrayDef {
    pub count_bits: u8,
    pub elem_kind: PropKind,
}

#[derive(Debug, Clone, Copy)]
pub struct CompiledPropDef {
    pub kind: PropKind,
    pub state_slot: u16,
}

#[derive(Debug, Clone)]
pub struct ClassSchema {
    pub props: Vec<CompiledPropDef>,
    pub array_defs: Vec<ArrayDef>,
    pub num_slots: usize,
}

pub struct DemoSchema {
    pub class_bits: u8,
    pub classes: Vec<ClassSchema>,
}

fn float_def_to_kind(def: &FloatDefinition) -> FloatKind {
    match def {
        FloatDefinition::Coord => FloatKind::Coord,
        FloatDefinition::CoordMP => FloatKind::CoordMP,
        FloatDefinition::CoordMPLowPrecision => FloatKind::CoordMPLow,
        FloatDefinition::CoordMPIntegral => FloatKind::CoordMPInt,
        FloatDefinition::NormalVarFloat => FloatKind::Normal,
        FloatDefinition::FloatNoScale => FloatKind::Float32,
        FloatDefinition::Scaled { bit_count, .. } => FloatKind::Scaled(*bit_count),
    }
}

#[inline(always)]
pub fn float_kind_to_prop_kind(fk: FloatKind) -> PropKind {
    match fk {
        FloatKind::Coord => PropKind::Coord,
        FloatKind::CoordMP => PropKind::CoordMP,
        FloatKind::CoordMPLow => PropKind::CoordMPLow,
        FloatKind::CoordMPInt => PropKind::CoordMPInt,
        FloatKind::Normal => PropKind::Normal,
        FloatKind::Float32 => PropKind::Float32,
        FloatKind::Scaled(b) => PropKind::FixedU(b),
    }
}

fn slots_for_kind(k: PropKind) -> usize {
    match k {
        PropKind::Vec3(_) => 3,
        PropKind::Vec2(_) => 2,
        PropKind::String | PropKind::Array(_) => 0,
        _ => 1,
    }
}

fn compile_prop_def(
    def: &SendPropParseDefinition,
    array_defs: &mut Vec<ArrayDef>,
) -> Result<(PropKind, u16)> {
    match def {
        SendPropParseDefinition::NormalVarInt { unsigned, .. } => {
            Ok((PropKind::VarInt { signed: !*unsigned }, 1))
        }
        SendPropParseDefinition::UnsignedInt { bit_count, .. }
        | SendPropParseDefinition::Int { bit_count, .. } => Ok((PropKind::FixedU(*bit_count), 1)),
        SendPropParseDefinition::Float { definition, .. } => {
            let fk = float_def_to_kind(definition);
            Ok((float_kind_to_prop_kind(fk), 1))
        }
        SendPropParseDefinition::Vector { definition, .. } => {
            let fk = float_def_to_kind(definition);
            Ok((PropKind::Vec3(fk), 3))
        }
        SendPropParseDefinition::VectorXY { definition, .. } => {
            let fk = float_def_to_kind(definition);
            Ok((PropKind::Vec2(fk), 2))
        }
        SendPropParseDefinition::String { .. } => Ok((PropKind::String, 0)),
        SendPropParseDefinition::Array {
            count_bit_count,
            inner_definition,
            ..
        } => {
            let (elem_kind, _) = compile_prop_def(inner_definition, array_defs)?;
            if matches!(elem_kind, PropKind::Array(_)) {
                bail!("nested array SendProp unsupported");
            }
            let idx = array_defs.len() as u16;
            array_defs.push(ArrayDef {
                count_bits: *count_bit_count as u8,
                elem_kind,
            });
            Ok((PropKind::Array(idx), 0))
        }
    }
}

fn encode_prop_kind(k: PropKind, out: &mut Vec<u8>) {
    match k {
        PropKind::FixedU(b) => {
            out.push(b); // 0..=32
        }
        PropKind::VarInt { signed: false } => out.push(33),
        PropKind::VarInt { signed: true } => out.push(34),
        PropKind::Coord => out.push(35),
        PropKind::CoordMP => out.push(36),
        PropKind::CoordMPLow => out.push(37),
        PropKind::CoordMPInt => out.push(38),
        PropKind::Normal => out.push(39),
        PropKind::Float32 => out.push(40),
        PropKind::String => out.push(41),
        PropKind::Vec3(fk) => {
            out.push(42);
            encode_prop_kind(float_kind_to_prop_kind(fk), out);
        }
        PropKind::Vec2(fk) => {
            out.push(43);
            encode_prop_kind(float_kind_to_prop_kind(fk), out);
        }
        PropKind::Array(ai) => {
            out.push(44);
            write_uvarint32(out, ai as u32);
        }
    }
}

fn prop_kind_to_float_kind(k: PropKind) -> Result<FloatKind> {
    match k {
        PropKind::Coord => Ok(FloatKind::Coord),
        PropKind::CoordMP => Ok(FloatKind::CoordMP),
        PropKind::CoordMPLow => Ok(FloatKind::CoordMPLow),
        PropKind::CoordMPInt => Ok(FloatKind::CoordMPInt),
        PropKind::Normal => Ok(FloatKind::Normal),
        PropKind::Float32 => Ok(FloatKind::Float32),
        PropKind::FixedU(b) => Ok(FloatKind::Scaled(b)),
        _ => bail!("invalid float prop kind"),
    }
}

fn decode_prop_kind(data: &[u8], pos: &mut usize) -> Result<PropKind> {
    if *pos >= data.len() {
        bail!("schema EOF");
    }
    let b = data[*pos];
    *pos += 1;
    match b {
        0..=32 => Ok(PropKind::FixedU(b)),
        33 => Ok(PropKind::VarInt { signed: false }),
        34 => Ok(PropKind::VarInt { signed: true }),
        35 => Ok(PropKind::Coord),
        36 => Ok(PropKind::CoordMP),
        37 => Ok(PropKind::CoordMPLow),
        38 => Ok(PropKind::CoordMPInt),
        39 => Ok(PropKind::Normal),
        40 => Ok(PropKind::Float32),
        41 => Ok(PropKind::String),
        42 => {
            let inner = decode_prop_kind(data, pos)?;
            Ok(PropKind::Vec3(prop_kind_to_float_kind(inner)?))
        }
        43 => {
            let inner = decode_prop_kind(data, pos)?;
            Ok(PropKind::Vec2(prop_kind_to_float_kind(inner)?))
        }
        44 => {
            let ai = read_uvarint32(data, pos)? as u16;
            Ok(PropKind::Array(ai))
        }
        _ => bail!("invalid schema kind byte {}", b),
    }
}

impl DemoSchema {
    pub fn from_datatable_body(dt_body: &[u8]) -> Result<Self> {
        let buf = BitReadBuffer::new(dt_body, LittleEndian);
        let mut stream = BitReadStream::new(buf);
        let mut ps = ParserState::new(24, |_| false, true);
        let dt = DataTablePacket::parse(&mut stream, &ps)?;
        validate_send_tables(&dt.tables, &dt.server_classes)?;
        ps.handle_data_table(&dt.tables, dt.server_classes)?;
        if ps.send_tables.len() != ps.server_classes.len() {
            bail!(
                "send_tables count {} != server_classes count {}",
                ps.send_tables.len(),
                ps.server_classes.len()
            );
        }

        let class_bits = (log_base2(ps.server_classes.len()) + 1) as u8;
        let mut classes = Vec::with_capacity(ps.send_tables.len());
        for st in &ps.send_tables {
            let mut props = Vec::with_capacity(st.flattened_props.len());
            let mut array_defs = Vec::new();
            let mut next_slot = 0usize;
            for fp in &st.flattened_props {
                let (kind, slots) = compile_prop_def(&fp.parse_definition, &mut array_defs)?;
                let state_slot = next_slot as u16;
                next_slot += slots as usize;
                props.push(CompiledPropDef { kind, state_slot });
            }
            classes.push(ClassSchema {
                props,
                array_defs,
                num_slots: next_slot,
            });
        }

        Ok(Self {
            class_bits,
            classes,
        })
    }

    pub fn encode_compact(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(65536);
        out.push(self.class_bits);
        write_uvarint32(&mut out, self.classes.len() as u32);
        for cls in &self.classes {
            write_uvarint32(&mut out, cls.array_defs.len() as u32);
            for ad in &cls.array_defs {
                out.push(ad.count_bits);
                encode_prop_kind(ad.elem_kind, &mut out);
            }
            write_uvarint32(&mut out, cls.props.len() as u32);
            for p in &cls.props {
                encode_prop_kind(p.kind, &mut out);
            }
        }
        out
    }

    pub fn decode_compact(data: &[u8]) -> Result<Self> {
        if data.is_empty() {
            bail!("empty compact schema");
        }
        let class_bits = data[0];
        let mut pos = 1usize;
        let num_classes = read_uvarint32(data, &mut pos)? as usize;
        if num_classes > MAX_SERVER_CLASSES {
            bail!("schema num_classes {} OOB", num_classes);
        }
        let mut classes = Vec::with_capacity(num_classes);
        for _ in 0..num_classes {
            let nad = read_uvarint32(data, &mut pos)? as usize;
            let mut array_defs = Vec::with_capacity(nad);
            for _ in 0..nad {
                if pos >= data.len() {
                    bail!("schema array count_bits EOF");
                }
                let count_bits = data[pos];
                pos += 1;
                let elem_kind = decode_prop_kind(data, &mut pos)?;
                array_defs.push(ArrayDef {
                    count_bits,
                    elem_kind,
                });
            }
            let np = read_uvarint32(data, &mut pos)? as usize;
            let mut props = Vec::with_capacity(np);
            let mut next_slot = 0usize;
            for _ in 0..np {
                let kind = decode_prop_kind(data, &mut pos)?;
                let slots = slots_for_kind(kind);
                props.push(CompiledPropDef {
                    kind,
                    state_slot: next_slot as u16,
                });
                next_slot += slots;
            }
            classes.push(ClassSchema {
                props,
                array_defs,
                num_slots: next_slot,
            });
        }
        Ok(Self {
            class_bits,
            classes,
        })
    }
}
