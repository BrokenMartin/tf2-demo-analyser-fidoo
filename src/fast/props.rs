//! Networked property values and their decoders.
//!
//! The decoders are built once per demo from the flattened send tables. Props nobody reads (see
//! `PropInterest`) are only skipped: most of them have a fixed width, so that is a single addition.

use tf_demo_parser::demo::sendprop::{
    FloatDefinition, SendPropIdentifier, SendPropParseDefinition, SendPropValue,
};
use tf_demo_parser::demo::vector::{Vector, VectorXY};

use super::bits::Bits;

/// The data doesn't decode. The driver then repeats the packet with the original parser, which
/// decides what happens (the exact error, or a demo that ends in the middle of a packet).
#[derive(Debug, Clone, Copy)]
pub struct Malformed;

/// Value of a networked prop. Strings and arrays live in the arena of the frame (`Frame::value`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropValue {
    Int(i64),
    Float(f32),
    Vector(Vector),
    VectorXY(VectorXY),
    /// Index of a `SendPropValue` in the frame's arena
    Other(u32),
}

impl PropValue {
    /// `i64::try_from(&SendPropValue).ok()`
    #[inline(always)]
    pub fn int(self) -> Option<i64> {
        match self {
            PropValue::Int(value) => Some(value),
            _ => None,
        }
    }

    /// `f32::try_from(&SendPropValue).ok()`
    #[inline(always)]
    pub fn float(self) -> Option<f32> {
        match self {
            PropValue::Float(value) => Some(value),
            _ => None,
        }
    }

    /// `Vector::try_from(&SendPropValue).ok()`
    #[inline(always)]
    pub fn vector(self) -> Option<Vector> {
        match self {
            PropValue::Vector(value) => Some(value),
            _ => None,
        }
    }

    /// `VectorXY::try_from(&SendPropValue).ok()`
    #[inline(always)]
    pub fn vector_xy(self) -> Option<VectorXY> {
        match self {
            PropValue::VectorXY(value) => Some(value),
            _ => None,
        }
    }

    /// The same value in the original parser's type.
    pub fn to_send_prop_value(self, arena: &[SendPropValue]) -> SendPropValue {
        match self {
            PropValue::Int(value) => SendPropValue::Integer(value),
            PropValue::Float(value) => SendPropValue::Float(value),
            PropValue::Vector(value) => SendPropValue::Vector(value),
            PropValue::VectorXY(value) => SendPropValue::VectorXY(value),
            PropValue::Other(index) => arena
                .get(index as usize)
                .cloned()
                .unwrap_or(SendPropValue::Integer(0)),
        }
    }

    pub(super) fn from_send_prop_value(value: &SendPropValue, arena: &mut Vec<SendPropValue>) -> Self {
        match value {
            SendPropValue::Integer(value) => PropValue::Int(*value),
            SendPropValue::Float(value) => PropValue::Float(*value),
            SendPropValue::Vector(value) => PropValue::Vector(*value),
            SendPropValue::VectorXY(value) => PropValue::VectorXY(*value),
            other => {
                arena.push(other.clone());
                PropValue::Other(arena.len() as u32 - 1)
            }
        }
    }
}

/// One decoded prop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prop {
    pub identifier: SendPropIdentifier,
    pub value: PropValue,
    /// Small number of the identifier, see `PropCodes`
    pub key: u16,
    /// Index in the class's flattened prop list (`SendProp::index`)
    pub index: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    VarUInt,
    VarInt,
    UInt,
    Int,
    Coord,
    CoordMp,
    CoordMpLowPrecision,
    CoordMpIntegral,
    NoScale,
    Normal,
    Scaled,
    Str,
    Array,
    /// More bits than fit the value: an error in the original parser
    Invalid,
}

/// `Prop::key` of the props that are skipped.
pub const NO_KEY: u16 = u16::MAX;

#[derive(Debug, Clone, Copy)]
pub struct PropDecoder {
    kind: Kind,
    /// Number of floats: 1 = float, 2 = VectorXY, 3 = Vector
    floats: u8,
    /// Bits of an integer or of one scaled float
    bits: u8,
    /// Total width, 0 when it depends on the data
    fixed_bits: u16,
    pub key: u16,
    low: f32,
    range: f32,
    scale: f32,
    /// Array: index into `Decoders::arrays`
    array: u32,
    pub identifier: SendPropIdentifier,
}

struct ArrayDecoder {
    count_bits: u8,
    inner: PropDecoder,
}

/// Decoders of every class, indexed by class id.
#[derive(Default)]
pub struct Decoders {
    pub classes: Vec<Box<[PropDecoder]>>,
    arrays: Vec<ArrayDecoder>,
}

impl Decoders {
    pub fn decoder(
        &mut self,
        identifier: SendPropIdentifier,
        definition: &SendPropParseDefinition,
        key: u16,
    ) -> PropDecoder {
        let mut decoder = PropDecoder {
            kind: Kind::Invalid,
            floats: 0,
            bits: 0,
            fixed_bits: 0,
            key,
            low: 0.0,
            range: 0.0,
            scale: 0.0,
            array: 0,
            identifier,
        };
        match definition {
            SendPropParseDefinition::NormalVarInt { unsigned, .. } => {
                decoder.kind = if *unsigned { Kind::VarUInt } else { Kind::VarInt };
            }
            SendPropParseDefinition::UnsignedInt { bit_count, .. } if *bit_count <= 32 => {
                decoder.kind = Kind::UInt;
                decoder.bits = *bit_count;
                decoder.fixed_bits = u16::from(*bit_count);
            }
            SendPropParseDefinition::Int { bit_count, .. } if *bit_count <= 32 => {
                decoder.kind = Kind::Int;
                decoder.bits = *bit_count;
                decoder.fixed_bits = u16::from(*bit_count);
            }
            SendPropParseDefinition::UnsignedInt { .. } | SendPropParseDefinition::Int { .. } => {}
            SendPropParseDefinition::Float { definition, .. } => decoder.set_float(definition, 1),
            SendPropParseDefinition::VectorXY { definition, .. } => decoder.set_float(definition, 2),
            SendPropParseDefinition::Vector { definition, .. } => decoder.set_float(definition, 3),
            SendPropParseDefinition::String { .. } => decoder.kind = Kind::Str,
            SendPropParseDefinition::Array { count_bit_count, inner_definition, .. } => {
                // The count is read as usize, so any width up to 32 bits (max 16 + 1 here) works
                let inner = self.decoder(identifier, inner_definition, key);
                decoder.kind = Kind::Array;
                decoder.array = self.arrays.len() as u32;
                self.arrays.push(ArrayDecoder { count_bits: *count_bit_count as u8, inner });
            }
        }
        decoder
    }

    /// Decodes one value. Reading past the end of the data is detected by the caller.
    #[inline(always)]
    pub fn decode(
        &self,
        decoder: &PropDecoder,
        bits: &mut Bits,
        end: usize,
        arena: &mut Vec<SendPropValue>,
    ) -> Result<PropValue, Malformed> {
        match decoder.kind {
            Kind::UInt => Ok(PropValue::Int(i64::from(bits.read(u32::from(decoder.bits))))),
            Kind::Int => Ok(PropValue::Int(i64::from(sign_extend(
                bits.read(u32::from(decoder.bits)),
                decoder.bits,
            )))),
            Kind::VarUInt => Ok(PropValue::Int(i64::from(bits.read_var_int() as i32))),
            Kind::VarInt => {
                let raw = bits.read_var_int() as i32;
                Ok(PropValue::Int(i64::from((raw >> 1) ^ -(raw & 1))))
            }
            Kind::Str | Kind::Array | Kind::Invalid => self.decode_other(decoder, bits, end, arena),
            _ => Ok(match decoder.floats {
                1 => PropValue::Float(decoder.read_float(bits)),
                2 => PropValue::VectorXY(VectorXY {
                    x: decoder.read_float(bits),
                    y: decoder.read_float(bits),
                }),
                _ => PropValue::Vector(Vector {
                    x: decoder.read_float(bits),
                    y: decoder.read_float(bits),
                    z: decoder.read_float(bits),
                }),
            }),
        }
    }

    #[cold]
    #[inline(never)]
    fn decode_other(
        &self,
        decoder: &PropDecoder,
        bits: &mut Bits,
        end: usize,
        arena: &mut Vec<SendPropValue>,
    ) -> Result<PropValue, Malformed> {
        let value = match decoder.kind {
            Kind::Str => {
                let len = bits.read(9) as usize;
                if bits.pos + len * 8 > end {
                    return Err(Malformed);
                }
                let text = String::from_utf8(bits.read_bytes(len)).map_err(|_| Malformed)?;
                SendPropValue::String(text.trim_end_matches('\0').to_string())
            }
            Kind::Array => {
                let Some(array) = self.arrays.get(decoder.array as usize) else {
                    return Err(Malformed);
                };
                let count = bits.read(u32::from(array.count_bits));
                let mut values = Vec::with_capacity(count.min(128) as usize);
                for _ in 0..count {
                    let value = self.decode(&array.inner, bits, end, arena)?;
                    if bits.pos > end {
                        return Err(Malformed);
                    }
                    values.push(value.to_send_prop_value(arena));
                }
                SendPropValue::Array(values)
            }
            _ => return Err(Malformed),
        };
        arena.push(value);
        Ok(PropValue::Other(arena.len() as u32 - 1))
    }

    /// Moves past a value without decoding it.
    #[inline(always)]
    pub fn skip(&self, decoder: &PropDecoder, bits: &mut Bits, end: usize) -> Result<(), Malformed> {
        if decoder.fixed_bits != 0 {
            bits.skip(usize::from(decoder.fixed_bits));
            return Ok(());
        }
        self.skip_variable(decoder, bits, end)
    }

    fn skip_variable(&self, decoder: &PropDecoder, bits: &mut Bits, end: usize) -> Result<(), Malformed> {
        match decoder.kind {
            Kind::VarUInt | Kind::VarInt => {
                bits.read_var_int();
            }
            Kind::Str => {
                let len = bits.read(9) as usize;
                if bits.pos + len * 8 > end {
                    return Err(Malformed);
                }
                // Malformed text is an error even when nobody reads it
                std::str::from_utf8(&bits.read_bytes(len)).map_err(|_| Malformed)?;
            }
            Kind::Array => {
                let Some(array) = self.arrays.get(decoder.array as usize) else {
                    return Err(Malformed);
                };
                for _ in 0..bits.read(u32::from(array.count_bits)) {
                    self.skip(&array.inner, bits, end)?;
                    if bits.pos > end {
                        return Err(Malformed);
                    }
                }
            }
            Kind::Invalid => return Err(Malformed),
            // Zero bits wide
            Kind::UInt | Kind::Int | Kind::Scaled | Kind::NoScale | Kind::Normal => {}
            _ => {
                for _ in 0..decoder.floats {
                    decoder.read_float(bits);
                }
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn sign_extend(value: u32, bits: u8) -> i32 {
    if bits == 0 {
        return 0;
    }
    let shift = 32 - u32::from(bits);
    ((value << shift) as i32) >> shift
}

impl PropDecoder {
    fn set_float(&mut self, definition: &FloatDefinition, floats: u8) {
        self.floats = floats;
        self.kind = match definition {
            FloatDefinition::Coord => Kind::Coord,
            FloatDefinition::CoordMP => Kind::CoordMp,
            FloatDefinition::CoordMPLowPrecision => Kind::CoordMpLowPrecision,
            FloatDefinition::CoordMPIntegral => Kind::CoordMpIntegral,
            FloatDefinition::FloatNoScale => {
                self.fixed_bits = 32 * u16::from(floats);
                Kind::NoScale
            }
            FloatDefinition::NormalVarFloat => {
                self.fixed_bits = 12 * u16::from(floats);
                Kind::Normal
            }
            FloatDefinition::Scaled { bit_count, high, low } => {
                if *bit_count > 32 {
                    Kind::Invalid
                } else {
                    self.bits = *bit_count;
                    self.fixed_bits = u16::from(*bit_count) * u16::from(floats);
                    self.low = *low;
                    self.range = high - low;
                    // float_scale() of the original parser
                    self.scale = (1i32.wrapping_shl(u32::from(*bit_count))) as f32 - 1.0;
                    Kind::Scaled
                }
            }
        };
    }

    #[inline(always)]
    fn read_float(&self, bits: &mut Bits) -> f32 {
        match self.kind {
            Kind::Scaled => {
                let raw = bits.read(u32::from(self.bits));
                self.low + (self.range * (raw as f32 / self.scale))
            }
            Kind::NoScale => f32::from_bits(bits.read(32)),
            Kind::Normal => {
                let raw = bits.read(12);
                let value = (raw >> 1) as f32 * (1.0 / 2048.0);
                if raw & 1 != 0 {
                    -value
                } else {
                    value
                }
            }
            Kind::Coord => read_coord(bits),
            Kind::CoordMp => read_coord_mp(bits, 5, 1.0 / 32.0),
            Kind::CoordMpLowPrecision => read_coord_mp(bits, 3, 1.0 / 8.0),
            _ => read_coord_mp_integral(bits),
        }
    }
}

/// `read_bit_coord`: has_int, has_frac, then sign, 14 bit integer (-1), 5 bit fraction
#[inline(always)]
fn read_coord(bits: &mut Bits) -> f32 {
    let raw = bits.peek();
    let has_int = raw & 1 != 0;
    let has_frac = raw & 2 != 0;
    if !has_int && !has_frac {
        bits.skip(2);
        return 0.0;
    }
    let sign = if raw & 4 != 0 { -1f32 } else { 1f32 };
    let mut used = 3;
    let mut int_val = 0u32;
    if has_int {
        int_val = ((raw >> used) & 0x3FFF) as u32 + 1;
        used += 14;
    }
    let mut frac_val = 0u32;
    if has_frac {
        frac_val = ((raw >> used) & 0x1F) as u32;
        used += 5;
    }
    bits.skip(used);
    let value = int_val as f32 + (frac_val as f32 * (1.0 / 32.0));
    value * sign
}

/// `read_bit_coord_mp` with a fraction
#[inline(always)]
fn read_coord_mp(bits: &mut Bits, frac_bits: usize, factor: f32) -> f32 {
    let raw = bits.peek();
    let in_bounds = raw & 1 != 0;
    let has_int = raw & 2 != 0;
    let negative = raw & 4 != 0;
    let mut used = 3;
    let mut value = 0.0f32;
    if has_int {
        let int_bits = if in_bounds { 11 } else { 14 };
        value = (((raw >> used) & ((1 << int_bits) - 1)) as u32 + 1) as f32;
        used += int_bits;
    }
    let frac = ((raw >> used) & ((1 << frac_bits) - 1)) as u32;
    used += frac_bits;
    value += frac as f32 * factor;
    bits.skip(used);
    if negative {
        -value
    } else {
        value
    }
}

#[inline(always)]
fn read_coord_mp_integral(bits: &mut Bits) -> f32 {
    let raw = bits.peek();
    let in_bounds = raw & 1 != 0;
    let has_int = raw & 2 != 0;
    if !has_int {
        bits.skip(2);
        return 0.0;
    }
    let negative = raw & 4 != 0;
    let int_bits = if in_bounds { 11 } else { 14 };
    let value = (((raw >> 3) & ((1 << int_bits) - 1)) as u32 + 1) as f32;
    bits.skip(3 + int_bits);
    if negative {
        -value
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tf_demo_parser::demo::Buffer;
    use tf_demo_parser::Stream;

    /// Every float and int definition decodes random bits exactly like the original parser, both
    /// when the value is read and when it is skipped.
    #[test]
    fn decoders_match_the_original_parser() {
        let floats = [
            FloatDefinition::Coord,
            FloatDefinition::CoordMP,
            FloatDefinition::CoordMPLowPrecision,
            FloatDefinition::CoordMPIntegral,
            FloatDefinition::FloatNoScale,
            FloatDefinition::NormalVarFloat,
            FloatDefinition::Scaled { bit_count: 0, high: 1.0, low: 0.0 },
            FloatDefinition::Scaled { bit_count: 10, high: 102.3, low: 0.1 },
            FloatDefinition::Scaled { bit_count: 13, high: 360.0, low: 0.0 },
            FloatDefinition::Scaled { bit_count: 31, high: 5.0, low: -5.0 },
            FloatDefinition::Scaled { bit_count: 32, high: 5.0, low: -5.0 },
        ];
        let mut definitions = Vec::new();
        for definition in floats {
            definitions.push(SendPropParseDefinition::Float { changes_often: false, definition: definition.clone() });
            definitions.push(SendPropParseDefinition::Vector { changes_often: false, definition: definition.clone() });
            definitions.push(SendPropParseDefinition::VectorXY { changes_often: false, definition });
        }
        for bit_count in 0..=32 {
            definitions.push(SendPropParseDefinition::Int { changes_often: false, bit_count });
            definitions.push(SendPropParseDefinition::UnsignedInt { changes_often: false, bit_count });
        }
        for unsigned in [false, true] {
            definitions.push(SendPropParseDefinition::NormalVarInt { changes_often: false, unsigned });
        }
        for inner in definitions.clone() {
            definitions.push(SendPropParseDefinition::Array {
                changes_often: false,
                inner_definition: Box::new(inner),
                count_bit_count: 3,
            });
        }
        definitions.push(SendPropParseDefinition::String { changes_often: false });

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let identifier = SendPropIdentifier::new("a", "b");
        for definition in &definitions {
            let mut decoders = Decoders::default();
            let decoder = decoders.decoder(identifier, definition, 0);
            for _ in 0..2000 {
                let mut data: Vec<u8> = (0..160).flat_map(|_| random().to_le_bytes()).collect();
                if matches!(definition, SendPropParseDefinition::String { .. }) {
                    // valid text most of the time
                    data.iter_mut().for_each(|byte| *byte &= 0x7F);
                }
                let start = (random() % 64) as usize;
                let mut stream = Stream::new(Buffer::new(&data, bitbuffer::LittleEndian));
                stream.set_pos(start).unwrap();
                let expected = SendPropValue::parse(&mut stream, definition);
                let mut arena = Vec::new();
                let mut bits = Bits::new(&data, start);
                let value = decoders.decode(&decoder, &mut bits, data.len() * 8, &mut arena);
                let mut skipped = Bits::new(&data, start);
                let skip = decoders.skip(&decoder, &mut skipped, data.len() * 8);
                match expected {
                    Ok(expected) => {
                        let value = value.unwrap().to_send_prop_value(&arena);
                        assert_eq!(format!("{expected:?}"), format!("{value:?}"), "{definition:?}");
                        assert_eq!(stream.pos(), bits.pos, "{definition:?}");
                        assert!(skip.is_ok());
                        assert_eq!(stream.pos(), skipped.pos, "{definition:?}");
                    }
                    Err(_) => assert!(value.is_err() && skip.is_err(), "{definition:?}"),
                }
            }
        }
    }
}
