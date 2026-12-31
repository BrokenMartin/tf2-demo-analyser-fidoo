use crate::demo::data::{DemoTick, MaybeUtf8String};
use crate::{ReadResult, Stream};
use bitbuffer::{BitRead, BitWrite, LittleEndian};
use serde::{Deserialize, Serialize};

#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Debug, PartialEq, Serialize, Deserialize, Clone)]
pub struct ConsoleCmdPacket {
    pub tick: DemoTick,
    pub command: String,
}

impl BitRead<'_, LittleEndian> for ConsoleCmdPacket {
    fn read(stream: &mut Stream) -> ReadResult<Self> {
        let tick = stream.read()?;
        let len = stream.read_int::<usize>(32)?;
        const MAX_COMMAND_BYTES: usize = 16 * 1024;
        if len > MAX_COMMAND_BYTES {
            return Err(bitbuffer::BitError::IndexOutOfBounds {
                pos: len,
                size: MAX_COMMAND_BYTES,
            });
        }
        let mut packet_data = stream.read_bits(len * 8)?;
        // demo-analysis patch: console commands can contain bytes that are not valid utf8; decode them
        // lossily instead of failing, which ended the whole demo.
        let command = match packet_data.read::<MaybeUtf8String>()? {
            MaybeUtf8String::Valid(command) => command,
            MaybeUtf8String::Invalid(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        };
        Ok(ConsoleCmdPacket { tick, command })
    }
}

impl BitWrite<LittleEndian> for ConsoleCmdPacket {
    fn write(&self, stream: &mut bitbuffer::BitWriteStream<LittleEndian>) -> ReadResult<()> {
        self.tick.write(stream)?;
        let len = self.command.len() as u32 + 1;
        len.write(stream)?;
        self.command.write(stream)?;
        Ok(())
    }
}
