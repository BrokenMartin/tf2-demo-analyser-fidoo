use anyhow::{bail, Result};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::entity_blob::{pack_bools, pack_sparse_bytes, unpack_bools, unpack_sparse};
use crate::headers::{Cmd2HeaderDecoder, Cmd2HeaderEncoder, Cmd5Decoder, Cmd5Encoder};
use crate::messages::{
    decode_templates_and_arena, encode_snapshot, scan_payload_for_entities, BlobMessageDecoder,
    BlobMessageEncoder, ChunkMessageDecoder, ChunkMessageEncoder,
};
use crate::packet_entities::{EntityArena, UNKNOWN_CLASS};
use crate::schema::DemoSchema;
use crate::{CompressMode, CompressOptions};

const MAGIC: &[u8; 4] = b"TFD1";
const VERSION: u8 = 5;
const MODE_RAW_LIT: u8 = 0;
const MODE_RAW_ZSTD: u8 = 1;
const MODE_PHASE2: u8 = 2;
const MODE_PHASE3: u8 = 3;
const MODE_ENTITY_BLOB: u8 = 4;
const MODE_PHASE3_SP: u8 = 5;

#[inline]
fn fast_zstd_level() -> i32 {
    if zstd::bulk::Compressor::new(-1).is_ok() {
        -1
    } else {
        1
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameSpan {
    cmd: u8,
    start: usize,
    hdr_end: usize,
    end: usize,
}

fn scan_frames(raw: &[u8], start_off: usize, has_slot: bool) -> Vec<FrameSpan> {
    let slot = if has_slot { 1usize } else { 0usize };
    let n = raw.len();
    let mut off = start_off;
    let mut frames = Vec::with_capacity((n - start_off) / 64);

    while off < n {
        let start = off;
        let cmd = raw[off];
        if cmd == 7 {
            frames.push(FrameSpan {
                cmd: 7,
                start,
                hdr_end: n,
                end: n,
            });
            break;
        }
        if !matches!(cmd, 1..=6 | 8) || off + 1 + 4 + slot > n {
            frames.push(FrameSpan {
                cmd: 0,
                start,
                hdr_end: n,
                end: n,
            });
            break;
        }
        let p = off + 1 + 4 + slot;
        match cmd {
            1 | 2 => {
                if p + 88 > n {
                    frames.push(FrameSpan {
                        cmd: 0,
                        start,
                        hdr_end: n,
                        end: n,
                    });
                    break;
                }
                let plen = i32::from_le_bytes(raw[p + 84..p + 88].try_into().unwrap());
                if plen < 0 || p + 88 + plen as usize > n {
                    frames.push(FrameSpan {
                        cmd: 0,
                        start,
                        hdr_end: n,
                        end: n,
                    });
                    break;
                }
                let hdr_end = p + 88;
                off = hdr_end + plen as usize;
                frames.push(FrameSpan {
                    cmd,
                    start,
                    hdr_end,
                    end: off,
                });
            }
            3 => {
                off = p;
                frames.push(FrameSpan {
                    cmd: 3,
                    start,
                    hdr_end: p,
                    end: p,
                });
            }
            4 | 6 | 8 => {
                if p + 4 > n {
                    frames.push(FrameSpan {
                        cmd: 0,
                        start,
                        hdr_end: n,
                        end: n,
                    });
                    break;
                }
                let plen = i32::from_le_bytes(raw[p..p + 4].try_into().unwrap());
                if plen < 0 || p + 4 + plen as usize > n {
                    frames.push(FrameSpan {
                        cmd: 0,
                        start,
                        hdr_end: n,
                        end: n,
                    });
                    break;
                }
                let hdr_end = p + 4;
                off = hdr_end + plen as usize;
                frames.push(FrameSpan {
                    cmd,
                    start,
                    hdr_end,
                    end: off,
                });
            }
            5 => {
                if p + 8 > n {
                    frames.push(FrameSpan {
                        cmd: 0,
                        start,
                        hdr_end: n,
                        end: n,
                    });
                    break;
                }
                let plen = i32::from_le_bytes(raw[p + 4..p + 8].try_into().unwrap());
                if plen < 0 || p + 8 + plen as usize > n {
                    frames.push(FrameSpan {
                        cmd: 0,
                        start,
                        hdr_end: n,
                        end: n,
                    });
                    break;
                }
                let hdr_end = p + 8;
                off = hdr_end + plen as usize;
                frames.push(FrameSpan {
                    cmd: 5,
                    start,
                    hdr_end,
                    end: off,
                });
            }
            _ => unreachable!(),
        }
    }
    frames
}

fn zstd_compress_stream(data: &[u8], level: i32, force_raw: bool) -> Result<(u8, Vec<u8>)> {
    if force_raw || data.len() < 32 {
        return Ok((0, data.to_vec()));
    }
    let mut comp = zstd::bulk::Compressor::new(level)?;
    let _ = comp.window_log(25);
    let c = comp.compress(data)?;
    if c.len() + 2 < data.len() {
        Ok((1, c))
    } else {
        Ok((0, data.to_vec()))
    }
}

fn pack_substreams(subs: &[&[u8]]) -> Vec<u8> {
    let total_payload: usize = subs.iter().map(|s| s.len()).sum();
    let mut buf = Vec::with_capacity(subs.len() * 4 + total_payload);
    for s in subs {
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    }
    for s in subs {
        buf.extend_from_slice(s);
    }
    buf
}

fn encode_packed_groups_levels(groups: &[&[&[u8]]], levels: &[i32]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(128);
    out.push(groups.len() as u8);
    let mut compressed_groups: Vec<(u8, usize, Vec<u8>)> = Vec::with_capacity(groups.len());
    for (gi, subs) in groups.iter().enumerate() {
        let packed = pack_substreams(subs);
        let lvl = levels.get(gi).copied().unwrap_or(0);
        let force_raw = lvl == 0;
        let (codec, bytes) = zstd_compress_stream(&packed, if force_raw { 1 } else { lvl }, force_raw)?;
        compressed_groups.push((codec, packed.len(), bytes));
    }
    for (codec, raw_len, bytes) in &compressed_groups {
        out.push(*codec);
        out.extend_from_slice(&(*raw_len as u32).to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    }
    for (_, _, bytes) in compressed_groups {
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

fn encode_packed_groups(groups: &[&[&[u8]]], raw_group_mask: &[bool], level: i32) -> Result<Vec<u8>> {
    let levels: Vec<i32> = (0..groups.len())
        .map(|gi| {
            if raw_group_mask.get(gi).copied().unwrap_or(false) {
                0
            } else {
                level
            }
        })
        .collect();
    encode_packed_groups_levels(groups, &levels)
}

fn decode_packed_groups_into_slab<'s>(
    chunk: &[u8],
    group_counts: &[usize],
    slab: &'s mut Vec<u8>,
    dec: &mut zstd::bulk::Decompressor<'_>,
) -> Result<Vec<&'s [u8]>> {
    if chunk.is_empty() {
        bail!("empty packed chunk");
    }
    let ng = chunk[0] as usize;
    if ng != group_counts.len() {
        bail!("packed group count {} != {}", ng, group_counts.len());
    }
    let table_end = 1 + ng * 9;
    if table_end > chunk.len() {
        bail!("truncated group table");
    }

    let mut total_raw = 0usize;
    let mut total_subs = 0usize;
    for i in 0..ng {
        let t = 1 + i * 9;
        let r = u32::from_le_bytes(chunk[t + 1..t + 5].try_into().unwrap()) as usize;
        total_raw += r;
        total_subs += group_counts[i];
    }
    if slab.len() < total_raw + 32 {
        slab.resize(total_raw + 32, 0);
    }

    let mut group_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(ng);
    let mut in_pos = table_end;
    let mut slab_pos = 0usize;
    for i in 0..ng {
        let t = 1 + i * 9;
        let codec = chunk[t];
        let raw_len = u32::from_le_bytes(chunk[t + 1..t + 5].try_into().unwrap()) as usize;
        let comp_len = u32::from_le_bytes(chunk[t + 5..t + 9].try_into().unwrap()) as usize;
        if in_pos + comp_len > chunk.len() {
            bail!("truncated group payload {}", i);
        }
        let src = &chunk[in_pos..in_pos + comp_len];
        in_pos += comp_len;
        let dst = &mut slab[slab_pos..slab_pos + raw_len];
        if codec == 0 {
            if src.len() != raw_len {
                bail!("raw group len mismatch");
            }
            dst.copy_from_slice(src);
        } else if codec == 1 {
            let got = dec.decompress_to_buffer(src, dst)?;
            if got != raw_len {
                bail!("zstd group len mismatch {} != {}", got, raw_len);
            }
        } else {
            bail!("unknown group codec {}", codec);
        }
        group_ranges.push((slab_pos, raw_len, group_counts[i]));
        slab_pos += raw_len;
    }

    let slab_ref: &'s [u8] = &slab[..total_raw];
    let mut slices: Vec<&'s [u8]> = Vec::with_capacity(total_subs);
    for (g_off, g_len, k) in group_ranges {
        let hdr_bytes = k * 4;
        if hdr_bytes > g_len {
            bail!("group header overflow");
        }
        let g = &slab_ref[g_off..g_off + g_len];
        let mut p = hdr_bytes;
        for si in 0..k {
            let slen = u32::from_le_bytes(g[si * 4..si * 4 + 4].try_into().unwrap()) as usize;
            if p + slen > g_len {
                bail!("substream {} overflow", si);
            }
            slices.push(&g[p..p + slen]);
            p += slen;
        }
    }
    Ok(slices)
}

pub fn inspect_stream_stats(compressed: &[u8]) -> Result<Vec<(String, usize, usize)>> {
    if compressed.len() < 24 || &compressed[..4] != MAGIC {
        bail!("invalid TFD1 magic");
    }
    let flags = compressed[5];
    if flags == 0 {
        return Ok(Vec::new());
    }
    let hdr_len = u32::from_le_bytes(compressed[15..19].try_into().unwrap()) as usize;
    let mut pos = 19 + hdr_len;
    if (flags & 2) != 0 {
        let slen = u32::from_le_bytes(compressed[pos + 5..pos + 9].try_into().unwrap()) as usize;
        pos += 9 + slen;
    }
    let num_chunks = u32::from_le_bytes(compressed[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut in_off = pos + num_chunks * 8;
    let group_names = [
        "grp0_hdrs_dict",
        "grp1_ctrl_pat",
        "grp2_res_small",
        "grp3_res_coord",
        "grp4_res_f32",
        "grp5_misc_msgs",
        "grp6_raw_pay",
        "chunk_non_p3",
    ];
    let mut stats: Vec<(String, usize, usize)> =
        group_names.iter().map(|s| (s.to_string(), 0, 0)).collect();

    for i in 0..num_chunks {
        let idx_p = pos + i * 8;
        let raw_sz = u32::from_le_bytes(compressed[idx_p..idx_p + 4].try_into().unwrap()) as usize;
        let comp_sz =
            u32::from_le_bytes(compressed[idx_p + 4..idx_p + 8].try_into().unwrap()) as usize;
        let chunk = &compressed[in_off..in_off + comp_sz];
        in_off += comp_sz;
        let mode = chunk[0];
        let body = &chunk[1..];
        if mode == MODE_PHASE3 || mode == MODE_PHASE3_SP || mode == MODE_ENTITY_BLOB {
            let ng = body[0] as usize;
            for j in 0..ng.min(7) {
                let t = 1 + j * 9;
                let r = u32::from_le_bytes(body[t + 1..t + 5].try_into().unwrap()) as usize;
                let c = u32::from_le_bytes(body[t + 5..t + 9].try_into().unwrap()) as usize;
                stats[j].1 += r;
                stats[j].2 += c;
            }
        } else {
            stats[7].1 += raw_sz;
            stats[7].2 += comp_sz;
        }
    }
    Ok(stats)
}

fn compress_chunk_phase2(
    raw: &[u8],
    frames: &[FrameSpan],
    has_slot: bool,
    level: i32,
) -> Result<Vec<u8>> {
    let chunk_start = frames.first().map(|f| f.start).unwrap_or(0);
    let chunk_end = frames.last().map(|f| f.end).unwrap_or(0);
    let raw_slice = &raw[chunk_start..chunk_end];

    if frames.len() < 16 {
        let (raw_codec, raw_zstd) = zstd_compress_stream(raw_slice, level, false)?;
        let raw_best_mode = if raw_codec == 1 {
            MODE_RAW_ZSTD
        } else {
            MODE_RAW_LIT
        };
        let mut out = Vec::with_capacity(1 + raw_zstd.len());
        out.push(raw_best_mode);
        out.extend_from_slice(&raw_zstd);
        return Ok(out);
    }

    let mut cmds = Vec::with_capacity(frames.len());
    let mut c2_hdr = Cmd2HeaderEncoder::new();
    let mut c2_plens = Vec::new();
    let mut c2_pays = Vec::new();
    let mut c5_enc = Cmd5Encoder::new();
    let mut c4_frames = Vec::new();
    let mut other_frames = Vec::new();

    for f in frames {
        cmds.push(f.cmd);
        match f.cmd {
            2 => {
                c2_hdr.push(&raw[f.start + 1..f.hdr_end - 4], has_slot);
                c2_plens.extend_from_slice(&raw[f.hdr_end - 4..f.hdr_end]);
                c2_pays.extend_from_slice(&raw[f.hdr_end..f.end]);
            }
            5 => c5_enc.push(&raw[f.start..f.end], has_slot),
            4 => c4_frames.extend_from_slice(&raw[f.start..f.end]),
            _ => other_frames.extend_from_slice(&raw[f.start..f.end]),
        }
    }

    let g0: &[&[u8]] = &[
        &cmds,
        &c2_hdr.streams.mask,
        &c2_hdr.streams.tick_d,
        &c2_hdr.streams.flags_slot,
        &c2_hdr.streams.seq_d,
        &c2_hdr.streams.view_d,
        &c2_plens,
        &c5_enc.streams.flags_lo,
        &c5_enc.streams.presence,
        &c5_enc.streams.tick_seq,
        &c5_enc.streams.vals,
        &c5_enc.streams.tail_byte,
        &c5_enc.streams.raw_fallback,
        &c4_frames,
        &other_frames,
    ];
    let g1: &[&[u8]] = &[&c2_pays];
    let encoded = encode_packed_groups(&[g0, g1], &[false, false], level)?;

    let (raw_codec, raw_zstd) = zstd_compress_stream(raw_slice, level, false)?;
    if encoded.len() < raw_zstd.len() {
        let mut out = Vec::with_capacity(1 + encoded.len());
        out.push(MODE_PHASE2);
        out.extend_from_slice(&encoded);
        Ok(out)
    } else {
        let raw_best_mode = if raw_codec == 1 {
            MODE_RAW_ZSTD
        } else {
            MODE_RAW_LIT
        };
        let mut out = Vec::with_capacity(1 + raw_zstd.len());
        out.push(raw_best_mode);
        out.extend_from_slice(&raw_zstd);
        Ok(out)
    }
}

fn prefix_len_u32(len: usize, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

#[allow(clippy::too_many_arguments)]
fn compress_chunk_phase3(
    raw: &[u8],
    frames: &[FrameSpan],
    has_slot: bool,
    is_stv: bool,
    net_proto: u32,
    schema: &DemoSchema,
    start_classes: &[u16; 2048],
    level: i32,
    sparse_balanced: bool,
) -> Result<Vec<u8>> {
    let chunk_start = frames.first().map(|f| f.start).unwrap_or(0);
    let chunk_end = frames.last().map(|f| f.end).unwrap_or(0);
    let raw_slice = &raw[chunk_start..chunk_end];

    if frames.len() < 16 {
        let (raw_codec, raw_zstd) = zstd_compress_stream(raw_slice, level, false)?;
        let raw_best_mode = if raw_codec == 1 {
            MODE_RAW_ZSTD
        } else {
            MODE_RAW_LIT
        };
        let mut out = Vec::with_capacity(1 + raw_zstd.len());
        out.push(raw_best_mode);
        out.extend_from_slice(&raw_zstd);
        return Ok(out);
    }

    let mut c2_pays: Vec<&[u8]> = Vec::with_capacity(frames.len() / 2);
    for f in frames {
        if f.cmd == 2 {
            c2_pays.push(&raw[f.hdr_end..f.end]);
        }
    }
    let (_templates, tpl_lookup, tpl_dict_bytes) =
        ChunkMessageEncoder::build_templates_for_chunk(schema, net_proto, &c2_pays, start_classes);

    let mut snap_vec = Vec::with_capacity(256);
    for (i, &cid) in start_classes.iter().enumerate() {
        if cid != UNKNOWN_CLASS {
            snap_vec.push((i as u16, cid));
        }
    }
    let use_d2 = is_stv;
    let f32_shuf = is_stv;
    let snap_bytes = encode_snapshot(&snap_vec, use_d2, f32_shuf);
    let arena = EntityArena::from_snapshot(&snap_vec, use_d2);

    let mut msg_enc = ChunkMessageEncoder::new(
        net_proto,
        schema,
        &tpl_lookup,
        tpl_dict_bytes,
        arena,
        use_d2,
        f32_shuf,
    );

    let mut cmds = Vec::with_capacity(frames.len());
    let mut c2_hdr = Cmd2HeaderEncoder::new();
    let mut c5_enc = Cmd5Encoder::new();
    let mut c4_frames = Vec::new();
    let mut other_frames = Vec::new();

    for f in frames {
        cmds.push(f.cmd);
        match f.cmd {
            2 => {
                c2_hdr.push(&raw[f.start + 1..f.hdr_end - 4], has_slot);
                msg_enc.push_cmd2_payload(&raw[f.hdr_end..f.end]);
            }
            5 => c5_enc.push(&raw[f.start..f.end], has_slot),
            4 => c4_frames.extend_from_slice(&raw[f.start..f.end]),
            _ => other_frames.extend_from_slice(&raw[f.start..f.end]),
        }
    }

    let (ms, pe, tpl_dict) = msg_enc.finish();

    let g0: &[&[u8]] = &[
        &cmds,
        &c2_hdr.streams.mask,
        &c2_hdr.streams.tick_d,
        &c2_hdr.streams.flags_slot,
        &c2_hdr.streams.seq_d,
        &c2_hdr.streams.view_d,
        &c5_enc.streams.flags_lo,
        &c5_enc.streams.presence,
        &c5_enc.streams.tick_seq,
        &c5_enc.streams.vals,
        &c5_enc.streams.tail_byte,
        &c5_enc.streams.raw_fallback,
        &pe.msg_hdr,
        &snap_bytes,
        &tpl_dict,
    ];
    let g1: &[&[u8]] = &[
        &ms.shape,
        &ms.shape_ext,
        &ms.nt_flags,
        &ms.nt_vals,
        &ms.tail_byte,
        &pe.ent_ctrl,
        &pe.ent_ovf,
        &pe.enter_meta,
        &pe.removed,
        &pe.prop_pat,
        &pe.custom_props,
    ];
    let g2: &[&[u8]] = &[&pe.res_bool, &pe.res_small, &pe.res_small_ovf];
    let g3: &[&[u8]] = &[&pe.res_coord, &pe.res_coord_ovf];
    let g4: &[&[u8]] = &[&pe.f32_0, &pe.f32_1];
    let g5: &[&[u8]] = &[
        &ms.sounds,
        &ms.tempent,
        &ms.other_msgs,
        &c4_frames,
        &other_frames,
        &pe.strings,
        &pe.misc_bits,
        &pe.noncanon,
        &pe.extra_bits,
        &ms.raw_fallback,
    ];
    let g6: &[&[u8]] = &[&ms.voice_raw, &pe.f32_raw];

    let (chunk_mode, encoded) = if sparse_balanced {
        let bp = prefix_len_u32(pe.res_bool.len(), &pack_bools(&pe.res_bool));
        let (rs_m, rs_nz) = pack_sparse_bytes(&pe.res_small);
        let rs_m_len = prefix_len_u32(pe.res_small.len(), &rs_m);
        let (rc_m, rc_nz) = pack_sparse_bytes(&pe.res_coord);
        let rc_m_len = prefix_len_u32(pe.res_coord.len(), &rc_m);

        let g2_sp: &[&[u8]] = &[&bp, &rs_m_len, &rs_nz, &pe.res_small_ovf];
        let g3_sp: &[&[u8]] = &[&rc_m_len, &rc_nz, &pe.res_coord_ovf];
        let fast = fast_zstd_level();
        let meta_lvl = level.min(3);
        let enc = encode_packed_groups_levels(
            &[g0, g1, g2_sp, g3_sp, g4, g5, g6],
            &[meta_lvl, meta_lvl, fast, fast, 0, meta_lvl, 0],
        )?;
        (MODE_PHASE3_SP, enc)
    } else {
        let enc = encode_packed_groups(
            &[g0, g1, g2, g3, g4, g5, g6],
            &[false, false, false, false, false, false, true],
            level,
        )?;
        (MODE_PHASE3, enc)
    };

    if encoded.len() * 100 >= raw_slice.len() * 45 {
        let (raw_codec, raw_zstd) = zstd_compress_stream(raw_slice, level, false)?;
        if raw_zstd.len() <= encoded.len() {
            let raw_best_mode = if raw_codec == 1 {
                MODE_RAW_ZSTD
            } else {
                MODE_RAW_LIT
            };
            let mut out = Vec::with_capacity(1 + raw_zstd.len());
            out.push(raw_best_mode);
            out.extend_from_slice(&raw_zstd);
            return Ok(out);
        }
    }

    let mut out = Vec::with_capacity(1 + encoded.len());
    out.push(chunk_mode);
    out.extend_from_slice(&encoded);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn compress_chunk_entity_blob(
    raw: &[u8],
    frames: &[FrameSpan],
    has_slot: bool,
    net_proto: u32,
    schema: &DemoSchema,
    start_classes: &[u16; 2048],
    raw_fallback_level: i32,
) -> Result<Vec<u8>> {
    let chunk_start = frames.first().map(|f| f.start).unwrap_or(0);
    let chunk_end = frames.last().map(|f| f.end).unwrap_or(0);
    let raw_slice = &raw[chunk_start..chunk_end];

    if frames.len() < 16 {
        let (raw_codec, raw_zstd) = zstd_compress_stream(raw_slice, raw_fallback_level, false)?;
        let raw_best_mode = if raw_codec == 1 {
            MODE_RAW_ZSTD
        } else {
            MODE_RAW_LIT
        };
        let mut out = Vec::with_capacity(1 + raw_zstd.len());
        out.push(raw_best_mode);
        out.extend_from_slice(&raw_zstd);
        return Ok(out);
    }

    let mut msg_enc = BlobMessageEncoder::new(net_proto, schema, *start_classes);
    let mut cmds = Vec::with_capacity(frames.len());
    let mut c2_hdr = Cmd2HeaderEncoder::new();
    let mut c5_enc = Cmd5Encoder::new();
    let mut c4_frames = Vec::new();
    let mut other_frames = Vec::new();

    for f in frames {
        cmds.push(f.cmd);
        match f.cmd {
            2 => {
                c2_hdr.push(&raw[f.start + 1..f.hdr_end - 4], has_slot);
                msg_enc.push_cmd2_payload(&raw[f.hdr_end..f.end]);
            }
            5 => c5_enc.push(&raw[f.start..f.end], has_slot),
            4 => c4_frames.extend_from_slice(&raw[f.start..f.end]),
            _ => other_frames.extend_from_slice(&raw[f.start..f.end]),
        }
    }

    let (ms, eb) = msg_enc.finish();
    let g0: &[&[u8]] = &[
        &cmds,
        &c2_hdr.streams.mask,
        &c2_hdr.streams.tick_d,
        &c2_hdr.streams.flags_slot,
        &c2_hdr.streams.seq_d,
        &c2_hdr.streams.view_d,
        &c5_enc.streams.flags_lo,
        &c5_enc.streams.presence,
        &c5_enc.streams.tick_seq,
        &c5_enc.streams.vals,
        &c5_enc.streams.tail_byte,
        &c5_enc.streams.raw_fallback,
        &ms.shape,
        &ms.shape_ext,
        &ms.nt_flags,
        &ms.nt_vals,
        &ms.tail_byte,
        &eb.pe_flags,
        &eb.pe_varints,
        &eb.ent_op,
        &eb.ent_diff_ext,
        &eb.blob_op_ext,
        &eb.blob_lens,
        &eb.pe_tails,
    ];
    let g1: &[&[u8]] = &[&eb.nz_masks];
    let g2: &[&[u8]] = &[&eb.xor_payload];
    let g3: &[&[u8]] = &[&eb.raw_payload];
    let g4: &[&[u8]] = &[
        &ms.sounds,
        &ms.tempent,
        &ms.other_msgs,
        &c4_frames,
        &other_frames,
        &ms.raw_fallback,
    ];
    let g5: &[&[u8]] = &[&ms.voice_raw];

    let encoded = encode_packed_groups_levels(
        &[g0, g1, g2, g3, g4, g5],
        &[3, 3, 1, 1, 3, 0],
    )?;

    if encoded.len() * 100 >= raw_slice.len() * 50 {
        let (raw_codec, raw_zstd) = zstd_compress_stream(raw_slice, raw_fallback_level, false)?;
        if raw_zstd.len() <= encoded.len() {
            let raw_best_mode = if raw_codec == 1 {
                MODE_RAW_ZSTD
            } else {
                MODE_RAW_LIT
            };
            let mut out = Vec::with_capacity(1 + raw_zstd.len());
            out.push(raw_best_mode);
            out.extend_from_slice(&raw_zstd);
            return Ok(out);
        }
    }

    let mut out = Vec::with_capacity(1 + encoded.len());
    out.push(MODE_ENTITY_BLOB);
    out.extend_from_slice(&encoded);
    Ok(out)
}

#[inline(always)]
fn copy_non_c25_frame(
    cmd: u8,
    slot: usize,
    c4_frames: &[u8],
    other_frames: &[u8],
    out: &mut [u8],
    pos: &mut usize,
    c4_pos: &mut usize,
    oth_pos: &mut usize,
) -> Result<()> {
    match cmd {
        4 => {
            let start = *c4_pos;
            let p = start + 1 + 4 + slot;
            let plen = i32::from_le_bytes(c4_frames[p..p + 4].try_into()?) as usize;
            let end = p + 4 + plen;
            let len = end - start;
            out[*pos..*pos + len].copy_from_slice(&c4_frames[start..end]);
            *pos += len;
            *c4_pos = end;
        }
        1 | 6 | 8 => {
            let start = *oth_pos;
            let p = start + 1 + 4 + slot;
            let end = if cmd == 1 {
                let plen = i32::from_le_bytes(other_frames[p + 84..p + 88].try_into()?) as usize;
                p + 88 + plen
            } else {
                let plen = i32::from_le_bytes(other_frames[p..p + 4].try_into()?) as usize;
                p + 4 + plen
            };
            let len = end - start;
            out[*pos..*pos + len].copy_from_slice(&other_frames[start..end]);
            *pos += len;
            *oth_pos = end;
        }
        3 => {
            let start = *oth_pos;
            let end = start + 1 + 4 + slot;
            let len = end - start;
            out[*pos..*pos + len].copy_from_slice(&other_frames[start..end]);
            *pos += len;
            *oth_pos = end;
        }
        7 | 0 => {
            let rem = other_frames.len() - *oth_pos;
            out[*pos..*pos + rem].copy_from_slice(&other_frames[*oth_pos..*oth_pos + rem]);
            *pos += rem;
            *oth_pos += rem;
        }
        _ => bail!("unknown cmd {} in chunk", cmd),
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_p3_loop<const USE_D2: bool, const F32_SHUF: bool>(
    cmds: &[u8],
    c2_dec: &mut Cmd2HeaderDecoder,
    c5_dec: &mut Cmd5Decoder,
    msg_dec: &mut ChunkMessageDecoder,
    c4_frames: &[u8],
    other_frames: &[u8],
    out: &mut [u8],
    has_slot: bool,
) -> Result<()> {
    let slot = if has_slot { 1usize } else { 0usize };
    let mut pos = 0usize;
    let mut c4_pos = 0usize;
    let mut oth_pos = 0usize;

    for &cmd in cmds {
        match cmd {
            2 => {
                let hdr_len = c2_dec.decode_next_into(&mut out[pos..], has_slot, 0)?;
                let pay_start = pos + hdr_len;
                let pay_len =
                    msg_dec.decode_cmd2_payload::<USE_D2, F32_SHUF>(&mut out[pay_start..])?;
                out[pay_start - 4..pay_start].copy_from_slice(&(pay_len as i32).to_le_bytes());
                pos = pay_start + pay_len;
            }
            5 => {
                pos += c5_dec.decode_next_into(&mut out[pos..], has_slot)?;
            }
            _ => copy_non_c25_frame(
                cmd, slot, c4_frames, other_frames, out, &mut pos, &mut c4_pos, &mut oth_pos,
            )?,
        }
    }
    if pos != out.len() {
        bail!("phase3 len mismatch: {} != {}", pos, out.len());
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_blob_loop(
    cmds: &[u8],
    c2_dec: &mut Cmd2HeaderDecoder,
    c5_dec: &mut Cmd5Decoder,
    msg_dec: &mut BlobMessageDecoder,
    c4_frames: &[u8],
    other_frames: &[u8],
    out: &mut [u8],
    has_slot: bool,
) -> Result<()> {
    let slot = if has_slot { 1usize } else { 0usize };
    let mut pos = 0usize;
    let mut c4_pos = 0usize;
    let mut oth_pos = 0usize;

    for &cmd in cmds {
        match cmd {
            2 => {
                let hdr_len = c2_dec.decode_next_into(&mut out[pos..], has_slot, 0)?;
                let pay_start = pos + hdr_len;
                let pay_len = msg_dec.decode_cmd2_payload(&mut out[pay_start..])?;
                out[pay_start - 4..pay_start].copy_from_slice(&(pay_len as i32).to_le_bytes());
                pos = pay_start + pay_len;
            }
            5 => {
                pos += c5_dec.decode_next_into(&mut out[pos..], has_slot)?;
            }
            _ => copy_non_c25_frame(
                cmd, slot, c4_frames, other_frames, out, &mut pos, &mut c4_pos, &mut oth_pos,
            )?,
        }
    }
    if pos != out.len() {
        bail!("entity_blob len mismatch: {} != {}", pos, out.len());
    }
    Ok(())
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DecodeProfile {
    pub zstd_ms: f64,
    pub schema_ms: f64,
    pub tpl_ms: f64,
    pub decode_ms: f64,
    pub c2_hdr_ms: f64,
    pub c5_ms: f64,
    pub pe_ms: f64,
    pub c4_oth_ms: f64,
    pub pe_tpl_props: u64,
    pub pe_custom_props: u64,
    pub pe_entities: u64,
    pub pe_f32_cnt: u64,
}

fn decompress_chunk_to_slice(
    chunk: &[u8],
    out: &mut [u8],
    has_slot: bool,
    schema: Option<&DemoSchema>,
    slab: &mut Vec<u8>,
    dec: &mut zstd::bulk::Decompressor<'_>,
    mut prof: Option<&mut DecodeProfile>,
) -> Result<()> {
    if chunk.is_empty() {
        bail!("empty chunk");
    }
    let mode = chunk[0];
    let body = &chunk[1..];
    match mode {
        MODE_RAW_LIT => {
            if body.len() != out.len() {
                bail!("raw chunk len mismatch");
            }
            out.copy_from_slice(body);
            Ok(())
        }
        MODE_RAW_ZSTD => {
            let t0 = std::time::Instant::now();
            let got = dec.decompress_to_buffer(body, out)?;
            if let Some(p) = prof.as_deref_mut() {
                p.zstd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            if got != out.len() {
                bail!("raw zstd chunk len mismatch");
            }
            Ok(())
        }
        MODE_PHASE2 => {
            let t0 = std::time::Instant::now();
            let s = decode_packed_groups_into_slab(body, &[15, 1], slab, dec)?;
            if let Some(p) = prof.as_deref_mut() {
                p.zstd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let t1 = std::time::Instant::now();
            let cmds = s[0];
            let mut c2_dec = Cmd2HeaderDecoder::new(s[1], s[2], s[3], s[4], s[5]);
            let c2_plens = s[6];
            let mut c5_dec = Cmd5Decoder::new(s[7], s[8], s[9], s[10], s[11], s[12]);
            let c4_frames = s[13];
            let other_frames = s[14];
            let c2_pays = s[15];

            let slot = if has_slot { 1usize } else { 0usize };
            let mut pos = 0usize;
            let mut c2_plen_pos = 0usize;
            let mut c2_pay_pos = 0usize;
            let mut c4_pos = 0usize;
            let mut oth_pos = 0usize;

            for &cmd in cmds {
                match cmd {
                    2 => {
                        let plen = i32::from_le_bytes(
                            c2_plens[c2_plen_pos..c2_plen_pos + 4].try_into()?,
                        );
                        c2_plen_pos += 4;
                        pos += c2_dec.decode_next_into(&mut out[pos..], has_slot, plen)?;
                        let pu = plen as usize;
                        out[pos..pos + pu].copy_from_slice(&c2_pays[c2_pay_pos..c2_pay_pos + pu]);
                        pos += pu;
                        c2_pay_pos += pu;
                    }
                    5 => {
                        pos += c5_dec.decode_next_into(&mut out[pos..], has_slot)?;
                    }
                    4 => {
                        let start = c4_pos;
                        let p = start + 1 + 4 + slot;
                        let plen = i32::from_le_bytes(c4_frames[p..p + 4].try_into()?) as usize;
                        let end = p + 4 + plen;
                        let len = end - start;
                        out[pos..pos + len].copy_from_slice(&c4_frames[start..end]);
                        pos += len;
                        c4_pos = end;
                    }
                    1 | 6 | 8 => {
                        let start = oth_pos;
                        let p = start + 1 + 4 + slot;
                        let end = if cmd == 1 {
                            let plen = i32::from_le_bytes(
                                other_frames[p + 84..p + 88].try_into()?,
                            ) as usize;
                            p + 88 + plen
                        } else {
                            let plen =
                                i32::from_le_bytes(other_frames[p..p + 4].try_into()?) as usize;
                            p + 4 + plen
                        };
                        let len = end - start;
                        out[pos..pos + len].copy_from_slice(&other_frames[start..end]);
                        pos += len;
                        oth_pos = end;
                    }
                    3 => {
                        let start = oth_pos;
                        let end = start + 1 + 4 + slot;
                        let len = end - start;
                        out[pos..pos + len].copy_from_slice(&other_frames[start..end]);
                        pos += len;
                        oth_pos = end;
                    }
                    7 | 0 => {
                        let rem = other_frames.len() - oth_pos;
                        out[pos..pos + rem].copy_from_slice(&other_frames[oth_pos..oth_pos + rem]);
                        pos += rem;
                        oth_pos += rem;
                    }
                    _ => bail!("unknown cmd {} in phase2 chunk", cmd),
                }
            }
            if pos != out.len() {
                bail!("phase2 len mismatch: {} != {}", pos, out.len());
            }
            if let Some(p) = prof.as_deref_mut() {
                p.decode_ms += t1.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(())
        }
        MODE_PHASE3 => {
            let schema = schema.ok_or_else(|| anyhow::anyhow!("MODE_PHASE3 missing schema"))?;
            let t0 = std::time::Instant::now();
            let s = decode_packed_groups_into_slab(body, &[15, 11, 3, 2, 2, 10, 2], slab, dec)?;
            if let Some(p) = prof.as_deref_mut() {
                p.zstd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let t_tpl = std::time::Instant::now();
            // g0: 0..15, g1: 15..26, g2: 26..29, g3: 29..31, g4: 31..33, g5: 33..43, g6: 43..45
            let cmds = s[0];
            let mut c2_dec = Cmd2HeaderDecoder::new(s[1], s[2], s[3], s[4], s[5]);
            let mut c5_dec = Cmd5Decoder::new(s[6], s[7], s[8], s[9], s[10], s[11]);
            let (arena, templates, use_d2, f32_shuf) =
                decode_templates_and_arena(schema, s[13], s[14])?;

            let mut msg_dec = ChunkMessageDecoder::new(
                schema,
                &templates,
                arena,
                use_d2,
                f32_shuf,
                // msg (10)
                s[15], s[16], s[17], s[18], s[43], s[33], s[34], s[35], s[19], s[42],
                // pe (19)
                s[12], s[20], s[21], s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29],
                s[30], s[31], s[32], s[44], s[38], s[39], s[40], s[41],
            );
            let c4_frames = s[36];
            let other_frames = s[37];
            if let Some(p) = prof.as_deref_mut() {
                p.tpl_ms += t_tpl.elapsed().as_secs_f64() * 1000.0;
            }

            let t_dec = std::time::Instant::now();
            match (use_d2, f32_shuf) {
                (false, false) => decode_p3_loop::<false, false>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
                (true, true) => decode_p3_loop::<true, true>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
                (true, false) => decode_p3_loop::<true, false>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
                (false, true) => decode_p3_loop::<false, true>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
            }
            if let Some(p) = prof.as_deref_mut() {
                p.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(())
        }
        MODE_PHASE3_SP => {
            let schema = schema.ok_or_else(|| anyhow::anyhow!("MODE_PHASE3_SP missing schema"))?;
            let t0 = std::time::Instant::now();
            let s = decode_packed_groups_into_slab(body, &[15, 11, 4, 3, 2, 10, 2], slab, dec)?;
            if let Some(p) = prof.as_deref_mut() {
                p.zstd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let t_tpl = std::time::Instant::now();
            if s[26].len() < 4 || s[27].len() < 4 || s[30].len() < 4 {
                bail!("truncated packed residual header");
            }
            let bool_len = u32::from_le_bytes(s[26][..4].try_into().unwrap()) as usize;
            let rs_len = u32::from_le_bytes(s[27][..4].try_into().unwrap()) as usize;
            let rc_len = u32::from_le_bytes(s[30][..4].try_into().unwrap()) as usize;
            let mut unp_bool = Vec::new();
            let mut unp_small = Vec::new();
            let mut unp_coord = Vec::new();
            unpack_bools(&s[26][4..], bool_len, &mut unp_bool)?;
            unpack_sparse(&s[27][4..], s[28], rs_len, &mut unp_small)?;
            unpack_sparse(&s[30][4..], s[31], rc_len, &mut unp_coord)?;
            if let Some(p) = prof.as_deref_mut() {
                p.zstd_ms += t_tpl.elapsed().as_secs_f64() * 1000.0;
            }

            let t_tpl2 = std::time::Instant::now();
            let cmds = s[0];
            let mut c2_dec = Cmd2HeaderDecoder::new(s[1], s[2], s[3], s[4], s[5]);
            let mut c5_dec = Cmd5Decoder::new(s[6], s[7], s[8], s[9], s[10], s[11]);
            let (arena, templates, use_d2, f32_shuf) =
                decode_templates_and_arena(schema, s[13], s[14])?;
            let mut msg_dec = ChunkMessageDecoder::new(
                schema,
                &templates,
                arena,
                use_d2,
                f32_shuf,
                s[15], s[16], s[17], s[18], s[45], s[35], s[36], s[37], s[19], s[44],
                s[12], s[20], s[21], s[22], s[23], s[24], s[25],
                &unp_bool,
                &unp_small,
                s[29],
                &unp_coord,
                s[32],
                s[33], s[34], s[46], s[40], s[41], s[42], s[43],
            );
            let c4_frames = s[38];
            let other_frames = s[39];
            if let Some(p) = prof.as_deref_mut() {
                p.tpl_ms += t_tpl2.elapsed().as_secs_f64() * 1000.0;
            }
            let t_dec = std::time::Instant::now();
            match (use_d2, f32_shuf) {
                (false, false) => decode_p3_loop::<false, false>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
                (true, true) => decode_p3_loop::<true, true>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
                (true, false) => decode_p3_loop::<true, false>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
                (false, true) => decode_p3_loop::<false, true>(
                    cmds, &mut c2_dec, &mut c5_dec, &mut msg_dec, c4_frames, other_frames, out,
                    has_slot,
                )?,
            }
            if let Some(p) = prof.as_deref_mut() {
                p.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(())
        }
        MODE_ENTITY_BLOB => {
            let t0 = std::time::Instant::now();
            let s = decode_packed_groups_into_slab(body, &[24, 1, 1, 1, 6, 1], slab, dec)?;
            if let Some(p) = prof.as_deref_mut() {
                p.zstd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let t_dec = std::time::Instant::now();
            let cmds = s[0];
            let mut c2_dec = Cmd2HeaderDecoder::new(s[1], s[2], s[3], s[4], s[5]);
            let mut c5_dec = Cmd5Decoder::new(s[6], s[7], s[8], s[9], s[10], s[11]);
            let mut msg_dec = BlobMessageDecoder::new(
                s[12], s[13], s[14], s[15], s[33], s[27], s[28], s[29], s[16], s[32], s[17],
                s[18], s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26],
            );
            decode_blob_loop(
                cmds,
                &mut c2_dec,
                &mut c5_dec,
                &mut msg_dec,
                s[30],
                s[31],
                out,
                has_slot,
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(())
        }
        _ => bail!("unknown chunk mode {}", mode),
    }
}

pub fn compress_demo(raw: &[u8], opts: &CompressOptions) -> Result<Vec<u8>> {
    if raw.len() < 1072 || &raw[..8] != b"HL2DEMO\0" {
        let (codec, bytes) = zstd_compress_stream(raw, opts.zstd_level, false)?;
        let mut out = Vec::with_capacity(19 + bytes.len());
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.push(0);
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        out.push(codec);
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&bytes);
        return Ok(out);
    }

    let dem_proto = i32::from_le_bytes(raw[8..12].try_into().unwrap());
    let net_proto = i32::from_le_bytes(raw[12..16].try_into().unwrap()) as u32;
    let is_stv = &raw[276..289] == b"SourceTV Demo";
    let has_slot = dem_proto >= 4;
    let slot = if has_slot { 1usize } else { 0usize };
    let frames = scan_frames(raw, 1072, has_slot);

    let dt_frame = frames.iter().find(|f| f.cmd == 6).copied();
    let first_c2_idx = frames.iter().position(|f| f.cmd == 2).unwrap_or(frames.len());
    let dt_idx = frames.iter().position(|f| f.cmd == 6);

    let schema: Option<DemoSchema> = dt_frame.and_then(|dt| {
        let body_start = dt.start + 1 + slot;
        if body_start < dt.end {
            DemoSchema::from_datatable_body(&raw[body_start..dt.end]).ok()
        } else {
            None
        }
    });

    let mut chunk_ranges: Vec<(usize, usize, bool)> = Vec::new();
    let prefix_end = if schema.is_some() {
        let dt_end_idx = dt_idx.map(|i| i + 1).unwrap_or(0);
        first_c2_idx.max(dt_end_idx).min(frames.len())
    } else {
        0
    };

    if prefix_end > 0 {
        chunk_ranges.push((0, prefix_end, false));
    }

    let mut cur_start = prefix_end;
    let mut cur_bytes = 0usize;
    for idx in prefix_end..frames.len() {
        cur_bytes += frames[idx].end - frames[idx].start;
        if cur_bytes >= opts.chunk_target_bytes && idx + 1 < frames.len() {
            chunk_ranges.push((cur_start, idx + 1, schema.is_some()));
            cur_start = idx + 1;
            cur_bytes = 0;
        }
    }
    if cur_start < frames.len() {
        chunk_ranges.push((cur_start, frames.len(), schema.is_some()));
    }

    let mut chunk_snapshots: Vec<Option<[u16; 2048]>> = Vec::with_capacity(chunk_ranges.len());
    if let Some(ref sc) = schema {
        let mut ent_classes = [UNKNOWN_CLASS; 2048];
        for &(a, b, allow_p3) in &chunk_ranges {
            if allow_p3 {
                chunk_snapshots.push(Some(ent_classes));
            } else {
                chunk_snapshots.push(None);
            }
            for f in &frames[a..b] {
                if f.cmd == 1 || f.cmd == 2 {
                    let _ = scan_payload_for_entities(
                        &raw[f.hdr_end..f.end],
                        net_proto,
                        sc,
                        &mut ent_classes,
                        None,
                    );
                }
            }
        }
    } else {
        chunk_snapshots.resize(chunk_ranges.len(), None);
    }

    let compress_one = |(&(a, b, allow_p3), snap_opt): (&(usize, usize, bool), &Option<[u16; 2048]>)| -> Result<(u32, Vec<u8>)> {
        let slice_frames = &frames[a..b];
        let raw_sz = (slice_frames.last().unwrap().end - slice_frames[0].start) as u32;
        let comp = if allow_p3 {
            match opts.mode {
                CompressMode::Max => compress_chunk_phase3(
                    raw,
                    slice_frames,
                    has_slot,
                    is_stv,
                    net_proto,
                    schema.as_ref().unwrap(),
                    snap_opt.as_ref().unwrap(),
                    opts.zstd_level,
                    false,
                )?,
                CompressMode::Balanced => compress_chunk_phase3(
                    raw,
                    slice_frames,
                    has_slot,
                    is_stv,
                    net_proto,
                    schema.as_ref().unwrap(),
                    snap_opt.as_ref().unwrap(),
                    opts.zstd_level,
                    true,
                )?,
                CompressMode::Fast => {
                    if is_stv {
                        compress_chunk_phase3(
                            raw,
                            slice_frames,
                            has_slot,
                            is_stv,
                            net_proto,
                            schema.as_ref().unwrap(),
                            snap_opt.as_ref().unwrap(),
                            opts.zstd_level,
                            true,
                        )?
                    } else {
                        compress_chunk_entity_blob(
                            raw,
                            slice_frames,
                            has_slot,
                            net_proto,
                            schema.as_ref().unwrap(),
                            snap_opt.as_ref().unwrap(),
                            fast_zstd_level(),
                        )?
                    }
                }
            }
        } else {
            compress_chunk_phase2(raw, slice_frames, has_slot, opts.zstd_level)?
        };
        Ok((raw_sz, comp))
    };

    #[cfg(feature = "parallel")]
    let compressed_chunks: Vec<(u32, Vec<u8>)> = if opts.parallel && chunk_ranges.len() > 1 {
        chunk_ranges
            .par_iter()
            .zip(chunk_snapshots.par_iter())
            .map(compress_one)
            .collect::<Result<Vec<_>>>()?
    } else {
        chunk_ranges
            .iter()
            .zip(chunk_snapshots.iter())
            .map(compress_one)
            .collect::<Result<Vec<_>>>()?
    };

    #[cfg(not(feature = "parallel"))]
    let compressed_chunks: Vec<(u32, Vec<u8>)> = chunk_ranges
        .iter()
        .zip(chunk_snapshots.iter())
        .map(compress_one)
        .collect::<Result<Vec<_>>>()?;

    let hdr_lvl = match opts.mode {
        CompressMode::Max => opts.zstd_level,
        CompressMode::Balanced | CompressMode::Fast => opts.zstd_level.min(3),
    };
    let (hdr_codec, hdr_bytes) = zstd_compress_stream(&raw[..1072], hdr_lvl, false)?;
    let needs_schema = compressed_chunks
        .iter()
        .any(|(_, c)| !c.is_empty() && (c[0] == MODE_PHASE3 || c[0] == MODE_PHASE3_SP));
    let schema_encoded = if needs_schema {
        schema.as_ref().map(|sc| {
            let raw_sc = sc.encode_compact();
            let (sc_codec, sc_bytes) = zstd_compress_stream(&raw_sc, hdr_lvl, false).unwrap();
            (sc_codec, raw_sc.len() as u32, sc_bytes)
        })
    } else {
        None
    };
    let flags = 1u8 | if schema_encoded.is_some() { 2 } else { 0 };

    let total_chunks_len: usize = compressed_chunks.iter().map(|c| c.1.len()).sum();
    let mut out = Vec::with_capacity(
        64 + hdr_bytes.len()
            + schema_encoded.as_ref().map(|s| 9 + s.2.len()).unwrap_or(0)
            + compressed_chunks.len() * 8
            + total_chunks_len,
    );
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(flags);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.push(hdr_codec);
    out.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    if let Some((sc_codec, sc_raw_len, sc_bytes)) = schema_encoded {
        out.push(sc_codec);
        out.extend_from_slice(&sc_raw_len.to_le_bytes());
        out.extend_from_slice(&(sc_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&sc_bytes);
    }
    out.extend_from_slice(&(compressed_chunks.len() as u32).to_le_bytes());
    for (raw_sz, comp) in &compressed_chunks {
        out.extend_from_slice(&raw_sz.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    }
    for (_, comp) in compressed_chunks {
        out.extend_from_slice(&comp);
    }
    Ok(out)
}

pub fn raw_len(compressed: &[u8]) -> Result<usize> {
    if compressed.len() < 19 || &compressed[..4] != MAGIC {
        bail!("invalid TFD1 magic");
    }
    Ok(u64::from_le_bytes(compressed[6..14].try_into().unwrap()) as usize)
}

pub fn decompress_demo_into(compressed: &[u8], out: &mut [u8], parallel: bool) -> Result<usize> {
    decompress_demo_into_profiled(compressed, out, parallel, None)
}

pub fn decompress_demo_into_profiled(
    compressed: &[u8],
    out: &mut [u8],
    parallel: bool,
    mut prof: Option<&mut DecodeProfile>,
) -> Result<usize> {
    if compressed.len() < 19 || &compressed[..4] != MAGIC {
        bail!("invalid TFD1 magic");
    }
    let version = compressed[4];
    if version != VERSION {
        bail!("unsupported TFD1 version {}", version);
    }
    let flags = compressed[5];
    let raw_len = u64::from_le_bytes(compressed[6..14].try_into().unwrap()) as usize;
    if out.len() < raw_len {
        bail!("output buffer {} < required {}", out.len(), raw_len);
    }
    let out = &mut out[..raw_len];

    let mut dec = zstd::bulk::Decompressor::new()?;
    dec.window_log_max(31)?;

    if flags == 0 {
        let codec = compressed[14];
        let clen = u32::from_le_bytes(compressed[15..19].try_into().unwrap()) as usize;
        let payload = &compressed[19..19 + clen];
        if codec == 0 {
            out.copy_from_slice(payload);
        } else {
            let got = dec.decompress_to_buffer(payload, out)?;
            if got != raw_len {
                bail!("fallback len mismatch");
            }
        }
        return Ok(raw_len);
    }

    let hdr_codec = compressed[14];
    let hdr_len = u32::from_le_bytes(compressed[15..19].try_into().unwrap()) as usize;
    let mut pos = 19;
    if pos + hdr_len + 4 > compressed.len() {
        bail!("truncated TFD1 header");
    }
    if hdr_codec == 0 {
        out[..1072].copy_from_slice(&compressed[pos..pos + 1072]);
    } else {
        let got = dec.decompress_to_buffer(&compressed[pos..pos + hdr_len], &mut out[..1072])?;
        if got != 1072 {
            bail!("header len mismatch");
        }
    }
    pos += hdr_len;

    let mut slab = Vec::with_capacity(4 * 1024 * 1024);

    let schema: Option<DemoSchema> = if (flags & 2) != 0 {
        let t_sc = std::time::Instant::now();
        if pos + 9 > compressed.len() {
            bail!("truncated schema header");
        }
        let sc_codec = compressed[pos];
        let sc_raw_len = u32::from_le_bytes(compressed[pos + 1..pos + 5].try_into().unwrap()) as usize;
        let sc_comp_len = u32::from_le_bytes(compressed[pos + 5..pos + 9].try_into().unwrap()) as usize;
        pos += 9;
        if pos + sc_comp_len > compressed.len() {
            bail!("truncated schema payload");
        }
        let sc_slice = &compressed[pos..pos + sc_comp_len];
        pos += sc_comp_len;
        let sc = if sc_codec == 0 {
            DemoSchema::decode_compact(sc_slice)?
        } else {
            if slab.len() < sc_raw_len {
                slab.resize(sc_raw_len, 0);
            }
            let got = dec.decompress_to_buffer(sc_slice, &mut slab[..sc_raw_len])?;
            if got != sc_raw_len {
                bail!("schema zstd len mismatch");
            }
            DemoSchema::decode_compact(&slab[..sc_raw_len])?
        };
        if let Some(p) = prof.as_deref_mut() {
            p.schema_ms += t_sc.elapsed().as_secs_f64() * 1000.0;
        }
        Some(sc)
    } else {
        None
    };

    let dem_proto = i32::from_le_bytes(out[8..12].try_into().unwrap());
    let has_slot = dem_proto >= 4;

    let num_chunks = u32::from_le_bytes(compressed[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if pos + num_chunks * 8 > compressed.len() {
        bail!("truncated chunk table");
    }

    let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(num_chunks);
    let mut out_off = 1072usize;
    let mut in_off = pos + num_chunks * 8;
    for i in 0..num_chunks {
        let idx_p = pos + i * 8;
        let raw_sz = u32::from_le_bytes(compressed[idx_p..idx_p + 4].try_into().unwrap()) as usize;
        let comp_sz =
            u32::from_le_bytes(compressed[idx_p + 4..idx_p + 8].try_into().unwrap()) as usize;
        if out_off + raw_sz > raw_len || in_off + comp_sz > compressed.len() {
            bail!("invalid chunk {} bounds", i);
        }
        jobs.push((out_off, raw_sz, in_off, comp_sz));
        out_off += raw_sz;
        in_off += comp_sz;
    }
    if out_off != raw_len {
        bail!("chunk raw sizes sum {} != {}", out_off, raw_len);
    }

    #[cfg(feature = "parallel")]
    let run_parallel = parallel && jobs.len() > 1;
    #[cfg(not(feature = "parallel"))]
    let run_parallel = {
        let _ = parallel;
        false
    };

    if !run_parallel {
        for (o_off, r_sz, i_off, c_sz) in jobs {
            decompress_chunk_to_slice(
                &compressed[i_off..i_off + c_sz],
                &mut out[o_off..o_off + r_sz],
                has_slot,
                schema.as_ref(),
                &mut slab,
                &mut dec,
                prof.as_deref_mut(),
            )?;
        }
    } else {
        #[cfg(feature = "parallel")]
        {
            let out_ptr = out.as_mut_ptr() as usize;
            let schema_ref = schema.as_ref();
            jobs.par_iter().try_for_each_init(
                || -> Result<(Vec<u8>, zstd::bulk::Decompressor<'static>)> {
                    let mut d = zstd::bulk::Decompressor::new()?;
                    d.window_log_max(31)?;
                    Ok((Vec::with_capacity(4 * 1024 * 1024), d))
                },
                |state_res, &(o_off, r_sz, i_off, c_sz)| -> Result<()> {
                    let (local_slab, d) = match state_res {
                        Ok(s) => s,
                        Err(e) => bail!("zstd init err: {}", e),
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(o_off), r_sz)
                    };
                    decompress_chunk_to_slice(
                        &compressed[i_off..i_off + c_sz],
                        dst,
                        has_slot,
                        schema_ref,
                        local_slab,
                        d,
                        None,
                    )
                },
            )?;
        }
    }

    Ok(raw_len)
}

pub fn decompress_demo(compressed: &[u8], parallel: bool) -> Result<Vec<u8>> {
    let n = raw_len(compressed)?;
    let mut out = vec![0u8; n];
    decompress_demo_into(compressed, &mut out, parallel)?;
    Ok(out)
}
