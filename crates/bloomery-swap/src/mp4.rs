//! What a swap has to know about an MP4 before it stops the engine to work on
//! it. Only the index is read, never the picture or sound data.

use std::io::{Read, Seek, SeekFrom};

/// An index larger than this belongs to hours of video, or to no video.
const INDEX_LIMIT: u64 = 64 << 20;

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Mp4 {
    /// Pictures in the video track.
    pub(crate) frames: u64,
    pub(crate) has_sound: bool,
    /// Stored on its side and turned by the player, as phones do.
    pub(crate) turned: bool,
}

/// The first video track, and whether there is sound. `Err` says why the file
/// can't be used.
pub(crate) fn read(file: &mut (impl Read + Seek)) -> Result<Mp4, String> {
    let index = read_index(file)?;
    let mut mp4 = Mp4::default();
    for (_, track) in boxes(&index).filter(|(kind, _)| kind == b"trak") {
        let Some(media) = child(track, b"mdia") else {
            continue;
        };
        match child(media, b"hdlr").and_then(|b| b.get(8..12)) {
            Some(b"soun") => mp4.has_sound = true,
            Some(b"vide") if mp4.frames == 0 => {
                mp4.frames = child(media, b"minf")
                    .and_then(|b| child(b, b"stbl"))
                    .and_then(|b| child(b, b"stts"))
                    .map_or(0, count_samples);
                mp4.turned = child(track, b"tkhd").is_some_and(is_turned);
            }
            _ => {}
        }
    }
    if mp4.frames == 0 {
        return Err("no video in it".into());
    }
    Ok(mp4)
}

/// The body of the `moov` box, which may come before or after the media data.
fn read_index(file: &mut (impl Read + Seek)) -> Result<Vec<u8>, String> {
    let mut start = 0u64;
    loop {
        let mut head = [0u8; 16];
        file.seek(SeekFrom::Start(start))
            .map_err(|e| e.to_string())?;
        if file.read_exact(&mut head[..8]).is_err() {
            return Err(if start == 0 {
                "not an MP4 file".into()
            } else {
                "an MP4 without its index, so it is not finished".into()
            });
        }
        let kind = [head[4], head[5], head[6], head[7]];
        if start == 0 && &kind != b"ftyp" {
            return Err("not an MP4 file".into());
        }
        let (header, size) = match u64::from(be32(&head, 0).unwrap_or(0)) {
            1 => {
                file.read_exact(&mut head[8..]).map_err(|e| e.to_string())?;
                (16, be64(&head, 8).unwrap_or(0))
            }
            size => (8, size),
        };
        // 0 means "to the end of the file", so nothing comes after it.
        if &kind == b"moov" {
            let mut index = Vec::new();
            let length = if size == 0 { u64::MAX } else { size }.saturating_sub(header);
            file.take(length.min(INDEX_LIMIT + 1))
                .read_to_end(&mut index)
                .map_err(|e| e.to_string())?;
            if index.len() as u64 > INDEX_LIMIT {
                return Err("its index is too large".into());
            }
            return Ok(index);
        }
        start = match start.checked_add(size) {
            Some(next) if size >= header => next,
            _ => return Err("an MP4 without its index, so it is not finished".into()),
        };
    }
}

/// The boxes in `data`, up to the first one that does not fit.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = be32(data, 0)? as usize;
        let kind = data.get(4..8)?.try_into().ok()?;
        let body = data.get(8..size)?;
        data = &data[size..];
        Some((kind, body))
    })
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data).find(|(k, _)| k == kind).map(|(_, body)| body)
}

/// `stts` lists runs of samples: how many, and how long each lasts.
fn count_samples(stts: &[u8]) -> u64 {
    stts.get(8..)
        .unwrap_or_default()
        .chunks_exact(8)
        .filter_map(|run| be32(run, 0))
        .map(u64::from)
        .sum()
}

/// Whether the matrix in `tkhd` does more than scale.
fn is_turned(tkhd: &[u8]) -> bool {
    let matrix = if tkhd.first() == Some(&1) { 52 } else { 40 };
    match (be32(tkhd, matrix), be32(tkhd, matrix + 4)) {
        (Some(a), Some(b)) => a as i32 <= 0 || b != 0,
        _ => false,
    }
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn be64(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(data.get(at..at + 8)?.try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn boxed(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    fn track(handler: &[u8; 4], runs: &[u32], matrix: [i32; 2]) -> Vec<u8> {
        let mut tkhd = vec![0; 40];
        for v in matrix {
            tkhd.extend_from_slice(&v.to_be_bytes());
        }
        let mut hdlr = vec![0; 8];
        hdlr.extend_from_slice(handler);
        let mut stts = vec![0; 4];
        stts.extend_from_slice(&(runs.len() as u32).to_be_bytes());
        for run in runs {
            stts.extend_from_slice(&run.to_be_bytes());
            stts.extend_from_slice(&512u32.to_be_bytes());
        }
        let stbl = boxed(b"stbl", &boxed(b"stts", &stts));
        let media = [boxed(b"hdlr", &hdlr), boxed(b"minf", &stbl)].concat();
        boxed(
            b"trak",
            &[boxed(b"tkhd", &tkhd), boxed(b"mdia", &media)].concat(),
        )
    }

    fn file(parts: &[Vec<u8>]) -> Cursor<Vec<u8>> {
        Cursor::new([&[boxed(b"ftyp", b"isom")], parts].concat().concat())
    }

    const UPRIGHT: [i32; 2] = [0x10000, 0];

    #[test]
    fn frames_and_sound_wherever_the_index_is() {
        let moov = boxed(
            b"moov",
            &[
                track(b"soun", &[236], UPRIGHT),
                track(b"vide", &[120, 1], UPRIGHT),
            ]
            .concat(),
        );
        let data = boxed(b"mdat", &[7; 50]);
        let want = Mp4 {
            frames: 121,
            has_sound: true,
            turned: false,
        };
        assert_eq!(
            read(&mut file(&[moov.clone(), data.clone()])).unwrap(),
            want
        );
        assert_eq!(read(&mut file(&[data, moov.clone()])).unwrap(), want);

        // A media box with a 64-bit size.
        let mut large = 1u32.to_be_bytes().to_vec();
        large.extend_from_slice(b"mdat");
        large.extend_from_slice(&20u64.to_be_bytes());
        large.extend_from_slice(&[7; 4]);
        assert_eq!(read(&mut file(&[large, moov])).unwrap(), want);
    }

    #[test]
    fn silent_and_turned_videos_are_told_apart() {
        let moov = boxed(b"moov", &track(b"vide", &[60], [0, 0x10000]));
        let mp4 = read(&mut file(&[moov])).unwrap();
        assert!(mp4.turned && !mp4.has_sound);
        let upside_down = boxed(b"moov", &track(b"vide", &[60], [-0x10000, 0]));
        assert!(read(&mut file(&[upside_down])).unwrap().turned);
    }

    #[test]
    fn broken_files_are_errors_and_never_panics() {
        let fails = |bytes: Vec<u8>, why: &str| {
            let err = read(&mut Cursor::new(bytes)).unwrap_err();
            assert!(err.contains(why), "{err}");
        };
        fails(Vec::new(), "not an MP4");
        fails(b"\x89PNG\r\n\x1a\n and more".to_vec(), "not an MP4");
        fails(
            file(&[boxed(b"mdat", &[7; 50])]).into_inner(),
            "not finished",
        );
        fails(
            file(&[vec![0, 0, 0, 3, b'f', b'r', b'e', b'e']]).into_inner(),
            "not finished",
        );
        let sound = boxed(b"moov", &track(b"soun", &[9], UPRIGHT));
        fails(file(&[sound]).into_inner(), "no video");

        let whole = file(&[boxed(b"moov", &track(b"vide", &[60], UPRIGHT))]).into_inner();
        for end in 0..whole.len() {
            let _ = read(&mut Cursor::new(&whole[..end]));
        }
    }
}
