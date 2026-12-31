//! How loud a longer video's new part should be. ComfyUI has no node that
//! measures sound, so its workflow saves two short previews, and the swap
//! reads them. They are FLAC files, the only lossless kind ComfyUI saves.

/// The previews are this much quieter than the sound itself, because the
/// model's sound can go over full scale, where a file would cut it off.
const PREVIEW_DB: f64 = -12.0;

/// The most that the new part is turned down or up. It may be told to be
/// louder or quieter than the old one, and that has to stay audible.
const DOWN_DB: f64 = -12.0;
const UP_DB: f64 = 6.0;

/// What counts as no sound at all.
const SILENCE_DB: f64 = -75.0;

/// Peaks stay this far under full scale: AAC overshoots a little.
const PEAK_DB: f64 = -1.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Level {
    /// The average (RMS) in dB, where 0 is full scale.
    average: f64,
    peak: f64,
}

/// How many dB to turn the new part up: as loud as the end of the old one,
/// within limits, and never over full scale.
pub(crate) fn volume(old: Level, new: Level) -> i64 {
    let wanted = if old.average < SILENCE_DB || new.average < SILENCE_DB {
        0.0
    } else {
        (old.average - new.average).round().clamp(DOWN_DB, UP_DB)
    };
    let room = (PEAK_DB - (new.peak - PREVIEW_DB)).floor();
    wanted.min(room) as i64
}

/// The level of a FLAC file, over all its channels.
pub(crate) fn level(flac: &[u8]) -> Result<Level, String> {
    let (mut square, mut peak, mut count) = (0f64, 0f64, 0u64);
    let scale = decode(flac, |samples| {
        for &sample in samples {
            let sample = sample as f64;
            square += sample * sample;
            peak = peak.max(sample.abs());
            count += 1;
        }
    })?;
    if count == 0 {
        return Err("no sound in it".into());
    }
    let db = |x: f64| 20.0 * (x / scale).max(1e-9).log10();
    Ok(Level {
        average: db((square / count as f64).sqrt()),
        peak: db(peak),
    })
}

/// Hand every block of every channel to `each`, and return full scale.
fn decode(data: &[u8], mut each: impl FnMut(&[i64])) -> Result<f64, String> {
    if !data.starts_with(b"fLaC") {
        return Err("not a FLAC file".into());
    }
    let mut at = 4;
    let mut depth = 0;
    loop {
        let head = data.get(at..at + 4).ok_or(CUT_SHORT)?;
        let size = u32::from_be_bytes([0, head[1], head[2], head[3]]) as usize;
        let body = data.get(at + 4..at + 4 + size).ok_or(CUT_SHORT)?;
        if head[0] & 0x7f == 0 {
            let packed = body.get(12..14).ok_or(CUT_SHORT)?;
            depth = (((u32::from(packed[0]) & 1) << 4) | (u32::from(packed[1]) >> 4)) + 1;
        }
        at += 4 + size;
        if head[0] & 0x80 != 0 {
            break;
        }
    }
    if !(4..=24).contains(&depth) {
        return Err(format!("{depth}-bit sound"));
    }
    let mut bits = Bits { data, at: at * 8 };
    while bits.at / 8 < data.len() {
        for channel in frame(&mut bits, depth)? {
            each(&channel);
        }
    }
    Ok(f64::from(1u32 << (depth - 1)))
}

const CUT_SHORT: &str = "it ends too early";

/// One frame: a block of samples for each channel.
fn frame(bits: &mut Bits, depth: u32) -> Result<Vec<Vec<i64>>, String> {
    if bits.take(15)? != 0x7ffc {
        return Err("a frame is not where it should be".into());
    }
    bits.take(1)?;
    let (size, rate) = (bits.take(4)?, bits.take(4)?);
    let layout = bits.take(4)?;
    // Depth again, and a reserved bit.
    bits.take(4)?;
    // The frame's number, in as many bytes as its first one says.
    let first = bits.take(8)? as u8;
    for _ in 1..first.leading_ones() {
        bits.take(8)?;
    }
    let size = match size {
        1 => 192,
        2..=5 => 576 << (size - 2),
        6 => bits.take(8)? + 1,
        7 => bits.take(16)? + 1,
        8..=15 => 256 << (size - 8),
        _ => return Err("a frame without a size".into()),
    } as usize;
    match rate {
        12 => bits.take(8)?,
        13 | 14 => bits.take(16)?,
        _ => 0,
    };
    // Checksums are left alone: ComfyUI has just written the file here.
    bits.take(8)?;
    let mut channels = Vec::new();
    match layout {
        0..=7 => {
            for _ in 0..=layout {
                channels.push(subframe(bits, size, depth)?);
            }
        }
        // Left and side, side and right, or middle and side. A difference
        // takes one bit more.
        8..=10 => {
            let mut a = subframe(bits, size, depth + u32::from(layout == 9))?;
            let mut b = subframe(bits, size, depth + u32::from(layout != 9))?;
            for (a, b) in a.iter_mut().zip(&mut b) {
                (*a, *b) = match layout {
                    8 => (*a, *a - *b),
                    9 => (*a + *b, *b),
                    _ => {
                        let middle = (*a << 1) | (*b & 1);
                        ((middle + *b) >> 1, (middle - *b) >> 1)
                    }
                };
            }
            channels.extend([a, b]);
        }
        _ => return Err("an unknown channel layout".into()),
    }
    bits.at = bits.at.div_ceil(8) * 8;
    bits.take(16)?;
    Ok(channels)
}

fn subframe(bits: &mut Bits, size: usize, depth: u32) -> Result<Vec<i64>, String> {
    let head = bits.take(8)?;
    let kind = (head >> 1) & 0x3f;
    let wasted = if head & 1 == 1 { bits.zeros()? + 1 } else { 0 };
    let depth = depth
        .checked_sub(wasted)
        .filter(|depth| *depth > 0)
        .ok_or("a channel without bits")?;
    let mut out = Vec::with_capacity(size);
    match kind {
        0 => out.resize(size, bits.signed(depth)?),
        1 => {
            for _ in 0..size {
                out.push(bits.signed(depth)?);
            }
        }
        8..=12 => {
            let factors: &[i64] =
                [&[][..], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]][kind as usize - 8];
            predicted(bits, &mut out, size, depth, factors.len(), |_| {
                Ok((factors.to_vec(), 0))
            })?;
        }
        32..=63 => {
            let order = kind as usize - 31;
            predicted(bits, &mut out, size, depth, order, |bits| {
                let precision = bits.take(4)? as u32 + 1;
                let shift = bits.signed(5)?;
                if precision > 15 || shift < 0 {
                    return Err("an unknown prediction".into());
                }
                let factors = (0..order)
                    .map(|_| bits.signed(precision))
                    .collect::<Result<_, _>>()?;
                Ok((factors, shift as u32))
            })?;
        }
        _ => return Err("an unknown kind of block".into()),
    }
    for sample in &mut out {
        *sample <<= wasted;
    }
    Ok(out)
}

/// Samples that are stored as the difference from what the ones before them
/// make likely. `factors` reads how, once the first samples are read.
fn predicted(
    bits: &mut Bits,
    out: &mut Vec<i64>,
    size: usize,
    depth: u32,
    order: usize,
    factors: impl FnOnce(&mut Bits) -> Result<(Vec<i64>, u32), String>,
) -> Result<(), String> {
    if order > size {
        return Err("a block shorter than its start".into());
    }
    for _ in 0..order {
        out.push(bits.signed(depth)?);
    }
    let (factors, shift) = factors(bits)?;
    let width = match bits.take(2)? {
        0 => 4,
        1 => 5,
        _ => return Err("an unknown way to store a block".into()),
    };
    let parts = 1usize << bits.take(4)?;
    for part in 0..parts {
        let end = size / parts * (part + 1);
        let rice = bits.take(width)? as u32;
        let raw = if rice == (1 << width) - 1 {
            Some(bits.take(5)? as u32)
        } else {
            None
        };
        while out.len() < end {
            let rest = match raw {
                Some(0) => 0,
                Some(raw) => bits.signed(raw)?,
                None => {
                    let folded = (u64::from(bits.zeros()?) << rice) | bits.take(rice)?;
                    (folded >> 1) as i64 ^ -((folded & 1) as i64)
                }
            };
            let likely: i64 = factors
                .iter()
                .zip(out.iter().rev())
                .map(|(factor, sample)| factor * sample)
                .sum();
            out.push((likely >> shift) + rest);
        }
    }
    if out.len() != size {
        return Err("a block of the wrong size".into());
    }
    Ok(())
}

struct Bits<'a> {
    data: &'a [u8],
    /// In bits.
    at: usize,
}

impl Bits<'_> {
    /// Up to 32 bits.
    fn take(&mut self, count: u32) -> Result<u64, String> {
        let mut out = 0;
        let mut left = count;
        while left > 0 {
            let byte = *self.data.get(self.at / 8).ok_or(CUT_SHORT)?;
            let here = 8 - (self.at % 8) as u32;
            let now = here.min(left);
            let part = (u64::from(byte) >> (here - now)) & ((1 << now) - 1);
            out = (out << now) | part;
            self.at += now as usize;
            left -= now;
        }
        Ok(out)
    }

    fn signed(&mut self, count: u32) -> Result<i64, String> {
        let unused = 64 - count;
        Ok(((self.take(count)? << unused) as i64) >> unused)
    }

    /// Counts zeros up to the next one, and takes that one too.
    fn zeros(&mut self) -> Result<u32, String> {
        let mut count = 0;
        while self.take(1)? == 0 {
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(average: f64, peak: f64) -> Level {
        Level {
            average: average + PREVIEW_DB,
            peak: peak + PREVIEW_DB,
        }
    }

    #[test]
    fn the_new_part_gets_as_loud_as_the_old_one() {
        // The voice of the test on Dec 31: 12 dB too loud and over full scale.
        assert_eq!(volume(at(-19.1, -4.0), at(-6.7, 6.0)), -12);
        // The fox: quieter than before, with room above.
        assert_eq!(volume(at(-49.7, -31.0), at(-55.8, -34.0)), 6);
        assert_eq!(volume(at(-48.0, -31.0), at(-50.4, -33.0)), 2);
        assert_eq!(volume(at(-20.0, -4.0), at(-20.3, -4.0)), 0);
    }

    #[test]
    fn a_change_that_was_asked_for_stays_audible() {
        // An explosion after a quiet scene, and silence after a loud one.
        assert_eq!(volume(at(-50.0, -30.0), at(-20.0, -14.0)), -12);
        assert_eq!(volume(at(-15.0, -1.0), at(-60.0, -40.0)), 6);
    }

    #[test]
    fn nothing_goes_over_full_scale() {
        // The forge: the old part does, the new one would.
        assert_eq!(volume(at(-14.4, 3.4), at(-14.4, 3.7)), -5);
        assert_eq!(volume(at(-10.0, -1.0), at(-16.0, -3.0)), 2);
        // Nothing to compare with, but still too loud.
        assert_eq!(volume(at(-90.0, -80.0), at(-12.0, 2.0)), -3);
    }

    #[test]
    fn silence_is_not_turned_up() {
        assert_eq!(volume(at(-20.0, -4.0), at(-90.0, -85.0)), 0);
        assert_eq!(volume(at(-90.0, -85.0), at(-20.0, -4.0)), 0);
    }

    /// One mono 16-bit frame of four samples, written by hand.
    fn small(subframe: &[u8]) -> Vec<u8> {
        let mut flac = b"fLaC\x80\x00\x00\x22".to_vec();
        let mut info = [0u8; 34];
        // 44100 Hz, one channel, 16 bits.
        info[10..14].copy_from_slice(&[0x0a, 0xc4, 0x40, 0xf0]);
        flac.extend(info);
        // Size from the next byte (4 samples), first frame, no checksum.
        flac.extend([0xff, 0xf8, 0x60, 0x08, 0x00, 0x03, 0x00]);
        flac.extend(subframe);
        flac.extend([0, 0]);
        flac
    }

    fn samples(flac: &[u8]) -> Vec<i64> {
        let mut out = Vec::new();
        assert_eq!(decode(flac, |s| out.extend_from_slice(s)), Ok(32768.0));
        out
    }

    #[test]
    fn blocks_are_read_as_they_were_written() {
        assert_eq!(samples(&small(&[0x00, 0xc0, 0x00])), [-16384; 4]);
        let raw = [0x02, 0x00, 0x01, 0xff, 0xff, 0x7f, 0xff, 0x80, 0x00];
        assert_eq!(samples(&small(&raw)), [1, -1, 32767, -32768]);
        // Starts at 100, then +1, -1, +2: folded 2, 1, 4 with one plain bit.
        // 00 0000 0001 | 01 0 | 1 1 | 001 0
        let steps = [0x12, 0x00, 0x64, 0x00, 0b0101_0110, 0b0100_0000];
        assert_eq!(samples(&small(&steps)), [100, 101, 100, 102]);
    }

    #[test]
    fn a_level_is_in_db_below_full_scale() {
        let half = level(&small(&[0x00, 0xc0, 0x00])).unwrap();
        assert!((half.average + 6.02).abs() < 0.01, "{half:?}");
        assert!((half.peak + 6.02).abs() < 0.01, "{half:?}");
    }

    #[test]
    fn what_is_no_whole_flac_file_is_an_error() {
        assert!(level(b"RIFF").is_err());
        let whole = small(&[0x00, 0xc0, 0x00]);
        for end in 0..whole.len() {
            assert!(level(&whole[..end]).is_err(), "{end}");
        }
    }

    /// `FLAC_FILE=x.flac cargo test -- --ignored --nocapture` prints a level.
    #[test]
    #[ignore = "reads the file named by FLAC_FILE"]
    fn print_the_level_of_a_file() {
        let path = std::env::var("FLAC_FILE").expect("FLAC_FILE");
        println!("{:?}", level(&std::fs::read(path).unwrap()));
    }
}
