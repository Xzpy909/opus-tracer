//! Packet framing (section 3 and appendix B of RFC 6716).

use crate::Error;

/// Coding layers used by a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Linear prediction only, for speech.
    Silk,
    /// SILK below 8 kHz and CELT above.
    Hybrid,
    /// MDCT only, for music and low delay.
    Celt,
}

/// Audio bandwidth of a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Bandwidth {
    /// 4 kHz.
    Narrow,
    /// 6 kHz.
    Medium,
    /// 8 kHz.
    Wide,
    /// 12 kHz.
    SuperWide,
    /// 20 kHz.
    Full,
}

/// Longest compressed frame.
const MAX_FRAME_BYTES: usize = 1275;
/// Longest packet, in 2.5 ms units: 120 ms.
const MAX_UNITS: usize = 48;

/// A parsed packet, borrowing its frames from the input.
#[derive(Debug, Clone)]
pub struct Packet<'a> {
    toc: u8,
    /// Starts of the frames within `data`, plus the end of the last one.
    bounds: [u32; MAX_UNITS + 1],
    count: usize,
    data: &'a [u8],
}

/// Consumes a one or two byte frame length.
fn read_len(data: &mut &[u8]) -> Result<usize, Error> {
    match **data {
        [a, ref rest @ ..] if a < 252 => {
            *data = rest;
            Ok(a as usize)
        }
        [a, b, ref rest @ ..] => {
            *data = rest;
            Ok(4 * b as usize + a as usize)
        }
        _ => Err(Error::InvalidPacket),
    }
}

impl<'a> Packet<'a> {
    /// Parses a complete packet.
    pub fn parse(data: &'a [u8]) -> Result<Self, Error> {
        Self::parse_framed(data, false).map(|(p, _)| p)
    }

    /// Parses a self-delimited packet, also returning the data after it.
    pub fn parse_self_delimited(data: &'a [u8]) -> Result<(Self, &'a [u8]), Error> {
        Self::parse_framed(data, true)
    }

    fn parse_framed(data: &'a [u8], self_delimited: bool) -> Result<(Self, &'a [u8]), Error> {
        let (&toc, mut rest) = data.split_first().ok_or(Error::InvalidPacket)?;
        let mut packet = Packet {
            toc,
            bounds: [0; MAX_UNITS + 1],
            count: 1,
            data,
        };
        let mut lens = [0usize; MAX_UNITS];
        let mut padding = 0usize;
        let mut vbr = false;
        match toc & 3 {
            0 => {}
            1 => packet.count = 2,
            2 => {
                packet.count = 2;
                vbr = true;
            }
            _ => {
                let (&flags, tail) = rest.split_first().ok_or(Error::InvalidPacket)?;
                rest = tail;
                packet.count = (flags & 63) as usize;
                vbr = flags & 0x80 != 0;
                if packet.count == 0 || packet.count * packet.frame_units() > MAX_UNITS {
                    return Err(Error::InvalidPacket);
                }
                if flags & 0x40 != 0 {
                    loop {
                        let (&p, tail) = rest.split_first().ok_or(Error::InvalidPacket)?;
                        rest = tail;
                        padding += p.min(254) as usize;
                        if p != 255 {
                            break;
                        }
                    }
                }
            }
        }
        let count = packet.count;
        if vbr {
            for len in &mut lens[..count - 1] {
                *len = read_len(&mut rest)?;
            }
        }
        if self_delimited {
            let last = read_len(&mut rest)?;
            if vbr {
                lens[count - 1] = last;
            } else {
                lens[..count].fill(last);
            }
        }
        let avail = rest
            .len()
            .checked_sub(padding)
            .ok_or(Error::InvalidPacket)?;
        if !self_delimited {
            if vbr {
                let coded: usize = lens[..count - 1].iter().sum();
                lens[count - 1] = avail.checked_sub(coded).ok_or(Error::InvalidPacket)?;
            } else if avail % count == 0 {
                lens[..count].fill(avail / count);
            } else {
                return Err(Error::InvalidPacket);
            }
        }
        let total: usize = lens[..count].iter().sum();
        if total > avail || lens[..count].iter().any(|&l| l > MAX_FRAME_BYTES) {
            return Err(Error::InvalidPacket);
        }

        // Positions fit in 32 bits: a packet that long would be padding, and
        // is rejected here.
        let start = data.len() - rest.len();
        let mut at = u32::try_from(start + total).map_err(|_| Error::InvalidPacket)? - total as u32;
        packet.bounds[0] = at;
        for (b, len) in packet.bounds[1..].iter_mut().zip(&lens[..count]) {
            at += *len as u32;
            *b = at;
        }
        Ok((packet, &rest[total + padding..]))
    }

    /// Coding layers in use.
    pub fn mode(&self) -> Mode {
        match self.toc >> 3 {
            0..=11 => Mode::Silk,
            12..=15 => Mode::Hybrid,
            _ => Mode::Celt,
        }
    }

    /// Audio bandwidth.
    pub fn bandwidth(&self) -> Bandwidth {
        use Bandwidth::*;
        let config = (self.toc >> 3) as usize;
        match config {
            0..=11 => [Narrow, Medium, Wide][config / 4],
            12..=15 => [SuperWide, Full][(config - 12) / 2],
            _ => [Narrow, Wide, SuperWide, Full][(config - 16) / 4],
        }
    }

    /// Number of coded channels, 1 or 2.
    pub fn channels(&self) -> usize {
        1 + (self.toc >> 2 & 1) as usize
    }

    /// Duration of one frame in units of 2.5 ms.
    pub(crate) fn frame_units(&self) -> usize {
        let config = (self.toc >> 3) as usize;
        match config {
            0..=11 => [4, 8, 16, 24][config % 4],
            12..=15 => [4, 8][config % 2],
            _ => 1 << (config % 4),
        }
    }

    /// Number of samples per channel once decoded at `sample_rate`.
    pub fn samples(&self, sample_rate: u32) -> usize {
        self.count * self.frame_units() * sample_rate as usize / 400
    }

    /// Number of frames in the packet.
    pub fn frame_count(&self) -> usize {
        self.count
    }

    /// The compressed frames. An empty frame stands for lost audio.
    pub fn frames(&self) -> impl Iterator<Item = &'a [u8]> + '_ {
        self.bounds[..=self.count]
            .windows(2)
            .map(|w| &self.data[w[0] as usize..w[1] as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lens(data: &[u8]) -> Option<Vec<usize>> {
        let p = Packet::parse(data).ok()?;
        Some(p.frames().map(<[u8]>::len).collect())
    }

    #[test]
    fn frame_packings() {
        assert_eq!(lens(&[]), None);
        assert_eq!(lens(&[0]), Some(vec![0]));
        assert_eq!(lens(&[0, 1, 2]), Some(vec![2]));
        assert_eq!(lens(&[1, 1, 2]), Some(vec![1, 1]));
        assert_eq!(lens(&[1, 1, 2, 3]), None);
        assert_eq!(lens(&[2, 1, 2, 3]), Some(vec![1, 1]));
        assert_eq!(lens(&[2, 3, 2, 3]), None);
        assert_eq!(lens(&[2, 252]), None);
        // CBR, then CBR with padding, then VBR.
        assert_eq!(lens(&[3, 3, 1, 2, 3]), Some(vec![1, 1, 1]));
        assert_eq!(lens(&[3, 0x43, 2, 1, 2, 3, 0, 0]), Some(vec![1, 1, 1]));
        assert_eq!(lens(&[3, 0x83, 1, 0, 1, 2, 3]), Some(vec![1, 0, 2]));
        assert_eq!(lens(&[3, 0]), None);
        assert_eq!(lens(&[3, 0x41, 255]), None);
        // 13 frames of 10 ms exceed 120 ms.
        assert_eq!(lens(&[3, 13]), None);
        assert_eq!(lens(&vec![0; 1276]), Some(vec![1275]));
        assert_eq!(lens(&vec![0; 1277]), None);
    }

    #[test]
    fn self_delimited_packets_leave_the_rest() {
        let (p, rest) = Packet::parse_self_delimited(&[0, 2, 7, 8, 9]).unwrap();
        assert_eq!(p.frames().collect::<Vec<_>>(), [&[7, 8]]);
        assert_eq!(rest, [9]);
        let (p, rest) = Packet::parse_self_delimited(&[1, 1, 7, 8, 9]).unwrap();
        assert_eq!(p.frames().collect::<Vec<_>>(), [&[7], &[8]]);
        assert_eq!(rest, [9]);
        assert!(Packet::parse_self_delimited(&[1, 2, 7, 8, 9]).is_err());
    }

    #[test]
    fn toc_fields() {
        let p = Packet::parse(&[0xfc]).unwrap();
        assert_eq!((p.mode(), p.bandwidth()), (Mode::Celt, Bandwidth::Full));
        assert_eq!((p.channels(), p.samples(48000)), (2, 960));
        let p = Packet::parse(&[0x18]).unwrap();
        assert_eq!((p.mode(), p.bandwidth()), (Mode::Silk, Bandwidth::Narrow));
        assert_eq!((p.channels(), p.samples(8000)), (1, 480));
        let p = Packet::parse(&[0x70]).unwrap();
        assert_eq!((p.mode(), p.bandwidth()), (Mode::Hybrid, Bandwidth::Full));
    }
}
