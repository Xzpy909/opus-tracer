//! Ogg pages and the packets on them (RFC 3533).

use crate::Error;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};

const HEADER: usize = 27;
/// Largest page: header, segment table and 255 full segments.
const MAX_PAGE: usize = HEADER + 255 + 255 * 255;

const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut r = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            r = (r << 1) ^ if r >> 31 != 0 { 0x04c1_1db7 } else { 0 };
            bit += 1;
        }
        table[i] = r;
        i += 1;
    }
    table
};

/// Checksum of a page. The checksum field itself counts as zero.
fn crc(page: &[u8]) -> u32 {
    page.iter().enumerate().fold(0, |crc, (i, &b)| {
        let b = if (22..26).contains(&i) { 0 } else { b };
        (crc << 8) ^ CRC_TABLE[((crc >> 24) as u8 ^ b) as usize]
    })
}

/// Multiplies two polynomials modulo that of the checksum.
fn crc_mul(a: u32, mut b: u32) -> u32 {
    let mut product = 0;
    for bit in 0..32 {
        if a >> bit & 1 != 0 {
            product ^= b;
        }
        b = (b << 1) ^ if b >> 31 != 0 { 0x04c1_1db7 } else { 0 };
    }
    product
}

/// The checksum `crc` after `n` more zero bytes.
fn crc_zeros(mut crc: u32, mut n: usize) -> u32 {
    let mut power = 1 << 8;
    while n > 0 {
        if n & 1 != 0 {
            crc = crc_mul(crc, power);
        }
        power = crc_mul(power, power);
        n >>= 1;
    }
    crc
}

pub struct Page {
    /// Position of the first byte, counted from where reading began.
    pub offset: u64,
    pub continued: bool,
    pub first: bool,
    pub last: bool,
    /// Position of the end of the last packet completed here, if any.
    pub granule: Option<u64>,
    pub serial: u32,
    pub sequence: u32,
    lacing: Vec<u8>,
    body: Vec<u8>,
}

impl Page {
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    pub fn end(&self) -> u64 {
        self.offset + (HEADER + self.lacing.len() + self.body.len()) as u64
    }
}

const CONTINUED: u8 = 1;
const FIRST: u8 = 2;
const LAST: u8 = 4;

/// Gathers packets into pages.
pub struct PageWriter<W> {
    out: W,
    serial: u32,
    sequence: u32,
    lacing: Vec<u8>,
    body: Vec<u8>,
    /// Position of the end of the last packet completed on this page.
    granule: Option<u64>,
    continued: bool,
}

impl<W: Write> PageWriter<W> {
    pub fn new(out: W, serial: u32) -> Self {
        PageWriter {
            out,
            serial,
            sequence: 0,
            lacing: Vec::new(),
            body: Vec::new(),
            granule: None,
            continued: false,
        }
    }

    /// Number of segments and bytes waiting.
    pub fn pending(&self) -> (usize, usize) {
        (self.lacing.len(), self.body.len())
    }

    /// Adds a packet that ends at position `granule`.
    pub fn push(&mut self, packet: &[u8], granule: u64) -> Result<(), Error> {
        let mut rest = packet;
        loop {
            if self.lacing.len() == 255 {
                let unfinished = rest.len() < packet.len();
                self.flush(false)?;
                self.continued = unfinished;
            }
            let (segment, tail) = rest.split_at(rest.len().min(255));
            self.lacing.push(segment.len() as u8);
            self.body.extend_from_slice(segment);
            rest = tail;
            if segment.len() < 255 {
                self.granule = Some(granule);
                return Ok(());
            }
        }
    }

    /// Writes out the page.
    pub fn flush(&mut self, last: bool) -> Result<(), Error> {
        let mut flags = if self.continued { CONTINUED } else { 0 };
        if self.sequence == 0 {
            flags |= FIRST;
        }
        if last {
            flags |= LAST;
        }
        let mut page = Vec::with_capacity(HEADER + self.lacing.len() + self.body.len());
        page.extend_from_slice(b"OggS\0");
        page.push(flags);
        page.extend_from_slice(&self.granule.unwrap_or(u64::MAX).to_le_bytes());
        page.extend_from_slice(&self.serial.to_le_bytes());
        page.extend_from_slice(&self.sequence.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(self.lacing.len() as u8);
        page.append(&mut self.lacing);
        page.append(&mut self.body);
        let crc = crc(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        self.out.write_all(&page)?;
        self.sequence = self.sequence.wrapping_add(1);
        self.granule = None;
        self.continued = false;
        Ok(())
    }

    pub fn into_inner(mut self) -> Result<W, Error> {
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Finds pages in a byte stream, skipping damaged data.
pub struct PageReader<R> {
    src: R,
    buf: Vec<u8>,
    /// Checksums of the starts of `buf`, as far as needed: entry `i` covers
    /// `i` bytes. They give the checksum of any part of `buf`, so that false
    /// page starts close together do not each cost a pass over a whole page.
    sums: Vec<u32>,
    /// Start of the unread part of `buf`.
    at: usize,
    /// Offset of `buf[at]`.
    offset: u64,
    /// Position of offset 0 in `src`, once known.
    base: Option<u64>,
}

impl<R: Read> PageReader<R> {
    pub fn new(src: R) -> Self {
        PageReader {
            src,
            buf: Vec::new(),
            sums: vec![0],
            at: 0,
            offset: 0,
            base: None,
        }
    }

    pub fn into_inner(self) -> R {
        self.src
    }

    /// Makes `n` bytes available; false at the end of the stream.
    fn fill(&mut self, n: usize) -> Result<bool, Error> {
        if self.buf.len() - self.at >= n {
            return Ok(true);
        }
        self.buf.drain(..self.at);
        if self.at < self.sums.len() {
            self.sums.drain(..self.at);
        } else {
            self.restart_sums();
        }
        self.at = 0;
        let mut len = self.buf.len();
        self.buf.resize(len.max(n) + 4096, 0);
        while len < n {
            match self.src.read(&mut self.buf[len..]) {
                Ok(0) => break,
                Ok(k) => len += k,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => {
                    self.buf.truncate(len);
                    return Err(e.into());
                }
            }
        }
        self.buf.truncate(len);
        Ok(len >= n)
    }

    fn restart_sums(&mut self) {
        self.sums.clear();
        self.sums.push(0);
    }

    /// Checksum of the page of `size` bytes at the current position.
    fn page_crc(&mut self, size: usize) -> u32 {
        let end = self.at + size;
        let mut sum = self.sums[self.sums.len() - 1];
        for &b in self.buf[..end].iter().skip(self.sums.len() - 1) {
            sum = (sum << 8) ^ CRC_TABLE[((sum >> 24) as u8 ^ b) as usize];
            self.sums.push(sum);
        }
        // Take out what comes before the page, and the checksum field.
        let page = &self.buf[self.at..end];
        let field = u32::from_be_bytes([page[22], page[23], page[24], page[25]]);
        self.sums[end] ^ crc_zeros(self.sums[self.at], size) ^ crc_zeros(field, size - 22)
    }

    fn skip(&mut self, n: usize) {
        self.at += n;
        self.offset += n as u64;
    }

    /// Returns the next intact page that starts before `limit`.
    pub fn next_before(&mut self, limit: u64) -> Result<Option<Page>, Error> {
        while self.offset < limit && self.fill(HEADER)? {
            let data = &self.buf[self.at..];
            if !data.starts_with(b"OggS") {
                let rest = &data[1..];
                let skip = rest.iter().position(|&b| b == b'O');
                let skip = 1 + skip.unwrap_or(rest.len());
                self.skip(skip);
                continue;
            }
            if let Some(page) = self.parse()? {
                self.skip((page.end() - page.offset) as usize);
                return Ok(Some(page));
            }
            self.skip(4);
        }
        Ok(None)
    }

    /// Reads the page at the current position if it is valid.
    fn parse(&mut self) -> Result<Option<Page>, Error> {
        let segments = self.buf[self.at + 26] as usize;
        if self.buf[self.at + 4] != 0 || !self.fill(HEADER + segments)? {
            return Ok(None);
        }
        let table = &self.buf[self.at + HEADER..][..segments];
        let size = HEADER + segments + table.iter().map(|&l| l as usize).sum::<usize>();
        debug_assert!(size <= MAX_PAGE);
        if !self.fill(size)? {
            return Ok(None);
        }
        let crc = self.page_crc(size);
        let data = &self.buf[self.at..][..size];
        let u32_at = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        if crc != u32_at(22) {
            return Ok(None);
        }
        let granule = u64::from_le_bytes(data[6..14].try_into().unwrap());
        Ok(Some(Page {
            offset: self.offset,
            continued: data[5] & 1 != 0,
            first: data[5] & 2 != 0,
            last: data[5] & 4 != 0,
            // Negative positions are not valid either.
            granule: (granule <= i64::MAX as u64).then_some(granule),
            serial: u32_at(14),
            sequence: u32_at(18),
            lacing: data[HEADER..HEADER + segments].to_vec(),
            body: data[HEADER + segments..].to_vec(),
        }))
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }
}

impl<R: Read + Seek> PageReader<R> {
    fn base(&mut self) -> Result<u64, Error> {
        if let Some(base) = self.base {
            return Ok(base);
        }
        let read = self.offset + (self.buf.len() - self.at) as u64;
        let base = self.src.stream_position()?.saturating_sub(read);
        self.base = Some(base);
        Ok(base)
    }

    pub fn seek(&mut self, offset: u64) -> Result<(), Error> {
        let base = self.base()?;
        self.src.seek(SeekFrom::Start(base + offset))?;
        self.buf.clear();
        self.restart_sums();
        self.at = 0;
        self.offset = offset;
        Ok(())
    }

    /// Offset of the end of the source.
    pub fn end(&mut self) -> Result<u64, Error> {
        let base = self.base()?;
        let end = self.src.seek(SeekFrom::End(0))?;
        self.seek(self.offset)?;
        Ok(end.saturating_sub(base))
    }
}

/// Joins the segments of one logical stream into packets.
#[derive(Default)]
pub struct Assembler {
    partial: Vec<u8>,
    /// `partial` is the intact start of a packet.
    open: bool,
    sequence: Option<u32>,
}

impl Assembler {
    /// Adds a page, passing every packet that completes on it to `packet`.
    /// Packets with missing pieces and those over `max` bytes are dropped.
    /// Returns whether the page follows the previous one without a gap.
    pub fn push(&mut self, page: &Page, max: usize, mut packet: impl FnMut(Vec<u8>)) -> bool {
        let follows = self
            .sequence
            .is_none_or(|s| s.wrapping_add(1) == page.sequence);
        self.sequence = Some(page.sequence);
        if !page.continued || !follows {
            self.partial.clear();
            self.open = false;
        }
        // The tail of a packet whose start is missing is not usable.
        let mut usable = self.open || !page.continued;
        let mut at = 0;
        for &len in &page.lacing {
            let end = at + len as usize;
            if usable && self.partial.len() + len as usize > max {
                self.partial = Vec::new();
                usable = false;
            }
            if usable {
                self.partial.extend_from_slice(&page.body[at..end]);
            }
            at = end;
            if len < 255 {
                let data = std::mem::take(&mut self.partial);
                if usable {
                    packet(data);
                }
                usable = true;
            }
        }
        self.open = usable && page.lacing.last() == Some(&255);
        follows
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Builds a page out of raw lacing values and body.
    pub fn page(
        flags: u8,
        granule: i64,
        serial: u32,
        seq: u32,
        lacing: &[u8],
        body: &[u8],
    ) -> Vec<u8> {
        let mut p = b"OggS\0".to_vec();
        p.push(flags);
        p.extend(granule.to_le_bytes());
        p.extend(serial.to_le_bytes());
        p.extend(seq.to_le_bytes());
        p.extend([0; 4]);
        p.push(lacing.len() as u8);
        p.extend(lacing);
        p.extend(body);
        let crc = crc(&p);
        p[22..26].copy_from_slice(&crc.to_le_bytes());
        p
    }

    fn packets(data: &[u8], max: usize) -> Vec<Vec<u8>> {
        let mut reader = PageReader::new(data);
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        while let Some(page) = reader.next_before(u64::MAX).unwrap() {
            asm.push(&page, max, |p| out.push(p));
        }
        out
    }

    #[test]
    fn packets_span_pages_and_damage_is_skipped() {
        let long = vec![7u8; 300];
        let mut data = b"junk OggOggS".to_vec();
        data.extend(page(
            0,
            0,
            1,
            0,
            &[2, 255],
            &[&[1, 2][..], &long[..255]].concat(),
        ));
        data.extend(page(1, 0, 1, 1, &[45, 0], &long[255..]));
        assert_eq!(packets(&data, 1000), [vec![1, 2], long.clone(), vec![]]);
        assert_eq!(packets(&data, 100), [vec![1, 2], vec![]]);

        // Losing the first page also loses the packet that continues.
        let at = data.len() - 50;
        let mut bad = data.clone();
        bad[20] ^= 1;
        assert_eq!(packets(&bad, 1000), [Vec::<u8>::new()]);
        assert_eq!(packets(&data[..at], 1000), [vec![1, 2]]);
    }

    #[test]
    fn written_pages_read_back() {
        let sizes = [0, 1, 254, 255, 256, 510, 70_000, 65_025, 3];
        let sent: Vec<Vec<u8>> = sizes.iter().map(|&n| vec![n as u8; n]).collect();
        let mut writer = PageWriter::new(Vec::new(), 9);
        for (i, packet) in sent.iter().enumerate() {
            writer.push(packet, i as u64).unwrap();
        }
        writer.flush(true).unwrap();
        let data = writer.into_inner().unwrap();
        assert_eq!(packets(&data, 100_000), sent);
        let mut reader = PageReader::new(&data[..]);
        let mut pages = Vec::new();
        while let Some(page) = reader.next_before(u64::MAX).unwrap() {
            pages.push((page.first, page.last, page.granule));
        }
        assert_eq!(pages[0], (true, false, Some(5)));
        assert_eq!(pages.last(), Some(&(false, true, Some(8))));
    }

    #[test]
    fn false_page_starts_are_skipped_quickly() {
        // Overlapping headers that each claim a page of some 56 KB.
        let mut fake = [0xff; 27];
        fake[..5].copy_from_slice(b"OggS\0");
        let mut data = fake.repeat(80_000);
        let at = data.len() as u64;
        data.extend(page(0, 7, 1, 0, &[3], &[1, 2, 3]));
        data.extend([0; 70_000]);
        let start = std::time::Instant::now();
        let mut reader = PageReader::new(&data[..]);
        let found = reader.next_before(u64::MAX).unwrap().unwrap();
        assert_eq!((found.offset, found.body()), (at, &[1, 2, 3][..]));
        // Checking each claim in full takes minutes in a debug build.
        assert!(start.elapsed().as_secs() < 20);
    }

    #[test]
    fn a_sequence_gap_breaks_a_continued_packet() {
        let mut data = page(0, 0, 1, 0, &[255], &[1; 255]);
        data.extend(page(1, 0, 1, 2, &[1, 1], &[2, 3]));
        assert_eq!(packets(&data, 1000), [vec![3]]);
    }
}
