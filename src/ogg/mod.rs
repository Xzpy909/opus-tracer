//! Ogg Opus files (RFC 7845).

mod header;
mod page;
mod writer;

pub use header::{OpusHead, OpusTags};
pub use writer::OggOpusWriter;

use crate::multistream::MultistreamDecoder;
use crate::packet::Packet;
use crate::{Error, MAX_SAMPLES_PER_PACKET};
use page::{Assembler, Page, PageReader};
use std::collections::VecDeque;
use std::io::{Read, Seek};

/// Limits recommended by RFC 7845.
const MAX_TAGS_BYTES: usize = 125_829_120;
const MAX_STREAM_BYTES: usize = 61_440;
/// Audio decoded and dropped before a seek target: 240 ms. RFC 7845 asks for
/// at least 80 ms, after which the output can still be audibly off.
const PRE_ROLL: u64 = 11520;
/// Distance below which a seek reads on instead of bisecting further.
const SEEK_WINDOW: u64 = 1 << 16;

/// Reads an `.opus` file, decoding as it goes.
///
/// Files made of several streams one after the other are read through to the
/// end. Damaged pages and packets are skipped.
///
/// Positions and durations are always in samples at 48 kHz, whatever the
/// output rate.
///
/// ```no_run
/// let file = std::fs::File::open("song.opus")?;
/// let mut reader = opus_tracer::OggOpusReader::new(file)?;
/// println!("title: {:?}", reader.tags().get("TITLE"));
/// while let Some(audio) = reader.next_audio()? {
///     // Interleaved samples.
///     let _: &[f32] = audio.samples;
/// }
/// # Ok::<(), opus_tracer::Error>(())
/// ```
pub struct OggOpusReader<R> {
    pages: PageReader<R>,
    sample_rate: u32,
    link: Link,
    pcm: Vec<f32>,
}

/// Decoded audio from one packet.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Audio<'a> {
    /// Interleaved samples.
    pub samples: &'a [f32],
    /// Channel count. It can only change where a new stream begins.
    pub channels: usize,
    /// Position of the first sample in the stream, at 48 kHz.
    pub position: u64,
}

/// State of one logical stream.
struct Link {
    head: OpusHead,
    tags: OpusTags,
    decoder: MultistreamDecoder,
    serial: u32,
    assembler: Assembler,
    /// Packets of the current page, with their durations.
    queue: VecDeque<(Vec<u8>, u64)>,
    /// Granule position of the start of the queue.
    granule: u64,
    /// Granule position where the current page ends.
    page_end: u64,
    /// Set once `granule` can be derived by counting on.
    synced: bool,
    ended: bool,
    /// Output before this granule position is dropped.
    skip_to: u64,
    /// Packets that end before this granule position are not even decoded.
    decode_from: u64,
    /// Offset of the first audio page.
    data_start: u64,
    /// Granule position of the first decoded sample.
    start: u64,
    /// Granule position and offset of the end, once looked up.
    end: Option<(u64, u64)>,
}

impl Link {
    /// Position of the first audible sample.
    fn origin(&self) -> u64 {
        self.start + self.head.pre_skip as u64
    }

    fn reset(&mut self) {
        self.decoder.reset();
        self.assembler = Assembler::default();
        self.queue.clear();
        self.synced = false;
        self.ended = false;
    }

    /// Queues the packets that complete on `page`.
    fn load(&mut self, page: &Page) {
        let max = self.head.mapping.streams() * MAX_STREAM_BYTES;
        let queue = &mut self.queue;
        let single = self.head.mapping.streams() == 1;
        let follows = self.assembler.push(page, max, |data| {
            let packet = if single {
                Packet::parse(&data)
            } else {
                Packet::parse_self_delimited(&data).map(|(p, _)| p)
            };
            if let Ok(packet) = packet {
                let samples = packet.samples(48000) as u64;
                queue.push_back((data, samples));
            }
        });
        self.ended = page.last;
        let samples: u64 = queue.iter().map(|(_, n)| n).sum();
        let counted = self.granule + samples;
        let Some(granule) = page.granule.filter(|_| !queue.is_empty()) else {
            self.page_end = counted;
            return;
        };
        if self.synced && page.last && granule < counted {
            // The end of the last page is trimmed.
            self.page_end = granule;
        } else if self.synced && follows {
            self.page_end = counted;
        } else {
            self.granule = granule.saturating_sub(samples);
            self.page_end = granule;
        }
        self.synced = true;
    }
}

impl<R: Read> OggOpusReader<R> {
    /// Opens a stream for decoding at 48 kHz.
    pub fn new(src: R) -> Result<Self, Error> {
        Self::with_sample_rate(src, 48000)
    }

    /// Opens a stream for decoding at `sample_rate`, which must be 8000,
    /// 12000, 16000, 24000 or 48000 Hz.
    pub fn with_sample_rate(src: R, sample_rate: u32) -> Result<Self, Error> {
        let mut pages = PageReader::new(src);
        let link = loop {
            let page = pages
                .next_before(u64::MAX)?
                .ok_or(Error::InvalidOgg("no Opus stream found"))?;
            if is_head(&page) {
                break open_link(&mut pages, &page, sample_rate)?;
            }
        };
        Ok(OggOpusReader {
            pages,
            sample_rate,
            link,
            pcm: Vec::new(),
        })
    }

    /// Identification header of the current stream.
    pub fn head(&self) -> &OpusHead {
        &self.link.head
    }

    /// Metadata of the current stream.
    pub fn tags(&self) -> &OpusTags {
        &self.link.tags
    }

    /// Output channel count of the current stream.
    pub fn channels(&self) -> usize {
        self.link.head.channels()
    }

    /// Output sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns the underlying reader.
    pub fn into_inner(self) -> R {
        self.pages.into_inner()
    }

    /// Decodes the next packet. Returns `None` at the end.
    pub fn next_audio(&mut self) -> Result<Option<Audio<'_>>, Error> {
        loop {
            let link = &mut self.link;
            let Some((data, samples)) = link.queue.pop_front() else {
                if !self.next_page()? {
                    return Ok(None);
                }
                continue;
            };
            let from = link.granule;
            link.granule += samples;
            if link.granule <= link.decode_from {
                continue;
            }

            let channels = link.head.channels();
            let ratio = 48000 / self.sample_rate as u64;
            self.pcm.resize(MAX_SAMPLES_PER_PACKET * channels, 0.0);
            if link.decoder.decode(&data, &mut self.pcm).is_err() {
                // Only the first stream was checked when queueing.
                let len = (samples / ratio) as usize * channels;
                link.decoder.conceal(&mut self.pcm[..len])?;
            }
            let first = link.skip_to.clamp(from, link.granule) - from;
            let last = link.page_end.clamp(from, link.granule) - from;
            let range = (first / ratio) as usize..(last / ratio) as usize;
            if range.is_empty() {
                continue;
            }
            return Ok(Some(Audio {
                samples: &self.pcm[range.start * channels..range.end * channels],
                channels,
                position: from + first - link.origin(),
            }));
        }
    }

    /// Loads a page of the current stream, or moves on to a stream that
    /// follows it. False at the end of the file.
    fn next_page(&mut self) -> Result<bool, Error> {
        while let Some(page) = self.pages.next_before(u64::MAX)? {
            if is_head(&page) {
                self.link = open_link(&mut self.pages, &page, self.sample_rate)?;
                return Ok(true);
            }
            if page.serial == self.link.serial && !self.link.ended {
                self.link.load(&page);
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn is_head(page: &Page) -> bool {
    page.first && page.body().starts_with(b"OpusHead")
}

/// Reads the headers of a stream and its first page of audio.
fn open_link<R: Read>(
    pages: &mut PageReader<R>,
    first: &Page,
    sample_rate: u32,
) -> Result<Link, Error> {
    let head = OpusHead::parse(first.body())?;
    let mut decoder = MultistreamDecoder::new(sample_rate, head.mapping.clone())?;
    decoder.set_gain(head.output_gain);
    let truncated = Error::InvalidOgg("missing comment header");
    let mut assembler = Assembler::default();
    assembler.push(first, MAX_TAGS_BYTES, |_| {});
    let mut tags = None;
    let mut data_start = 0;
    while tags.is_none() {
        let Some(page) = pages.next_before(u64::MAX)? else {
            return Err(truncated);
        };
        if page.serial == first.serial {
            assembler.push(&page, MAX_TAGS_BYTES, |p| {
                tags.get_or_insert(p);
            });
            data_start = page.end();
        }
    }
    let mut link = Link {
        tags: OpusTags::parse(&tags.unwrap_or_default())?,
        head,
        decoder,
        serial: first.serial,
        assembler,
        queue: VecDeque::new(),
        granule: 0,
        page_end: 0,
        synced: false,
        ended: false,
        skip_to: 0,
        decode_from: 0,
        data_start,
        start: 0,
        end: None,
    };
    // The position of the first sample is only known from the first page on
    // which a packet ends.
    while link.queue.is_empty() && !link.ended {
        match pages.next_before(u64::MAX)? {
            Some(page) if page.serial == link.serial => link.load(&page),
            Some(_) => {}
            None => break,
        }
    }
    link.start = link.granule;
    link.skip_to = link.origin();
    Ok(link)
}

impl<R: Read + Seek> OggOpusReader<R> {
    /// Length of the current stream in samples at 48 kHz.
    ///
    /// The first call looks for the last page of the stream.
    pub fn duration(&mut self) -> Result<u64, Error> {
        let (granule, _) = self.find_end()?;
        Ok(granule.saturating_sub(self.link.origin()))
    }

    /// Moves to the sample at `position`, in samples at 48 kHz from the start
    /// of the current stream. Positions past the end move to the end.
    pub fn seek(&mut self, position: u64) -> Result<(), Error> {
        let (end_granule, end_offset) = self.find_end()?;
        let origin = self.link.origin();
        let target = origin.saturating_add(position).min(end_granule.max(origin));
        let goal = target.saturating_sub(PRE_ROLL);

        // Find a page that ends before the goal, as late as possible.
        let mut lo = self.link.data_start;
        let mut hi = end_offset;
        if goal > origin {
            while hi - lo > SEEK_WINDOW {
                let mid = lo + (hi - lo) / 2;
                self.pages.seek(mid)?;
                match self.next_granule(hi)? {
                    Some((granule, offset)) if granule <= goal => lo = offset,
                    _ => hi = mid,
                }
            }
        }
        self.pages.seek(lo)?;
        self.link.reset();
        if lo == self.link.data_start {
            self.link.granule = self.link.start;
            self.link.synced = true;
            // Decoding from the start is exact, without any pre-roll.
            self.link.decode_from = if goal > origin { goal } else { 0 };
        } else {
            self.link.decode_from = goal;
        }
        self.link.skip_to = target;
        Ok(())
    }

    /// Granule position and offset of the next page of the current stream on
    /// which a packet ends.
    fn next_granule(&mut self, limit: u64) -> Result<Option<(u64, u64)>, Error> {
        while let Some(page) = self.pages.next_before(limit)? {
            if page.serial == self.link.serial {
                if let Some(granule) = page.granule {
                    return Ok(Some((granule, page.offset)));
                }
            }
        }
        Ok(None)
    }

    /// Granule position at the end of the stream, and the offset after its
    /// last page.
    fn find_end(&mut self) -> Result<(u64, u64), Error> {
        if let Some(end) = self.link.end {
            return Ok(end);
        }
        let resume = self.pages.offset();
        let mut limit = self.pages.end()?;
        let mut window = SEEK_WINDOW;
        let mut end = None;
        while end.is_none() && limit > self.link.data_start {
            let from = limit.saturating_sub(window).max(self.link.data_start);
            self.pages.seek(from)?;
            while let Some(page) = self.pages.next_before(limit)? {
                if page.serial == self.link.serial {
                    if let Some(granule) = page.granule {
                        end = Some((granule, page.end()));
                    }
                }
            }
            limit = from;
            window *= 2;
        }
        self.pages.seek(resume)?;
        let end = end.unwrap_or((self.link.start, self.link.data_start));
        self.link.end = Some(end);
        Ok(end)
    }
}
