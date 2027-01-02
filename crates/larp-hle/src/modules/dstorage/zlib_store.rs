//! Persistent SSD block cache (L2) for plain-zlib DirectStorage requests
//! (modeled on CNF's `zlib_cache`), sitting behind the in-RAM L1 working set
//! (`inflate_cache`).
//!
//! Plain-zlib world/geometry/level blocks (`32 KiB..=4 MiB`) streamed from
//! non-rotational drives (`seek_penalty != Some(true)`) are kept across runs
//! in `cache/dstorage_zlib` (`data.bin` + `index.bin`), bounded by
//! `LARP_ZLIB_CACHE_GB` (default 8 GiB; `0` disables) while always leaving at
//! least `KEEP_FREE` (10 GiB) free on the drive. On SSDs this eliminates
//! repeated CPU `zlib-rs` decompression while driving/streaming, freeing CPU
//! cores for render/subrender threads. Spinning HDDs (`seek_penalty == Some(true)`)
//! bypass L2 automatically so larger uncompressed reads never slow them down.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicU8,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use super::store::FileId;
use super::{MEMORY_SOURCE, Request, ZLIB};

const MAGIC: &[u8; 16] = b"larp zlibcache\0\0";
const FORMAT: u32 = 1;
const HEADER: u64 = 20; // 16-byte magic + 4-byte format
const KEY_LEN: usize = 44; // path_hash(8) + fsize(8) + mtime(8) + offset(8) + src_sz(4) + dst_sz(4) + opts(4)
const INDEX_RECORD: usize = KEY_LEN + 8 + 4 + 4 + 4; // key + offset(8) + len(4) + crc(4) + own_crc(4)
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"LZLB");
const RECORD_HEAD: usize = 4 + KEY_LEN;

/// Minimum decoded block size cached on SSD: below 32 KiB `zlib-rs` SIMD
/// inflate is fast enough that disk I/O overhead is not worth it.
pub(super) const MIN_RECORD_BYTES: usize = 32 << 10;
pub(super) const MAX_RECORD_BYTES: usize = 4 << 20;

const DEFAULT_CAP_GB: u64 = 8;
const MAX_CAP_GB: u64 = 50;
const KEEP_FREE: u64 = 10 << 30;
const LOOK_EVERY: u64 = 128 << 20;
const QUEUE_BYTES: u64 = 128 << 20;
const SCRATCH_RETAIN_CAP: usize = 4 << 20;
const INDEX_CHUNK_RECORDS: usize = 1024;

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;

const OFF: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

static STATE: AtomicU8 = AtomicU8::new(OFF);
static WRITING: AtomicBool = AtomicBool::new(true);
static FULL: AtomicBool = AtomicBool::new(false);
static PENDING: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Key([u8; KEY_LEN]);

impl Hash for Key {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for chunk in self.0.chunks_exact(8) {
            state.write_u64(u64::from_le_bytes(chunk.try_into().unwrap_or_default()));
        }
        state.write_u32(u32::from_le_bytes(self.0[40..44].try_into().unwrap_or_default()));
    }
}

impl Key {
    pub(super) fn of(file: &FileId, request: &Request) -> Self {
        let mut key = [0u8; KEY_LEN];
        key[0..8].copy_from_slice(&file.path_hash.to_le_bytes());
        key[8..16].copy_from_slice(&file.size.to_le_bytes());
        key[16..24].copy_from_slice(&file.time.to_le_bytes());
        key[24..32].copy_from_slice(&request.offset.to_le_bytes());
        key[32..36].copy_from_slice(&request.source_size.to_le_bytes());
        key[36..40].copy_from_slice(&request.destination_size.to_le_bytes());
        key[40..44].copy_from_slice(&((request.options & ZLIB) as u32).to_le_bytes());
        Self(key)
    }
}

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

type IndexMap = HashMap<Key, Loc, BuildHasherDefault<KeyHasher>>;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Loc {
    offset: u64,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(self) -> u64 {
        (RECORD_HEAD + self.len as usize) as u64
    }
}

struct Entry {
    key: Key,
    bytes: Arc<Vec<u8>>,
}

impl Drop for Entry {
    fn drop(&mut self) {
        PENDING.fetch_sub(self.bytes.len() as u64, Relaxed);
    }
}

struct Store {
    data: PathBuf,
    cap: u64,
    index: RwLock<IndexMap>,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
}

static STORE: OnceLock<Store> = OnceLock::new();

fn parse_cap_bytes(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GB)
        .min(MAX_CAP_GB)
        .saturating_mul(1 << 30)
}

/// Opens the persistent SSD `zlib_cache` in `dir` (`cache/dstorage_zlib`) on a
/// background thread. Set `LARP_ZLIB_CACHE_GB=0` to disable.
pub(crate) fn open(dir: PathBuf) {
    let cap = parse_cap_bytes(std::env::var("LARP_ZLIB_CACHE_GB").ok().as_deref());
    if cap == 0 {
        tracing::info!("dstorage zlib_cache: disabled (LARP_ZLIB_CACHE_GB=0)");
        STATE.store(FAILED, Release);
        WRITING.store(false, Release);
        return;
    }
    if let Err(error) = std::fs::create_dir_all(&dir) {
        tracing::warn!(dir = %dir.display(), %error, "dstorage zlib_cache: cannot create directory");
        STATE.store(FAILED, Release);
        WRITING.store(false, Release);
        return;
    }
    let store = Store {
        data: dir.join("data.bin"),
        cap,
        index: RwLock::new(IndexMap::default()),
        queue: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    };
    if STORE.set(store).is_err() {
        return;
    }
    STATE.store(LOADING, Release);
    let started = std::thread::Builder::new()
        .name("dstorage zlib store".into())
        .spawn(move || {
            crate::modules::placement::background_thread();
            let Some(store) = STORE.get() else { return };
            match load(store, &dir) {
                Ok(files) => {
                    STATE.store(READY, Release);
                    writer_loop(store, files);
                }
                Err(error) => {
                    stop_writing(store, true);
                    tracing::warn!(dir = %dir.display(), %error, "dstorage zlib_cache: cannot be opened");
                }
            }
        });
    if started.is_err() {
        if let Some(store) = STORE.get() {
            stop_writing(store, true);
        } else {
            STATE.store(FAILED, Release);
            WRITING.store(false, Release);
        }
    }
}

fn stop_writing(store: &Store, failed: bool) {
    if failed {
        STATE.store(FAILED, Release);
    }
    let mut q = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    WRITING.store(false, Release);
    q.clear();
}

struct Files {
    data: std::fs::File,
    index: std::fs::File,
    data_end: u64,
    index_end: u64,
}

struct Room {
    limit: u64,
    look_at: u64,
}

impl Room {
    fn new() -> Self {
        Self { limit: 0, look_at: 0 }
    }

    fn allows(&mut self, end: u64, len: u64, free: impl FnOnce() -> Option<u64>) -> bool {
        let after = end.saturating_add(len);
        if after > self.look_at {
            self.limit =
                free().map_or(end, |free| end.saturating_add(free.saturating_sub(KEEP_FREE)));
            self.look_at = end.saturating_add(LOOK_EVERY);
        }
        after <= self.limit
    }
}

fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match file.seek_read(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn header_bytes() -> [u8; HEADER as usize] {
    let mut h = [0u8; HEADER as usize];
    h[..16].copy_from_slice(MAGIC);
    h[16..20].copy_from_slice(&FORMAT.to_le_bytes());
    h
}

fn load(store: &Store, dir: &Path) -> std::io::Result<Files> {
    let open = |name: &str| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(FILE_SHARE_READ)
            .open(dir.join(name))
    };
    let (data, index) = (open("data.bin")?, open("index.bin")?);
    let header = header_bytes();
    let ours = |file: &std::fs::File| {
        let mut found = [0u8; HEADER as usize];
        read_all_at(file, &mut found, 0).is_ok() && found == header
    };
    if !(ours(&data) && ours(&index)) {
        data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&data, &header, 0)?;
        write_all_at(&index, &header, 0)?;
        tracing::info!(
            dir = %dir.display(),
            cap_gb = store.cap >> 30,
            "dstorage zlib_cache: initialized (LARP_ZLIB_CACHE_GB)"
        );
        return Ok(Files {
            data,
            index,
            data_end: HEADER,
            index_end: HEADER,
        });
    }
    let data_len = data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = (index_len - HEADER) as usize / INDEX_RECORD;
    let mut map = IndexMap::with_capacity_and_hasher(whole, Default::default());
    let mut data_end = HEADER;
    let mut chunk = vec![0u8; INDEX_CHUNK_RECORDS.min(whole.max(1)) * INDEX_RECORD];
    let mut remaining = whole;
    let mut at = HEADER;
    while remaining > 0 {
        let take = remaining.min(INDEX_CHUNK_RECORDS);
        let bytes = take * INDEX_RECORD;
        read_all_at(&index, &mut chunk[..bytes], at)?;
        for record in chunk[..bytes].chunks_exact(INDEX_RECORD) {
            let own = u32::from_le_bytes(record[INDEX_RECORD - 4..].try_into().unwrap_or_default());
            let loc = Loc {
                offset: u64::from_le_bytes(record[KEY_LEN..KEY_LEN + 8].try_into().unwrap_or_default()),
                len: u32::from_le_bytes(record[KEY_LEN + 8..KEY_LEN + 12].try_into().unwrap_or_default()),
                crc: u32::from_le_bytes(record[KEY_LEN + 12..KEY_LEN + 16].try_into().unwrap_or_default()),
            };
            if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
                || loc.offset < HEADER
                || loc.offset.saturating_add(loc.record_len()) > data_len
            {
                continue;
            }
            let key = Key(record[..KEY_LEN].try_into().unwrap_or([0; KEY_LEN]));
            map.insert(key, loc);
            data_end = data_end.max(loc.offset + loc.record_len());
        }
        remaining -= take;
        at += bytes as u64;
    }
    let index_end = HEADER + (whole * INDEX_RECORD) as u64;
    if index_len > index_end {
        index.set_len(index_end)?;
    }
    if data_len > data_end {
        data.set_len(data_end)?;
    }
    tracing::info!(
        dir = %dir.display(),
        entries = map.len(),
        mb = data_end >> 20,
        cap_gb = store.cap >> 30,
        "dstorage zlib_cache: loaded (LARP_ZLIB_CACHE_GB)"
    );
    *store.index.write().unwrap_or_else(|e| e.into_inner()) = map;
    Ok(Files {
        data,
        index,
        data_end,
        index_end,
    })
}

fn writer_loop(store: &Store, mut files: Files) {
    let mut head_buf = [0u8; RECORD_HEAD];
    let mut room = Room::new();
    let dir = store.data.parent().map(Path::to_path_buf).unwrap_or_default();
    loop {
        let entry = {
            let mut q = store.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !WRITING.load(Acquire) {
                    q.clear();
                    return;
                }
                match q.pop_front() {
                    Some(e) => break e,
                    None => q = store.wake.wait(q).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        if store.index.read().unwrap_or_else(|e| e.into_inner()).contains_key(&entry.key) {
            continue;
        }
        let bytes = &entry.bytes;
        let Ok(len) = u32::try_from(bytes.len()) else { continue };
        let rec_len = (RECORD_HEAD + bytes.len()) as u64;
        if files.data_end.saturating_add(rec_len) > store.cap {
            FULL.store(true, Relaxed);
            continue;
        }
        if !room.allows(files.data_end, rec_len, || crate::modules::storage::disk_free(&dir)) {
            FULL.store(true, Relaxed);
            continue;
        }
        let loc = Loc {
            offset: files.data_end,
            len,
            crc: zlib_rs::crc32::crc32(0, bytes),
        };
        head_buf[0..4].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
        head_buf[4..RECORD_HEAD].copy_from_slice(&entry.key.0);

        let mut record = [0u8; INDEX_RECORD];
        record[..KEY_LEN].copy_from_slice(&entry.key.0);
        record[KEY_LEN..KEY_LEN + 8].copy_from_slice(&loc.offset.to_le_bytes());
        record[KEY_LEN + 8..KEY_LEN + 12].copy_from_slice(&loc.len.to_le_bytes());
        record[KEY_LEN + 12..KEY_LEN + 16].copy_from_slice(&loc.crc.to_le_bytes());
        let own = zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]);
        record[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());

        let wrote = write_all_at(&files.data, &head_buf, loc.offset)
            .and_then(|()| write_all_at(&files.data, bytes, loc.offset + RECORD_HEAD as u64))
            .and_then(|()| write_all_at(&files.index, &record, files.index_end));
        if let Err(error) = wrote {
            tracing::warn!(%error, "dstorage zlib_cache: write failed; disabling further writes");
            stop_writing(store, false);
            return;
        }
        files.data_end += rec_len;
        files.index_end += INDEX_RECORD as u64;
        store
            .index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(entry.key, loc);
        STORED.fetch_add(1, Relaxed);
    }
}

struct Reader {
    open: Option<(PathBuf, std::fs::File)>,
    scratch: Vec<u8>,
}

impl Reader {
    const fn new() -> Self {
        Self {
            open: None,
            scratch: Vec::new(),
        }
    }

    fn file_for(&mut self, path: &Path) -> Option<&std::fs::File> {
        if !self.open.as_ref().is_some_and(|(p, _)| p == path) {
            self.open = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                .open(path)
                .ok()
                .map(|file| (path.to_path_buf(), file));
        }
        self.open.as_ref().map(|(_, f)| f)
    }
}

thread_local! {
    static READER: RefCell<Reader> = const { RefCell::new(Reader::new()) };
}

/// Whether a plain-zlib file request is eligible for the SSD L2 cache.
#[inline]
pub(super) fn eligible(request: &Request, seeks: Option<bool>, size: usize) -> bool {
    request.options == ZLIB
        && (request.options & MEMORY_SOURCE) == 0
        && seeks != Some(true)
        && (MIN_RECORD_BYTES..=MAX_RECORD_BYTES).contains(&size)
}

/// Looks up a decoded plain-zlib block in the persistent SSD store.
pub(super) fn get(key: Key) -> Option<Vec<u8>> {
    if STATE.load(Acquire) != READY {
        return None;
    }
    let store = STORE.get()?;
    let Some(loc) = store.index.read().unwrap_or_else(|e| e.into_inner()).get(&key).copied() else {
        MISSES.fetch_add(1, Relaxed);
        return None;
    };
    let need = loc.record_len() as usize;
    let out = READER.with(|cell| {
        let mut reader = cell.borrow_mut();
        let mut buf = std::mem::take(&mut reader.scratch);
        let Some(file) = reader.file_for(&store.data) else {
            reader.scratch = buf;
            return None;
        };
        if buf.len() < need {
            buf.resize(need, 0);
        }
        let ok = read_all_at(file, &mut buf[..need], loc.offset).is_ok();
        if !ok {
            if buf.capacity() <= SCRATCH_RETAIN_CAP {
                reader.scratch = buf;
            }
            return None;
        }
        let slice = &buf[..need];
        let valid = slice[0..4] == RECORD_MAGIC.to_le_bytes()
            && slice[4..RECORD_HEAD] == key.0
            && zlib_rs::crc32::crc32(0, &slice[RECORD_HEAD..]) == loc.crc;
        let result = if valid {
            Some(slice[RECORD_HEAD..].to_vec())
        } else {
            None
        };
        if buf.capacity() <= SCRATCH_RETAIN_CAP {
            reader.scratch = buf;
        }
        result
    });
    match out {
        Some(bytes) => {
            HITS.fetch_add(1, Relaxed);
            HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
            Some(bytes)
        }
        None => {
            let mut idx = store.index.write().unwrap_or_else(|e| e.into_inner());
            if idx.get(&key) == Some(&loc) {
                idx.remove(&key);
            }
            None
        }
    }
}

/// Enqueues a newly inflated block for async persistence into the SSD store.
pub(super) fn put(key: Key, bytes: Arc<Vec<u8>>) {
    if !WRITING.load(Acquire) || STATE.load(Acquire) == FAILED || FULL.load(Relaxed) {
        return;
    }
    let Some(store) = STORE.get() else { return };
    let n = bytes.len() as u64;
    if PENDING.fetch_add(n, Relaxed) + n > QUEUE_BYTES {
        PENDING.fetch_sub(n, Relaxed);
        return;
    }
    let mut q = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    if !WRITING.load(Acquire) {
        drop(q);
        PENDING.fetch_sub(n, Relaxed);
        return;
    }
    q.push_back(Entry { key, bytes });
    drop(q);
    store.wake.notify_one();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_parsing_respects_defaults_zero_and_upper_bound() {
        assert_eq!(parse_cap_bytes(None), DEFAULT_CAP_GB << 30);
        assert_eq!(parse_cap_bytes(Some("0")), 0);
        assert_eq!(parse_cap_bytes(Some("12")), 12 << 30);
        assert_eq!(parse_cap_bytes(Some("999")), MAX_CAP_GB << 30);
        assert_eq!(parse_cap_bytes(Some("bad")), DEFAULT_CAP_GB << 30);
    }

    #[test]
    fn eligibility_skips_hdd_small_blocks_and_memory_sources() {
        let mut req = Request {
            options: ZLIB,
            source: std::ptr::null(),
            offset: 0,
            source_size: 8192,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: 65536,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        assert!(eligible(&req, Some(false), 65536));
        assert!(eligible(&req, None, 65536));
        assert!(!eligible(&req, Some(true), 65536), "HDD must bypass L2");
        assert!(!eligible(&req, Some(false), 8192), "small blocks bypass L2");
        assert!(!eligible(&req, Some(false), MAX_RECORD_BYTES + 1));
        req.options = ZLIB | MEMORY_SOURCE;
        assert!(!eligible(&req, Some(false), 65536));
    }

    #[test]
    fn round_trip_write_reload_and_read() {
        let tmp = std::env::temp_dir().join(format!(
            "larp-zlib-store-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let store = Store {
            data: tmp.join("data.bin"),
            cap: 16 << 20,
            index: RwLock::new(IndexMap::default()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let files = load(&store, &tmp).unwrap();

        let key = Key([0x5A; KEY_LEN]);
        let payload = vec![0xABu8; 64 * 1024];
        let loc = Loc {
            offset: files.data_end,
            len: payload.len() as u32,
            crc: zlib_rs::crc32::crc32(0, &payload),
        };
        let mut head = [0u8; RECORD_HEAD];
        head[0..4].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
        head[4..RECORD_HEAD].copy_from_slice(&key.0);
        write_all_at(&files.data, &head, loc.offset).unwrap();
        write_all_at(&files.data, &payload, loc.offset + RECORD_HEAD as u64).unwrap();

        let mut rec = [0u8; INDEX_RECORD];
        rec[..KEY_LEN].copy_from_slice(&key.0);
        rec[KEY_LEN..KEY_LEN + 8].copy_from_slice(&loc.offset.to_le_bytes());
        rec[KEY_LEN + 8..KEY_LEN + 12].copy_from_slice(&loc.len.to_le_bytes());
        rec[KEY_LEN + 12..KEY_LEN + 16].copy_from_slice(&loc.crc.to_le_bytes());
        let own = zlib_rs::crc32::crc32(0, &rec[..INDEX_RECORD - 4]);
        rec[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());
        write_all_at(&files.index, &rec, files.index_end).unwrap();
        drop(files);

        // Reload in a fresh store and verify the entry survived.
        let store2 = Store {
            data: tmp.join("data.bin"),
            cap: 16 << 20,
            index: RwLock::new(IndexMap::default()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let _files2 = load(&store2, &tmp).unwrap();
        let loaded = *store2.index.read().unwrap().get(&key).expect("key reloaded");
        assert_eq!(loaded.offset, loc.offset);
        assert_eq!(loaded.len, loc.len);
        assert_eq!(loaded.crc, loc.crc);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
