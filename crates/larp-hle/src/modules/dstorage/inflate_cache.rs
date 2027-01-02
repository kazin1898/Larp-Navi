//! Short-lived working set for ordinary plain-zlib DirectStorage requests.
//! Turning the camera or driving around can repeatedly request the same
//! compressed blocks even when the file bytes are already in the OS cache.
//! BCPack uses its own persistent store (`store.rs`) instead.
//!
//! Ported from PengVIn-for-RDNA1 `dstorage/inflate_cache.rs`: only completely
//! decoded records (`n == destination_size`) are cached or served, and any
//! ineligible request or read/inflate failure falls through to `execute`'s own
//! path unchanged.

use super::{
    Destination, File, HRESULT, Instance, MEMORY_SOURCE, Phase, Request, ZLIB, inflate,
    into_destination, read_into, stats, total_ram_gib, zlib_store,
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

const SHARDS: usize = 16;
const MIB: usize = 1 << 20;
const MAX_ENTRIES: usize = 4096;
const MAX_RECORD_BYTES: usize = 4 * MIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    File {
        generation: u64,
        offset: u64,
        bytes: u32,
    },
    Memory([u8; 32]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    source: Source,
    size: u32,
}

#[derive(Default)]
struct Shard {
    used: usize,
    order: VecDeque<Key>,
    data: HashMap<Key, (Arc<Vec<u8>>, bool)>,
}

impl Shard {
    fn get(&mut self, key: &Key) -> Option<Arc<Vec<u8>>> {
        let (value, used) = self.data.get_mut(key)?;
        *used = true;
        Some(value.clone())
    }

    // Second-chance LRU so cold world-streaming scans evict before frequently
    // re-requested camera/asset blocks. One `order` entry per live key.
    fn insert(&mut self, key: Key, value: Arc<Vec<u8>>, budget: usize) {
        let cost = value.capacity();
        if cost > budget || self.data.contains_key(&key) {
            return;
        }
        while self.used + cost > budget || self.order.len() >= MAX_ENTRIES {
            let Some(old) = self.order.pop_front() else {
                return;
            };
            if let Some((_, referenced)) = self.data.get_mut(&old)
                && std::mem::take(referenced)
            {
                self.order.push_back(old);
                continue;
            }
            if let Some((old, _)) = self.data.remove(&old) {
                self.used -= old.capacity();
            }
        }
        self.order.push_back(key);
        self.used += cost;
        self.data.insert(key, (value, false));
    }
}

fn budget_mb(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(48..) => 768,
        Some(24..) => 512,
        // Keep 16 GiB systems lean (128 MiB) so streaming reuse helps without
        // competing with Windows pagefile/commit headroom.
        Some(15..) => 128,
        _ => 0,
    }
}

fn budget_mb_for(override_str: Option<&str>, ram_gib: Option<u64>) -> usize {
    override_str
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or_else(|| budget_mb(ram_gib))
        .min(2048)
}

fn budget() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = budget_mb_for(
            std::env::var("LARP_INFLATE_CACHE_MB").ok().as_deref(),
            total_ram_gib(),
        );
        tracing::info!(mb, "dstorage: decoded zlib working set (LARP_INFLATE_CACHE_MB)");
        mb * MIB / SHARDS
    })
}

fn shard(key: &Key) -> &'static Mutex<Shard> {
    static CACHE: OnceLock<[Mutex<Shard>; SHARDS]> = OnceLock::new();
    let shards = CACHE.get_or_init(|| std::array::from_fn(|_| Mutex::default()));
    let seed = match key.source {
        Source::File {
            generation,
            offset,
            ..
        } => offset ^ generation.wrapping_mul(0x9e3779b97f4a7c15),
        Source::Memory(bytes) => u64::from_le_bytes(bytes[..8].try_into().unwrap()),
    };
    &shards[(seed.wrapping_mul(0x9e3779b97f4a7c15) >> 60) as usize]
}

fn count(hit: bool, size: usize, memory: bool) {
    static REPORT: OnceLock<bool> = OnceLock::new();
    if !*REPORT.get_or_init(|| std::env::var("LARP_INFLATE_CACHE_STATS").as_deref() == Ok("1")) {
        return;
    }
    static REQUESTS: AtomicU64 = AtomicU64::new(0);
    static MEMORY: AtomicU64 = AtomicU64::new(0);
    static HITS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    if hit {
        HITS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size as u64, Relaxed);
    }
    if memory {
        MEMORY.fetch_add(1, Relaxed);
    }
    let requests = REQUESTS.fetch_add(1, Relaxed) + 1;
    if requests.is_multiple_of(1024) {
        tracing::info!(
            requests,
            memory = MEMORY.load(Relaxed),
            hits = HITS.load(Relaxed),
            reused_mb = BYTES.load(Relaxed) >> 20,
            "dstorage: zlib reuse"
        );
    }
}

/// Attempts to serve a plain-zlib request from the L1 decoded RAM working set
/// (`inflate_cache`) or the L2 persistent SSD `zlib_store`.
/// Returns `Some(Ok(()))` on hit or cached miss, `Some(Err(hr))` if writing to
/// the destination failed, or `None` if ineligible / disabled / short decode
/// (caller falls through to its standard path).
pub(super) fn serve(
    request: &Request,
    into: Option<&Destination>,
    size: usize,
) -> Option<Result<(), HRESULT>> {
    if request.options != ZLIB && request.options != (ZLIB | MEMORY_SOURCE) {
        return None;
    }
    if !(4096..=MAX_RECORD_BYTES).contains(&size)
        || request.source_size == 0
        || request.source.is_null()
    {
        return None;
    }
    let limit = budget();
    let memory = request.options & MEMORY_SOURCE != 0;
    let (source, disk_key) = if memory {
        // SAFETY: request validation and lifetime match `read_source`.
        let bytes = unsafe {
            std::slice::from_raw_parts(request.source.cast::<u8>(), request.source_size as usize)
        };
        (Source::Memory(*blake3::hash(bytes).as_bytes()), None)
    } else {
        // SAFETY: `QueuedRequest` holds a reference on this file until completion.
        let file = unsafe { &*request.source.cast::<Instance<File>>() };
        let disk_key = if zlib_store::eligible(request, file.state.seeks, size) {
            file.state.id.as_ref().map(|id| zlib_store::Key::of(id, request))
        } else {
            None
        };
        (
            Source::File {
                generation: file.state.generation,
                offset: request.offset,
                bytes: request.source_size,
            },
            disk_key,
        )
    };
    let use_ram = limit > 0 && size <= limit;
    if !use_ram && disk_key.is_none() {
        return None;
    }
    let key = Key {
        source,
        size: size as u32,
    };
    let hit = if use_ram {
        let bucket = shard(&key);
        let h = bucket.lock().unwrap_or_else(|e| e.into_inner()).get(&key);
        count(h.is_some(), size, memory);
        h
    } else {
        None
    };
    let entry = match hit {
        Some(data) => data,
        None => {
            // L2: check persistent SSD zlib_store before decompressing on CPU.
            if let Some(dkey) = disk_key
                && let Some(from_disk) = stats::timed(Phase::Store, || zlib_store::get(dkey))
                && from_disk.len() == size
            {
                let decoded = Arc::new(from_disk);
                if use_ram {
                    shard(&key)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(key, decoded.clone(), limit);
                }
                decoded
            } else {
                // Never hold the shard lock across file I/O, inflate, or destination write.
                let mut compressed = vec![0; request.source_size as usize];
                read_into(request, &mut compressed).ok()?;
                let mut data = vec![0; size];
                let n = inflate(&compressed, &mut data).ok()?;
                if n != size {
                    return None;
                }
                let decoded = Arc::new(data);
                if use_ram {
                    shard(&key)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(key, decoded.clone(), limit);
                }
                if let Some(dkey) = disk_key {
                    zlib_store::put(dkey, decoded.clone());
                }
                decoded
            }
        }
    };
    Some(stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| {
            out.copy_from_slice(&entry);
            Ok(entry.len())
        })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_scales_with_system_ram_and_respects_override() {
        assert_eq!(budget_mb(None), 0);
        assert_eq!(budget_mb(Some(8)), 0);
        assert_eq!(budget_mb(Some(15)), 128);
        assert_eq!(budget_mb(Some(16)), 128);
        assert_eq!(budget_mb(Some(31)), 512);
        assert_eq!(budget_mb(Some(64)), 768);
        assert_eq!(budget_mb_for(Some("0"), Some(32)), 0);
        assert_eq!(budget_mb_for(Some("256"), Some(16)), 256);
        assert_eq!(budget_mb_for(Some("9999"), Some(16)), 2048);
    }

    #[test]
    fn second_chance_lru_keeps_hot_entry_over_cold_scan() {
        let mut s = Shard::default();
        let make_key = |off: u64| Key {
            source: Source::File {
                generation: 1,
                offset: off,
                bytes: 4096,
            },
            size: 8192,
        };
        let v1 = Arc::new(vec![1u8; 8192]);
        let v2 = Arc::new(vec![2u8; 8192]);
        let v3 = Arc::new(vec![3u8; 8192]);
        let k1 = make_key(0);
        let k2 = make_key(4096);
        let k3 = make_key(8192);

        // Budget fits exactly 2 entries (16 KiB).
        s.insert(k1, v1, 16384);
        s.insert(k2, v2, 16384);
        // Touch k1 so it gets a second chance; k2 stays cold.
        assert!(s.get(&k1).is_some());
        s.insert(k3, v3, 16384);

        assert!(s.get(&k1).is_some(), "hot key k1 must survive eviction");
        assert!(s.get(&k2).is_none(), "cold key k2 must be evicted first");
        assert!(s.get(&k3).is_some(), "newly inserted k3 must be present");
        assert_eq!(s.used, 16384);
    }
}
