//! On-disk cache for FastMesh (`LARP_MESH_FAST`) translated and validated DXIL
//! binaries (VS and index-only/compacted CS).
//!
//! Kept in its own module beside `pipeline/blobs` (`fast-mesh-v1`) so adding
//! or evolving FastMesh caching never touches `shader_cache.rs` (which hashes
//! its own source via `include_str!`) and therefore causes ZERO invalidation
//! of the existing 19.5k-entry translated shader cache.
//!
//! Each cached blob stores either:
//! - `[1u8, dxil_bytes...]` for a translation that passed interface matching
//!   and `dxil.dll` validation (so cache hits skip both Rust translation and
//!   the validator mutex);
//! - `[0u8, reason_utf8...]` for a deterministic refusal (so repeated pipelines
//!   sharing the same mesh shader skip re-attempting the refused form).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::MeshEmu;

static FAST_CACHE: OnceLock<Option<Cache>> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

fn cache() -> Option<&'static Cache> {
    FAST_CACHE
        .get_or_init(|| {
            let dir = super::blobs::dir()?.join("fast-mesh-v1");
            match Cache::open(dir) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "fast mesh cache: cannot be opened, FastMesh will translate uncached");
                    None
                }
            }
        })
        .as_ref()
}

/// Translator + host-option identity for FastMesh codegen (mirrors
/// `shader_cache::build()` inputs without touching `shader_cache.rs`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let mut hash = blake3::Hasher::new();
        hash.update(b"fast-mesh-cache-v1\0");
        for source in larp_shader::sources() {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        hash.update(&[
            u8::from(larp_shader::emit::host_uses_wave32()),
            u8::from(larp_shader::emit::bvh_fences_enabled()),
            u8::from(larp_shader::emit::heap_first_lane_enabled()),
            u8::from(larp_shader::emit::coherent_views_enabled()),
            if larp_shader::emit::mesh_emulation() { 2 } else { 0 },
            u8::from(larp_shader::emit::no_barycentrics()),
            u8::from(larp_shader::emit::barycentrics_emulated()),
            u8::from(larp_shader::emit::mesh_position_guard_enabled()),
            u8::from(larp_shader::emit::sites::missed()),
            u8::from(larp_shader::emit::loop_exit()),
            u8::from(larp_shader::emit::join_edges()),
        ]);
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        hash.update(&larp_shader::emit::rdna_float_bits().to_le_bytes());
        hash.update(&[
            u8::from(larp_shader::emit::f16_hw_cvt_enabled()),
            u8::from(larp_shader::emit::native_f16_enabled()),
            u8::from(larp_shader::emit::amd_branches()),
            u8::from(larp_shader::emit::host_nvidia()),
            u8::from(larp_shader::emit::ps_keep_waterfall_enabled()),
        ]);
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        if let Some(value) = larp_shader::emit::no_live_quads_key() {
            hash.update(b"LARP_NO_LIVE_QUADS=");
            hash.update(value.as_bytes());
            hash.update(&[0]);
        }
        if let Some(value) = larp_shader::emit::kills_go_on_key() {
            hash.update(b"LARP_KILLS_GO_ON=");
            hash.update(value.as_bytes());
            hash.update(&[0]);
        }
        if larp_shader::emit::f16_native_live() {
            hash.update(b"LARP_F16_NATIVE=1\0");
        }
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    })
}

fn hash_mesh_emu(h: &mut blake3::Hasher, m: &MeshEmu) {
    for v in [
        m.threads,
        m.max_vertices,
        m.max_primitives,
        m.vertex_dwords,
        m.prim_dwords,
        u32::from(m.reads_group_id),
    ] {
        h.update(&v.to_le_bytes());
    }
    for list in [&m.vertex_outputs, &m.prim_outputs] {
        h.update(&(list.len() as u32).to_le_bytes());
        for o in list {
            let nb = o.name.as_bytes();
            h.update(&(nb.len() as u32).to_le_bytes());
            h.update(nb);
            for v in [
                o.index,
                u32::from(o.kind),
                u32::from(o.comp),
                u32::from(o.interp),
                o.row.unwrap_or(u32::MAX),
                u32::from(o.col),
                u32::from(o.cols),
                o.dword_offset,
            ] {
                h.update(&v.to_le_bytes());
            }
        }
    }
}

fn key_bytes(
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    variant: &str,
    emu_meta: &MeshEmu,
    ps_dxil: Option<&[u8]>,
    container: &[u8],
) -> Vec<u8> {
    let mut h = blake3::Hasher::new();
    h.update(build);
    h.update(&[u8::from(wave32), u8::from(diagnostics)]);
    h.update(rules);
    h.update(&(variant.len() as u32).to_le_bytes());
    h.update(variant.as_bytes());
    hash_mesh_emu(&mut h, emu_meta);
    match ps_dxil {
        Some(ps) => {
            h.update(&[1]);
            h.update(blake3::hash(ps).as_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    h.update(&(container.len() as u64).to_le_bytes());
    h.update(blake3::hash(container).as_bytes());
    h.finalize().as_bytes().to_vec()
}

fn encode_outcome(res: &Result<Vec<u8>, String>) -> Vec<u8> {
    match res {
        Ok(dxil) => {
            let mut out = Vec::with_capacity(1 + dxil.len());
            out.push(1);
            out.extend_from_slice(dxil);
            out
        }
        Err(reason) => {
            let mut out = Vec::with_capacity(1 + reason.len());
            out.push(0);
            out.extend_from_slice(reason.as_bytes());
            out
        }
    }
}

fn decode_outcome(bytes: &[u8]) -> Option<Result<Vec<u8>, String>> {
    let (&tag, rest) = bytes.split_first()?;
    match tag {
        1 if !rest.is_empty() => Some(Ok(rest.to_vec())),
        0 => Some(Err(String::from_utf8_lossy(rest).into_owned())),
        _ => None,
    }
}

struct FastConverter<F> {
    id: &'static str,
    make: F,
    ran: AtomicBool,
}

impl<F: Fn() -> Result<Vec<u8>, String> + Send + Sync> Converter for FastConverter<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        Ok(encode_outcome(&(self.make)()))
    }
}

/// Fetches or computes and caches a validated FastMesh DXIL binary (`Ok(dxil)`)
/// or deterministic refusal (`Err(reason)`).
pub(crate) fn get_or_translate(
    id: &'static str,
    container: &[u8],
    emu_meta: &MeshEmu,
    ps_dxil: Option<&[u8]>,
    make: impl Fn() -> Result<Vec<u8>, String> + Send + Sync,
) -> Result<Vec<u8>, String> {
    let Some(cache) = cache() else {
        return make();
    };
    let input = key_bytes(
        build(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        id,
        emu_meta,
        ps_dxil,
        container,
    );
    let converter = FastConverter {
        id,
        make,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let Ok(path) = cache.get_or_convert(&converter, &input) else {
            return (converter.make)();
        };
        if let Some(outcome) = std::fs::read(&path).ok().and_then(|b| decode_outcome(&b)) {
            if converter.ran.load(Ordering::Relaxed) {
                MISSES.fetch_add(1, Ordering::Relaxed);
            } else {
                HITS.fetch_add(1, Ordering::Relaxed);
            }
            return outcome;
        }
        let _ = std::fs::remove_file(&path);
    }
    (converter.make)()
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader::emit::MeshOutput;

    fn sample_emu() -> MeshEmu {
        MeshEmu {
            threads: 128,
            max_vertices: 64,
            max_primitives: 126,
            vertex_dwords: 8,
            prim_dwords: 0,
            reads_group_id: true,
            vertex_outputs: vec![MeshOutput {
                name: "SV_Position".to_owned(),
                index: 0,
                kind: 1,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                dword_offset: 0,
            }],
            prim_outputs: Vec::new(),
        }
    }

    #[test]
    fn fast_cache_key_changes_for_every_codegen_input() {
        let b = [1u8; 32];
        let r = [2u8; 32];
        let emu = sample_emu();
        let ps = b"ps-dxil-a";
        let container = b"ms-container-a";
        let base = key_bytes(&b, true, false, &r, "mesh-fast-vs-indexed", &emu, Some(ps), container);
        assert_eq!(
            base,
            key_bytes(&b, true, false, &r, "mesh-fast-vs-indexed", &emu, Some(ps), container)
        );
        // Mode / variant
        assert_ne!(base, key_bytes(&b, true, false, &r, "mesh-fast-vs-plain", &emu, Some(ps), container));
        // PS signature/DXIL
        assert_ne!(base, key_bytes(&b, true, false, &r, "mesh-fast-vs-indexed", &emu, None, container));
        assert_ne!(base, key_bytes(&b, true, false, &r, "mesh-fast-vs-indexed", &emu, Some(b"ps-dxil-b"), container));
        // emu_meta
        let mut emu2 = emu.clone();
        emu2.max_primitives = 64;
        assert_ne!(base, key_bytes(&b, true, false, &r, "mesh-fast-vs-indexed", &emu2, Some(ps), container));
        // Translator options / build
        let mut b2 = b;
        b2[0] ^= 1;
        assert_ne!(base, key_bytes(&b2, true, false, &r, "mesh-fast-vs-indexed", &emu, Some(ps), container));
        assert_ne!(base, key_bytes(&b, false, false, &r, "mesh-fast-vs-indexed", &emu, Some(ps), container));
        // Container
        assert_ne!(base, key_bytes(&b, true, false, &r, "mesh-fast-vs-indexed", &emu, Some(ps), b"ms-container-b"));
    }

    #[test]
    fn fast_cache_outcome_round_trips() {
        let ok = Ok(vec![0x44, 0x58, 0x42, 0x43, 1, 2, 3]);
        assert_eq!(decode_outcome(&encode_outcome(&ok)), Some(ok));
        let err = Err("vertex form: unsupported".to_owned());
        assert_eq!(decode_outcome(&encode_outcome(&err)), Some(err));
        assert_eq!(decode_outcome(&[]), None);
        assert_eq!(decode_outcome(&[1]), None);
        assert_eq!(decode_outcome(&[2, 0]), None);
    }
}
