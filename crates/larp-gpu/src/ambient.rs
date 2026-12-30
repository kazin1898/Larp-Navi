#![allow(dead_code)]
//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth). Non-RT diffuse uses
//! 80x45 probes with a depth-validated reprojected ray correction.
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! With the builder running the title's rays find something and its traced
//! diffuse light is its own; but while the structures its rays walk are
//! partly wrong, that light flickers and goes black indoors (walls and
//! ceilings under lit lamps). `LARP_AMBIENT_RT=<least>,<most>` (off by
//! default, [`rt_band`]) keeps the diffuse stand-in on with rays too, and
//! keeps what the resolve left between `least` and `most` times the
//! estimate (`LARP_AMBIENT`'s share: without one, or with a constant,
//! the band does nothing); reflections and the air stay the title's then,
//! and `LARP_PROBE_NEUTRAL` does not replace the traced light.
//! From avatarmanz/VIctory-7900XTX 77137b9 and 126acb3 (GPL-3.0-or-later),
//! which ships it at 0.7,1.5.
//!
//! `LARP_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `LARP_PROBE_NEUTRAL=<level>` replaces diffuse screen-probe light with
//! neutral irradiance (positive finite, capped at 2; unset/0: unchanged).
//! This opt-in workaround removes stale flashing colour and valid indirect
//! colour alike. It follows only direct, nonempty diffuse resolves, requires
//! the existing stand-in to be enabled, and does not read depth or UI pixels.
//!
//! `LARP_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `LARP_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `LARP_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (in a
//! cutscene frame, capture haze2: 10 to 30 against 0.01 to 0.1 for the room
//! the eyes and floors are in, and blue). `LARP_AMBIENT_SPECULAR` puts in,
//! right after that program, the same estimate taken along the reflected
//! direction ([`Role::Miss`]); the screen-space resolve that comes next
//! still writes what it found over it.

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Filters the light transparent surfaces and particles get, a volume
    /// before the eye (`CS_SpatialFilterAlpha`, the last program that writes
    /// it; `LARP_AMBIENT_ALPHA`).
    Alpha,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
    /// Evaluates auto-brightness for scene emitters and lights
    /// (`LightMixOutputCS_Scene_Emitters`, `LightMixOutputCS_Scene_Lights`).
    LightMix,
}

/// Pixel programs of the title's planar mirror reflection pass (`Cache: NONE`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MirrorRole {
    /// Deferred PBR material lighting for the planar mirror G-Buffer
    /// (`PS_MIRROR_PBR_MATERIAL_*`), which binds mirror albedo (`s0+584`) and
    /// mirror depth (`s0+880`) while drawing into the `R11G11B10_FLOAT` mirror HDR target.
    Pbr,
    /// Mirror volumetric fog pass (`ps_mirror_volumetric_scattering_transmittance`),
    /// which runs once per mirror right after all `PS_MIRROR_PBR_MATERIAL_*` and sky
    /// passes and right before `ps_mirror_taa_default`, with the mirror HDR target,
    /// viewport, and scissor already bound.
    Fog,
}

/// Identifies planar mirror pixel shaders by their embedded PDB name.
pub(crate) fn mirror_role(container: &[u8]) -> Option<MirrorRole> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"PS_MIRROR_PBR_MATERIAL_") {
        Some(MirrorRole::Pbr)
    } else if has(b"ps_mirror_volumetric_scattering_transmittance") {
        Some(MirrorRole::Fog)
    } else {
        None
    }
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if alpha() > 0.0 && has(b"CS_SpatialFilterAlpha") {
        Some(Role::Alpha)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else if has(b"LightMixOutputCS_Scene_") {
        Some(Role::LightMix)
    } else {
        None
    }
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME) && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit) && w[NAME.len() + 8] == b'_'
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
/// Extra light layers written by `CS_ScreenProbes_TemporalResolve` for pixels
/// with material flag bits 2 and 3 (rough specular / subsurface / hair):
/// four packed RGB9E5 (`R32_UINT`) UAVs and one `R11G11B10_FLOAT` UAV.
pub(crate) const RESOLVE_AUX_U32: [(u8, u32); 4] = [(1, 152), (1, 160), (1, 168), (1, 200)];
pub(crate) const RESOLVE_AUX_F3: (u8, u32) = (1, 192);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where `CS_SpatialFilterAlpha` writes the light of transparent surfaces and
/// particles (a volume of R11G11B10).
pub(crate) const ALPHA: (u8, u32) = (1, 24);
/// Where the miss program writes the reflected light (R11G11B10, half the
/// picture's size) and where it reads the depth it is given (a 32-bit depth
/// of the picture's size).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;
/// Table bindings of `LightMixOutputCS_Scene_Emitters` and
/// `LightMixOutputCS_Scene_Lights` (identical root layout in both variants).
pub(crate) const LIGHTMIX_EXPOSURE: (u8, u32) = (0, 784);
pub(crate) const LIGHTMIX_LIST_A_IN: (u8, u32) = (1, 16);
pub(crate) const LIGHTMIX_COUNTS: (u8, u32) = (1, 24);
pub(crate) const LIGHTMIX_LIST_B_IN: (u8, u32) = (1, 32);
pub(crate) const LIGHTMIX_LIST_B_OUT: (u8, u32) = (1, 40);
pub(crate) const LIGHTMIX_LIST_A_OUT: (u8, u32) = (1, 48);
pub(crate) const LIGHTMIX_PARAMS: (u8, u32) = (1, 72);
/// Flag bit in the 128-byte `LightMixOutputCS` input entry (offset `64`)
/// selecting IrradianceCache auto-brightness modulation.
pub(crate) const LIGHTMIX_FLAG_IRRADIANCE_AUTO: u32 = 0x100;
/// Table bindings of `PS_MIRROR_PBR_MATERIAL_*` for mirror G-Buffer albedo
/// (`R8G8B8A8_UNORM_SRGB`) and mirror depth (`R32_FLOAT_X8X24_TYPELESS`).
pub(crate) const MIRROR_ALBEDO: (u8, u32) = (0, 584);
pub(crate) const MIRROR_DEPTH: (u8, u32) = (0, 880);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(val) = std::env::var("LARP_AMBIENT") {
            return parse(&val);
        }
        if !crate::rt::on() {
            tracing::info!(
                "ambient fallback: enabled automatically at 0.72 (once=0, hold=0.45, floor={}, alpha=0.5, air_room=1, aside=1; set LARP_AMBIENT=0 to disable)",
                floor_level()
            );
            return Set::Estimate(0.72);
        }
        Set::Off
    })
}

/// Whether the stand-in runs after the title's program of `role`: set, and
/// the title's rays find nothing; or, with them, the band asked for, the
/// estimate on and the program one of the diffuse light's ([`runs`]). With
/// no stand-in set the builder is not asked (asking it can make its
/// pipelines).
pub(crate) fn on(role: Role) -> bool {
    if role == Role::LightMix {
        return !crate::rt::on() && emitters_scale().is_some();
    }
    let set = set();
    if set == Set::Off && specular().is_none() {
        return false;
    }
    let builder = crate::rt::on();
    runs(role, true, matches!(set, Set::Estimate(_)), builder, builder && band_now().is_some())
}

/// `LARP_AMBIENT_ONLY`:
/// - `1`: skips `CS_ScreenProbes_TemporalResolve` and replaces its diffuse light directly.
/// - `overwrite` / `2`: lets `CS_ScreenProbes_TemporalResolve` run (so all 7+ UAVs stay
///   initialized without fireflies) and then cleanly overwrites `light[p]` with the
///   screen-space GI stand-in (`replace_only=1`), discarding broken non-RT sky-miss speckles.
/// - `fast` / `zero` / `3`: zero-clears all auxiliary 2D UAVs of `CS_ScreenProbes_TemporalResolve`
///   with tiny compute passes (~0.06 ms), overwrites `light[p]` with the clean GI stand-in,
///   and skips `CS_ScreenProbes_TemporalResolve` (~1.0 ms saved with zero neon fireflies).
#[derive(Clone, Copy, PartialEq, Eq)]
enum OnlyMode {
    Off,
    SkipAndReplace,
    OverwriteAfter,
    ZeroAndReplace,
}

fn only_mode() -> OnlyMode {
    static MODE: OnceLock<OnlyMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_AMBIENT_ONLY").unwrap_or_default();
        let mode = match raw.trim().to_ascii_lowercase().as_str() {
            "1" => OnlyMode::SkipAndReplace,
            "2" | "overwrite" | "clean" => OnlyMode::OverwriteAfter,
            "3" | "fast" | "zero" => OnlyMode::ZeroAndReplace,
            _ => OnlyMode::Off,
        };
        match mode {
            OnlyMode::SkipAndReplace => tracing::info!("ambient fast-GI replace enabled (LARP_AMBIENT_ONLY=1)"),
            OnlyMode::OverwriteAfter => tracing::info!("ambient clean overwrite enabled (LARP_AMBIENT_ONLY=overwrite): discarding non-RT ScreenProbes speckles after resolve"),
            OnlyMode::ZeroAndReplace => tracing::info!("ambient zero-clear fast-GI replace enabled (LARP_AMBIENT_ONLY=fast): zeroing aux UAVs and skipping ScreenProbes TemporalResolve"),
            OnlyMode::Off => {}
        }
        mode
    })
}

pub(crate) fn replace_resolve() -> bool {
    only_mode() == OnlyMode::SkipAndReplace && !crate::rt::on() && set() != Set::Off
}

pub(crate) fn zero_replace_resolve() -> bool {
    only_mode() == OnlyMode::ZeroAndReplace && !crate::rt::on() && set() != Set::Off
}

/// True when the non-RT ambient stand-in is replacing/overwriting ScreenProbes
/// diffuse GI (`LARP_AMBIENT_ONLY` active and hardware RT is off), making upstream
/// screen-probe ray trace/filter/inject/spray compute passes dead work.
pub(crate) fn overwrites_probes() -> bool {
    overwrite_resolve()
}

fn overwrite_resolve() -> bool {
    only_mode() != OnlyMode::Off && !crate::rt::on() && set() != Set::Off
}

/// `LARP_AMBIENT_HYBRID=0` (opt-in): skips the 3 extra screen-space history-reprojection
/// ray-tracing passes (`link_history`, `trace_diffuse`, `snapshot`) on non-RT GPUs, keeping
/// only the fast directional harmonics stand-in.
fn hybrid_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = std::env::var("LARP_AMBIENT_HYBRID")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "0" | "off" | "OFF" | "false" | "FALSE"));
        if off {
            tracing::info!("ambient hybrid screen-space tracer disabled (LARP_AMBIENT_HYBRID=0)");
        }
        !off
    })
}

/// [`on`] from what it depends on: `any` stand-in set, the diffuse one an
/// `estimate`, the `builder` running, the `band` asked for. Frames where the
/// builder rests count as frames without rays, as for `LARP_AMBIENT`.
fn runs(role: Role, any: bool, estimate: bool, builder: bool, band: bool) -> bool {
    if builder {
        band && estimate && matches!(role, Role::Resolve | Role::Radiance)
    } else {
        any
    }
}

/// With ray tracing (`LARP_AMBIENT_RT=<least>,<most>`; unset: off, the
/// title's own light whenever the builder runs): the diffuse light the
/// title's resolve leaves is kept between `least` and `most` times the
/// estimate, its detail inside the band, its swings and black rooms not.
/// The estimate is `LARP_AMBIENT`'s share (`darner play` sets 0.8): with
/// it unset or a constant, the band does nothing, and says so once.
/// (77137b9's third field, a share of its own, is not taken.)
#[derive(Clone, Copy, PartialEq, Debug)]
struct Band {
    least: f32,
    most: f32,
}

/// What `LARP_AMBIENT_RT` is when only `LARP_AB` names it.
#[cfg(feature = "diagnostics")]
const BAND: Band = Band { least: 0.7, most: 1.5 };

fn parse_band(set: &str) -> Option<Band> {
    let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0));
    let least = parts.next().flatten()?;
    // The top is never under the floor; a missing top is four times, as without rays.
    let most = parts.next().flatten().unwrap_or(4.0).max(least).max(1e-3);
    Some(Band { least, most })
}

fn rt_band() -> Option<Band> {
    static SET: OnceLock<Option<Band>> = OnceLock::new();
    *SET.get_or_init(|| {
        let text = std::env::var("LARP_AMBIENT_RT").ok()?;
        let Some(band) = parse_band(&text) else {
            tracing::warn!(set = %text, "LARP_AMBIENT_RT is not <least>,<most>: no band");
            return None;
        };
        if !matches!(set(), Set::Estimate(_)) {
            tracing::warn!("LARP_AMBIENT_RT needs LARP_AMBIENT=<share> (the estimate): no band");
            return None;
        }
        if text.split(',').count() > 2 {
            tracing::warn!(set = %text, "LARP_AMBIENT_RT: only <least>,<most> are taken");
        }
        tracing::info!(least = band.least, most = band.most, "the stand-in keeps the traced indirect light in a band (LARP_AMBIENT_RT)");
        Some(band)
    })
}

/// The band now: with `LARP_AB` naming `LARP_AMBIENT_RT` (diagnostics
/// builds), on and off while the title runs, at its value or 0.7,1.5.
fn band_now() -> Option<Band> {
    rt_band()
}

/// The multiples of the estimate the title's leftover light is kept
/// between ([`bounds_of`]).
/// `LARP_AMBIENT_HOLD=<share>` (0 to 0.9; unset or 0: off): how much of a
/// point's light comes from the room's slow mean instead of what is on screen
/// now (0.2 without it), with the mean falling four times slower than it
/// rises. For rooms that go dark when their lamp leaves the view (#305).
fn hold() -> f32 {
    static HOLD: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *HOLD.get_or_init(|| {
        let share = match std::env::var("LARP_AMBIENT_HOLD") {
            Ok(v) => v.trim().parse::<f32>().ok().unwrap_or(0.0),
            Err(_) if !crate::rt::on() => 0.45,
            Err(_) => 0.0,
        };
        let share = if share.is_finite() { share.clamp(0.0, 0.9) } else { 0.0 };
        if share > 0.0 {
            tracing::info!(share, "the stand-in holds the room's light (LARP_AMBIENT_HOLD)");
        }
        share
    })
}

/// The slow mean's share of a point's light, and how fast that mean falls
/// against how fast it rises (without [`hold`]: 0.2, and the same).
fn held_now() -> [f32; 2] {
    let share = hold();
    let (share, fall) = if share > 0.0 { (share, 0.25) } else { (0.2, 1.0) };
    let share = if memory_on() { share.max(0.7) } else { share };
    [share, fall]
}

/// The most a lamp's strongest channel counts for, and the share of a cell's
/// light that is this frame's (`LARP_AMBIENT_STEADY=0`: the limit by luminance
/// and all of it, as before: coloured signs then flash over the whole street).
fn steady_now() -> [f32; 2] {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| !std::env::var("LARP_AMBIENT_STEADY").is_ok_and(|v| matches!(v.trim(), "0" | "off")));
    let (lamp, settle): (f32, f32) = if on { (20.0, 0.15) } else { (0.0, 1.0) };
    [lamp, settle.clamp(0.01, 1.0)]
}

/// Whether the room's light remembers what the camera saw around it
/// (`LARP_AMBIENT_MEMORY=0`: the mean of the picture only, as before: the
/// street then turns bright and blue when the sky comes into view, dark when
/// the camera looks down, and flares when a lamp or a lit window does).
fn memory_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARP_AMBIENT_MEMORY").is_ok_and(|v| matches!(v.trim(), "0" | "off")))
}

/// How fast a part in view is renewed, how many times the room's light a
/// point's may be (either way), and how many times it a lamp counts for.
fn memory_now() -> [f32; 3] {
    let [memory, span, glare]: [f32; 3] = if memory_on() { [0.15, 1.6, 16.0] } else { [0.0; 3] };
    [
        memory.clamp(0.0, 1.0),
        span,
        glare,
    ]
}

fn parse_positive_cap(s: &str) -> Option<f32> {
    let s = s.trim();
    if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return None;
    }
    s.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// `LARP_AMBIENT_CAP=<most>`: upper bound multiple of the scene estimate in the
/// main diffuse probe layer (`s1+176`) when ray tracing is off (default `1.5`;
/// was `4.0`, which allowed 4x unoccluded sky-miss spikes in shaded doorways).
fn nort_cap() -> f32 {
    static CAP: OnceLock<f32> = OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_AMBIENT_CAP") {
            return parse_positive_cap(&v).unwrap_or(4.0).clamp(1.0, 16.0);
        }
        1.5
    })
}

/// `LARP_AMBIENT_AUX_CAP=<K>`: proportional luminance cap (multiple of the
/// corrected diffuse probe `s1+176`) on the five auxiliary light UAVs written
/// by `CS_ScreenProbes_TemporalResolve` (`s1+152, 160, 168, 200` RGB9E5 and
/// `s1+192` R11G11B10) when ray tracing is off. Defaults to `1.0` on non-RT
/// GPUs (`0`/`off` disables). Preserves outdoor rough specular/subsurface
/// bit-for-bit where `luma <= K * luma(light)` while eliminating doorway
/// sky-miss white rim-glow on characters.
fn aux_cap() -> Option<f32> {
    static CAP: OnceLock<Option<f32>> = OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_AMBIENT_AUX_CAP") {
            return parse_positive_cap(&v).map(|k| k.clamp(0.1, 16.0));
        }
        if !crate::rt::on() { Some(1.0) } else { None }
    })
}

pub(crate) fn aux_cap_on() -> bool {
    aux_cap().is_some()
}

/// `LARP_AMBIENT_EMITTERS=<K>`: incident-irradiance scale (`E_est = K / exposure`)
/// used by the non-RT exposure-adaptive floor after `LightMixOutputCS_Scene_*`
/// (Issue #16). With RT off, `CS_IrradianceCache` probes decay to zero indoors
/// over ~5-8s, collapsing auto-brightness emitters (such as the player's phone
/// screen) to the curve minimum `0.0002` (~11,000x dimmer than outdoors).
/// Defaults to `1.0` when RT is off (`0`/`off` disables; always off with RT on).
pub(crate) fn emitters_scale() -> Option<f32> {
    static SCALE: OnceLock<Option<f32>> = OnceLock::new();
    *SCALE.get_or_init(|| {
        if crate::rt::on() {
            return None;
        }
        if let Ok(v) = std::env::var("LARP_AMBIENT_EMITTERS") {
            return parse_positive_cap(&v).map(|k| k.clamp(0.05, 16.0));
        }
        Some(1.0)
    })
}

/// `LARP_AMBIENT_MIRROR=<scale>`: ambient irradiance multiplier for the planar
/// mirror reflection lighting pass when hardware ray tracing is off. Defaults
/// to `1.0` when RT is off (`0`/`off` disables; always off with RT on).
fn mirror_scale() -> Option<f32> {
    static SCALE: OnceLock<Option<f32>> = OnceLock::new();
    *SCALE.get_or_init(|| {
        if crate::rt::on() {
            return None;
        }
        if let Ok(v) = std::env::var("LARP_AMBIENT_MIRROR") {
            return parse_positive_cap(&v).map(|k| k.clamp(0.05, 8.0));
        }
        Some(1.0)
    })
}

pub(crate) fn mirror_on() -> bool {
    !crate::rt::on() && mirror_scale().is_some() && set() != Set::Off
}

fn bounds() -> (f32, f32) {
    match band_now() {
        Some(band) => bounds_of(Some(band), crate::rt::on()),
        None if !crate::rt::on() => (1.0, nort_cap()),
        None => bounds_of(None, false),
    }
}

/// With rays and a band, the band's; else at least the estimate and at most
/// four times it.
fn bounds_of(band: Option<Band>, builder: bool) -> (f32, f32) {
    match band {
        Some(b) if builder => (b.least, b.most),
        _ => (1.0, 4.0),
    }
}

/// `LARP_AMBIENT_SPECULAR=<share>[,<sky>]`: reflections whose rays found
/// nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than the estimate. Unset or 0: the
/// title's sky.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut parts = set.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

/// Whether the reflection stand-in is asked for (`LARP_AMBIENT_SPECULAR`): only then does
/// anything follow a dispatch of the miss program.
pub(crate) fn specular_on() -> bool {
    specular().is_some()
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(val) = std::env::var("LARP_AMBIENT_SPECULAR") {
            return parse_specular(&val);
        }
        if !crate::rt::on() {
            tracing::info!(
                "ambient specular fallback: enabled automatically at 0.75,0.0 (fill=1; set LARP_AMBIENT_SPECULAR=0 to disable)"
            );
            return Some(Specular { share: 0.75, sky: 0.0 });
        }
        None
    })
}

/// `LARP_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too.
///
/// The light the visible surfaces send out (the estimate's source) is that of
/// the frame before, which the stand-in had raised: its own light comes back
/// to it, reflected. With a share `level` of what surfaces send out, and
/// surfaces sending out a share `a` of the light they get (`e` their own),
/// the light settles at `level * e / (1 - level * a)` instead of
/// `level * (a * l + e)`: at 0.8 and walls that send out 0.6, 1.9 times
/// one bounce, more near pale surfaces and lamps (the overexposed rooms).
/// With this switch the raise notes, at the 25 places of each cell that the
/// next keep reads, which share of the light there is the title's own; the
/// keep counts each place's light by that share. Light that is the
/// surface's own (lamps) is counted down as well where the stand-in raised
/// it: shortcut, no albedo to tell the two apart.
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// The most the air scatters, as a multiple of the light around
/// (`LARP_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(set) = std::env::var("LARP_AMBIENT_AIR") {
            return set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0);
        }
        if !crate::rt::on() { 1.0 } else { 0.0 }
    })
}

/// The most light transparent surfaces and particles get from their volume,
/// as a multiple of the light around (`LARP_AMBIENT_ALPHA=<multiple>`;
/// unset: 1, on; 0: what the title has; [`Role::Alpha`]).
fn alpha() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(set) = std::env::var("LARP_AMBIENT_ALPHA") {
            return alpha_from(&set);
        }
        if !crate::rt::on() { 0.5 } else { 1.0 }
    })
}

/// [`alpha`] from its setting: a finite multiple over 0, else 0 (off).
fn alpha_from(set: &str) -> f32 {
    set.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// Opt-in chromatic probe-garbage scrub (`LARP_AMBIENT_CHROMA_SCRUB=1`; off
/// by default): drops acid-green and electric-cyan spikes left by unbuilt or
/// stale screen probes on thin foliage edges while preserving neutral daylight,
/// blue sky, coastal/deep water tones, warm lighting, and natural foliage
/// bounce.
fn chroma_scrub() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| chroma_scrub_for(std::env::var_os("LARP_AMBIENT_CHROMA_SCRUB").as_deref()))
}

fn chroma_scrub_for(env: Option<&std::ffi::OsStr>) -> bool {
    env.is_some_and(|v| v == "1")
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("LARP_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=48, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    uint chroma_scrub;
    float least;
    uint hybrid;
    uint frame_lo;
    uint frame_hi; uint camera_valid; float camera_near; float camera_tan;
    float4 camera_right; float4 camera_up; float4 camera_forward; float4 camera_at;
    float camera_far; float camera_aspect; uint replace_only; float held;
    float fall; float lamp; float settle; float memory;
    float span; float glare; float spare0; float spare1;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, from SHARES on the share of the title's own
// light at each of the 25 places of a cell the keep reads (x; y: written).
#define SHARES (2 * CELLS + 1)
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction, followed by
// the readiness element and cached per-probe linear depths (`POINTS_Z`) written by
// `gather` so `raise` and `reflect_light` skip 4 scattered full-res depth reads/pixel.
RWStructuredBuffer<float4> points : register(u2);
#define POINTS_READY (PX * PY * 3)
#define POINTS_Z (POINTS_READY + 1)
#define HX 320
#define HY 180
#define TX 80
#define TY 45
#define SNAP_META (SHARES + 25 * CELLS)
#define HIST_META (SNAP_META + 6)
#define SNAP_DEPTH (HIST_META + 6)
#define HIST_DEPTH (SNAP_DEPTH + HX * HY)
#define TRACE (HIST_DEPTH + HX * HY)
// The light of 64 equal parts of the sphere around the camera (4 heights, 16
// ways round; `a`: seen), then where the camera was.
#define AROUND (TRACE + TX * TY)
#define AROUND_AT (AROUND + 64)

uint2 probe_grid() {
    return hybrid != 0 ? uint2(TX, TY) : uint2(PX, PY);
}

uint2 ready_grid() {
    float2 g = points[POINTS_READY].yz;
    return all(g == float2(TX, TY)) ? uint2(TX, TY) : uint2(PX, PY);
}

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
// `LARP_AMBIENT_HOLD` (#305): the slow mean's share of a point's light (0:
// the old 0.2), and the mean falls four times slower than it rises, so a lamp
// leaving the view no longer darkens the room at once.
#ifndef HOLD
#define HOLD 0.0
#endif
// (held and fall are HOLD and the fall's share of the rise, [`held_now`].)
#define MEAN_SHARE held

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

// Fast hoisted variants of `seen` with precomputed screen-to-view linear factors.
float seen_z_fast(int2 p, int2 max_p) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), max_p), 0));
    return min(near / max(d, 1e-7), 1000.0);
}

float3 seen_fast(int2 p, int2 max_p, float2 xy_scale, float2 xy_bias) {
    float z = seen_z_fast(p, max_p);
    float2 xy = (float2(p) * xy_scale + xy_bias) * z;
    return float3(xy, z);
}


bool finite1(float v) { return (asuint(v) & 0x7f800000u) != 0x7f800000u; }
bool finite3(float3 v) { return all((asuint(v) & 0x7f800000u) != 0x7f800000u); }
bool finite4(float4 v) { return all((asuint(v) & 0x7f800000u) != 0x7f800000u); }

float top3(float3 v) { return max(max(v.r, v.g), v.b); }

// A point's light kept within `span` times the room's either way: the sky, a
// lamp or a sign coming into view must not relight the whole street. By the
// strongest channel above, and with the room's own light added below, so that
// no colour is made stronger.
float3 near_room(float3 c, float3 room) {
    if (span <= 0.0) return c;
    float r = dot(room, LUMA);
    if (!(r > 1e-6)) return c;
    float most_of = span * top3(room);
    float top = top3(c);
    if (top > most_of) c *= most_of / top;
    float lack = r / span - dot(c, LUMA);
    return lack > 0.0 ? c + room * (lack / r) : c;
}

float camera_z(float d, float n, float f) {
    return min(n * f / max(n + saturate(d) * (f - n), 1e-6), 1000.0);
}

float3 camera_seen(int2 p) {
    float2 size = float2(width, height);
    p = clamp(p, int2(0, 0), int2(size) - 1);
    float d = depth.Load(int3(p, 0));
    if (!finite1(d) || d < 0.0 || d > 1.0) return float3(0.0, 0.0, 1000.0);
    float z = camera_z(d, camera_near, camera_far);
    float2 uv = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(uv.x * camera_tan * camera_aspect * z, -uv.y * camera_tan * z, z);
}

bool history_valid() {
    float4 h = cells[HIST_META];
    uint old_lo = asuint(h.x), old_hi = asuint(h.y);
    bool adjacent = old_lo == 0xffffffffu ? frame_lo == 0 && frame_hi == old_hi + 1
                                        : frame_lo == old_lo + 1 && frame_hi == old_hi;
    float4 projection = cells[HIST_META + 1];
    return camera_valid != 0 && h.z == 1.0 && adjacent &&
        abs(projection.z - camera_aspect) < 0.02 * camera_aspect &&
        abs(projection.x - camera_tan) < 0.2 * camera_tan &&
        dot(cells[HIST_META + 4].xyz, camera_forward.xyz) > 0.5 &&
        length(cells[HIST_META + 5].xyz - camera_at.xyz) < 15.0;
}

#ifdef SNAPSHOT
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void snapshot(uint3 id : SV_DispatchThreadID) {
    if (id.x >= HX || id.y >= HY) return;
    if (id.x == 0 && id.y == 0) {
        cells[SNAP_META] = float4(asfloat(frame_lo), asfloat(frame_hi), float(camera_valid), camera_near);
        cells[SNAP_META + 1] = float4(camera_tan, camera_far, camera_aspect, 0);
        cells[SNAP_META + 2] = camera_right;
        cells[SNAP_META + 3] = camera_up;
        cells[SNAP_META + 4] = camera_forward;
        cells[SNAP_META + 5] = camera_at;
    }
    if (camera_valid == 0) return;
    int2 p = int2((float2(id.xy) + 0.5) / float2(HX, HY) * float2(width, height));
    float z = camera_seen(p).z;
    cells[SNAP_DEPTH + id.y * HX + id.x] = float4(z, 0, 0, 0);
}
#endif

#ifdef LINK_HISTORY
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void link_history(uint3 id : SV_DispatchThreadID) {
    if (id.x >= HX || id.y >= HY) return;
    float4 saved = cells[SNAP_META];
    float4 proj = cells[SNAP_META + 1];
    bool valid = camera_valid != 0 && saved.z == 1.0 &&
        asuint(saved.x) == frame_lo && asuint(saved.y) == frame_hi &&
        abs(saved.w - camera_near) < 1e-4 &&
        all(abs(proj.xyz - float3(camera_tan, camera_far, camera_aspect)) < 1e-3) &&
        all(abs(cells[SNAP_META + 2].xyz - camera_right.xyz) < 1e-4) &&
        all(abs(cells[SNAP_META + 3].xyz - camera_up.xyz) < 1e-4) &&
        all(abs(cells[SNAP_META + 4].xyz - camera_forward.xyz) < 1e-4) &&
        all(abs(cells[SNAP_META + 5].xyz - camera_at.xyz) < 1e-3);
    if (id.x == 0 && id.y == 0) {
        cells[HIST_META] = float4(saved.xy, valid ? 1.0 : 0.0, saved.w);
        for (uint i = 1; i < 6; ++i) cells[HIST_META + i] = cells[SNAP_META + i];
    }
    if (valid) cells[HIST_DEPTH + id.y * HX + id.x] = cells[SNAP_DEPTH + id.y * HX + id.x];
}
#endif

#ifdef TRACE_DIFFUSE
float3 camera_normal(int2 p, float3 c) {
    float3 l = camera_seen(p + int2(-1, 0));
    float3 r = camera_seen(p + int2(1, 0));
    float3 u = camera_seen(p + int2(0, -1));
    float3 d = camera_seen(p + int2(0, 1));
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    return dot(n, c) > 0.0 ? -n : n;
}

float4 trace_hit(float3 origin, float3 ray, float first,
                 float3 old_right, float3 old_up, float3 old_forward, float3 old_at,
                 float2 old_projection) {
    float prev_gap = -1e4;
    float t = first;
    [loop]
    for (uint k = 0; k < 20; ++k) {
        float3 q = origin + ray * t;
        if (q.z <= 0.01 || t >= 20.0) break;
        float2 uv = float2(q.x / (q.z * camera_tan * camera_aspect),
                          -q.y / (q.z * camera_tan)) * 0.5 + 0.5;
        if (any(uv < 0.0) || any(uv >= 1.0)) break;
        int2 texel = min(int2(uv * float2(width, height)), int2(width, height) - 1);
        float3 surface = camera_seen(texel);
        float gap = q.z - surface.z;
        float bias = 0.025 + 0.008 * q.z;
        float thickness = 0.10 + 0.025 * q.z;
        if (k > 0 && surface.z < 400.0 && prev_gap < -bias && gap >= -bias && gap < thickness) {
            float3 world = camera_at.xyz + surface.x * camera_right.xyz +
                           surface.y * camera_up.xyz + surface.z * camera_forward.xyz - old_at;
            float3 old = float3(dot(world, old_right), dot(world, old_up), dot(world, old_forward));
            if (old.z <= 0.01 || !finite3(old)) return 0;
            float2 old_uv = float2(old.x / (old.z * old_projection.x * old_projection.y),
                                  -old.y / (old.z * old_projection.x)) * 0.5 + 0.5;
            if (any(old_uv < 0.0) || any(old_uv >= 1.0)) return 0;
            uint2 old_texel = min(uint2(old_uv * float2(HX, HY)), uint2(HX-1, HY-1));
            float old_z = cells[HIST_DEPTH + old_texel.y * HX + old_texel.x].x;
            if (!finite1(old_z) || old_z <= 0 || old_z >= 1000 ||
                abs(old_z - old.z) >= 0.05 + 0.035 * old.z) return 0;
            uint2 cell = min(uint2(old_uv * float2(CX, CY)), uint2(CX-1, CY-1));
            float3 rgb = cells[cell.y * CX + cell.x].rgb;
            if (!finite3(rgb)) return 0;
            return float4(max(rgb, 0.0), 1.0);
        }
        if (gap > thickness) break;
        prev_gap = gap;
        t *= 1.35;
    }
    return 0;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void trace_diffuse(uint3 id : SV_DispatchThreadID) {
    if (id.x >= TX || id.y >= TY) return;
    uint at = TRACE + id.y * TX + id.x;
    if (!history_valid() || cells[CELLS].a == 0.0) {
        cells[at] = 0;
        return;
    }
    int2 p = int2((float2(id.xy) + 0.5) / float2(TX, TY) * float2(width, height));
    float3 c = camera_seen(p);
    if (c.z >= 400.0 || !finite3(c)) {
        cells[at] = 0;
        return;
    }
    float3 n = camera_normal(p, c);
    if (!finite3(n)) {
        cells[at] = 0;
        return;
    }
    float3 axis = abs(n.y) > 0.9 ? float3(1, 0, 0) : float3(0, 1, 0);
    float3 tangent = normalize(cross(axis, n));
    float3 bitangent = cross(n, tangent);
    float3 origin = c + n * max(0.025, 0.006 * c.z);
    float3 old_right = cells[HIST_META + 2].xyz;
    float3 old_up = cells[HIST_META + 3].xyz;
    float3 old_forward = cells[HIST_META + 4].xyz;
    float3 old_at = cells[HIST_META + 5].xyz;
    float2 old_projection = cells[HIST_META + 1].xz;
    float4 sum = 0;
    [loop]
    for (uint i = 0; i < 24; ++i) {
        float rr = (float(i) + 0.5) / 24.0;
        float si, co;
        sincos(float(i) * 2.399963, si, co);
        float3 ray = sqrt(rr) * (co * tangent + si * bitangent) + sqrt(1.0 - rr) * n;
        sum += trace_hit(origin, ray, max(0.05, 0.015 * c.z),
                         old_right, old_up, old_forward, old_at, old_projection);
    }
    cells[at] = sum / 24.0;
}
#endif

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    float4 scene = cells[CELLS];
    float held_to = glare > 0.0 && scene.a != 0.0 && finite3(scene.rgb) ? clamp(glare * top3(scene.rgb), min(0.25, lamp), lamp) : lamp;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        float3 c = 0;
        // With `lamp`, every texel of the place is read (a lamp one texel wide
        // between two places came and went as the view moved), and a colour is
        // held to its strongest channel: by luminance a red lamp passed 5 times
        // over the limit and a blue one 14 times, and tinted the whole street.
        // And to `glare` times the scene's own light: at night a white street
        // lamp counted as much as a sunlit wall.
        uint n = lamp > 0.0 ? 2 : 1;
        for (uint j = 0; j < n; j++) for (uint i = 0; i < n; i++) {
            float2 in_place = (float2(i, j) + 0.5) / float(n);
            uint2 p = uint2((float2(at.xy) + (float2(x, y) + in_place) / 5.0) * float2(w, h) / float2(CX, CY));
            float3 one = max(radiance[p], 0.0);
            one = any(isnan(one)) || any(isinf(one)) ? 0.0 : one;
            // Lamps and glints count, but not for everything.
            one /= max(1.0, lamp > 0.0 ? top3(one) / held_to : dot(one, LUMA) / 20.0);
            c += one / float(n * n);
        }
        // Not the stand-in's own light, reflected (`once`).
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    // A sign entering the view lights the street over some frames, not in one.
    float3 now = sum / 25.0;
    float4 was = cells[at.y * CX + at.x];
    bool kept = cells[CELLS].a != 0.0 && was.a == 1.0 && finite3(was.rgb);
    cells[at.y * CX + at.x] = float4(kept ? lerp(was.rgb, now, settle) : now, 1.0);
}
groupshared float3 sh_mean[64];
groupshared float4 sh_around[64];
groupshared float3 sh_light[64];
groupshared uint sh_part[64];

// Which of the 64 parts of the sphere a cell of the picture is seen in.
uint part_of(uint i) {
    float2 ndc = float2((float(i % CX) + 0.5) / CX * 2.0 - 1.0, 1.0 - (float(i / CX) + 0.5) / CY * 2.0);
    float3 d = normalize(camera_right.xyz * (ndc.x * camera_tan * camera_aspect) + camera_up.xyz * (ndc.y * camera_tan) + camera_forward.xyz);
    uint high = min(uint(saturate(d.z * 0.5 + 0.5) * 4.0), 3u);
    uint way = min(uint(frac(atan2(d.y, d.x) / 6.2831853 + 1.0) * 16.0), 15u);
    return high * 16 + way;
}

// The room's light with a memory of where it comes from: only the parts of the
// sphere in view are renewed, so turning the camera to the sky or to the ground
// no longer changes the light everything stands in. A part out of view goes
// over to the mean slowly, and a jump of the camera forgets them all.
void remember(uint tid) {
    float3 acc = 0;
    float seen_cells = 0;
    // CELLS = 2304 = 36 * 64: cooperate across the 64-thread group so `part_of`
    // (`normalize + atan2`) runs 2304 times total instead of 64 * 2304 = 147,456,
    // preserving the exact ascending cell summation order.
    [loop]
    for (uint tile = 0; tile < CELLS; tile += 64) {
        sh_light[tid] = cells[tile + tid].rgb;
        sh_part[tid] = part_of(tile + tid);
        GroupMemoryBarrierWithGroupSync();
        for (uint k = 0; k < 64; k++) {
            if (sh_part[k] == tid) { acc += sh_light[k]; seen_cells += 1.0; }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float4 at = cells[AROUND_AT];
    bool same_place = at.w == 1.0 && length(at.xyz - camera_at.xyz) < 15.0;
    float4 was = cells[AROUND + tid];
    if (!same_place || !finite4(was)) was = 0;
    float3 mine = seen_cells > 0.0 ? acc / seen_cells : 0.0;
    if (seen_cells >= 24.0 && finite3(mine)) {
        was = was.a == 0.0 ? float4(mine, 1.0) : float4(lerp(was.rgb, mine, memory * saturate(seen_cells / 200.0)), 1.0);
    } else if (was.a != 0.0 && cells[CELLS].a != 0.0) {
        was.rgb = lerp(was.rgb, cells[CELLS].rgb, 0.004);
    }
    cells[AROUND + tid] = was;
    sh_around[tid] = float4(was.rgb * was.a, was.a);
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0) {
        float4 all_of = 0;
        for (uint k = 0; k < 64; k++) all_of += sh_around[k];
        if (all_of.a > 0.0) {
            float3 now = all_of.rgb / all_of.a;
            float4 old = cells[CELLS];
            cells[CELLS] = float4(old.a > 0.0 && same_place && finite3(old.rgb) ? lerp(old.rgb, now, 0.1) : now, 1.0);
        }
        cells[AROUND_AT] = float4(camera_at.xyz, 1.0);
    }
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void mean(uint tid : SV_GroupIndex) {
    if (memory > 0.0 && camera_valid != 0) {
        remember(tid);
        return;
    }
    float3 acc = 0;
    for (uint i = tid; i < CELLS; i += 64) acc += cells[i].rgb;
    sh_mean[tid] = acc;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) sh_mean[tid] += sh_mean[tid + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0) {
        float4 was = cells[CELLS];
        float3 now = sh_mean[0] / CELLS;
        float rate = dot(now, LUMA) < dot(was.rgb, LUMA) ? min(follow * fall, 1.0) : follow;
        cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, rate) : now, 1.0);
    }
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
groupshared float4 sh_cpos[128];
groupshared float3 sh_clight[128];
[RootSignature(RS)]
[numthreads(16, 8, 1)]
void gather(uint3 at : SV_DispatchThreadID, uint tid : SV_GroupIndex) {
    // The CPU can record a keep ahead of a gather that executes first.
    uint2 grid = probe_grid();
    bool valid = (cells[CELLS].a != 0.0) && (at.x < grid.x && at.y < grid.y);
    float2 size = float2(width, height);
    float2 inv_size = 1.0 / size;
    int2 max_p = max(int2(int(width) - 1, int(height) - 1), int2(0, 0));
    float tan_x = tan_y * (size.x * inv_size.y);
    float2 xy_scale = float2(2.0 * tan_x * inv_size.x, -2.0 * tan_y * inv_size.y);
    float2 xy_bias = float2(tan_x * (inv_size.x - 1.0), tan_y * (1.0 - inv_size.y));
    float3 p = valid ? seen_fast(int2((float2(at.xy) + 0.5) * size / float2(grid)), max_p, xy_scale, xy_bias) : float3(0, 0, 1);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float r2_quarter = 0.25 * r2;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint tile = 0; tile < CELLS; tile += 128) {
        uint idx = tile + tid;
        sh_cpos[tid] = cells[CELLS + 1 + idx];
        sh_clight[tid] = cells[idx].rgb;
        GroupMemoryBarrierWithGroupSync();
        if (valid) {
            [unroll(4)]
            for (uint k = 0; k < 128; k++) {
                float4 c = sh_cpos[k];
                float3 L = sh_clight[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w * rcp(dd + r2);
                float3 wd = d * (w * rsqrt(dd + r2_quarter));
                whole += w;
                toward += wd;
                light += w * L;
                red += L.r * wd;
                green += L.g * wd;
                blue += L.b * wd;
            }
        }
        if (tile + 128 < CELLS) {
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (!valid) {
        if (at.x == 0 && at.y == 0) points[POINTS_READY] = 0;
        return;
    }
    whole = max(whole, 1e-6);
    float inv_whole = rcp(whole);
    light *= inv_whole;
    toward *= inv_whole;
    uint at0 = (at.y * grid.x + at.x) * 3;
    points[at0] = float4(red * inv_whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green * inv_whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue * inv_whole - light.b * toward, light.b);
    points[POINTS_Z + at.y * grid.x + at.x] = float4(p.z, 0.0, 0.0, 0.0);
    // The UAV barrier after this dispatch makes the points and flag visible together.
    if (at0 == 0) points[POINTS_READY] = float4(1, float2(grid), 0);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is). With AIR_ROOM
// (`LARP_AMBIENT_AIR_ROOM=1`, [`air_room_asked`]) the near air is held to the
// lesser of the room's light and the surface's in that direction, so a room
// mean raised by a menu, a lamp or the outdoors before cannot fill a dark
// interior with a milky veil (old GitHub #1395).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float4 room = cells[CELLS];
    if (room.a == 0.0) return;
    uint2 grid = ready_grid();
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(grid)), grid - 1);
    uint at0 = (q.y * grid.x + q.x) * 3;
    float3 seen_there = room.rgb;
    if (points[POINTS_READY].x > 0.0) {
        seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    }
    float far = float(at.z) / float(d);
#ifdef AIR_ROOM
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float room_luma = min(max(dot(room.rgb, LUMA), 0.0), seen_luma);
    float cap = air * lerp(room_luma, seen_luma, far);
#else
    float cap = air * lerp(dot(room.rgb, LUMA), dot(seen_there, LUMA), far);
#endif
    float3 c = scattered[at];
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
// Each texel of the reflections' image (half the picture's size): the light
// the points around send along the reflected direction, as `raise` takes it
// along the normal; `level` is the share, `constant` the share of the
// title's sky kept, made no brighter than that.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    if (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0) return;
    float2 size = float2(width, height);
    float2 inv_size = 1.0 / size;
    int2 max_p = max(int2(int(width) - 1, int(height) - 1), int2(0, 0));
    float tan_x = tan_y * (size.x * inv_size.y);
    float2 xy_scale = float2(2.0 * tan_x * inv_size.x, -2.0 * tan_y * inv_size.y);
    float2 xy_bias = float2(tan_x * (inv_size.x - 1.0), tan_y * (1.0 - inv_size.y));
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen_fast(p, max_p, xy_scale, xy_bias);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float3 l = seen_fast(p + int2(-1, 0), max_p, xy_scale, xy_bias);
    float3 r = seen_fast(p + int2(1, 0), max_p, xy_scale, xy_bias);
    float3 u = seen_fast(p + int2(0, -1), max_p, xy_scale, xy_bias);
    float3 d = seen_fast(p + int2(0, 1), max_p, xy_scale, xy_bias);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    uint2 grid = ready_grid();
    float2 g = (float2(p) + 0.5) * inv_size * float2(grid) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float inv_cz = 1.0 / c.z;
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    [unroll]
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(grid) - 1);
        uint qidx = q.y * grid.x + q.x;
        float z = points[POINTS_Z + qidx].x;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) * inv_cz);
        uint at0 = qidx * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    // Radiance from the first moments: three times the direction's share
    // for an even spread of directions, a little less for a smooth image.
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(near_room(found, cells[CELLS].rgb), cells[CELLS].rgb, MEAN_SHARE) * level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef BOUND
RWTexture2D<float3> reflected : register(u0);
// The same image where the scene's depth was not among the program's tables
// (no point, no normal, so no reflected direction): each texel takes the
// light the points around the surface seen there hold, whatever its
// direction, and the room's slow mean before any point was gathered.
// `level` and `constant` as above.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void bound_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 room = cells[CELLS];
    if (room.a == 0.0) return;
    float3 found = room.rgb;
    if (points[POINTS_READY].x > 0.0) {
        uint2 grid = ready_grid();
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(grid)), grid - 1);
        uint at0 = (q.y * grid.x + q.x) * 3;
        float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        found = lerp(near_room(seen_there, found), found, span > 0.0 ? MEAN_SHARE : 0.2);
    }
    found *= level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef RAISE
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
// Precomputed 12-tap Vogel spiral offsets: `(cos(i * 2.399963), sin(i * 2.399963)) * sqrt((i + 0.5) / 12.0)`
// eliminating 24 transcendental sin/cos + 12 sqrt calls per pixel in `raise`.
static const float2 RAISE_AO_TAPS[12] = {
    float2( 0.20412415,  0.00000000),
    float2(-0.26069921,  0.23882194),
    float2( 0.03990399, -0.45468781),
    float2( 0.32859484,  0.42859316),
    float2(-0.60301149, -0.10666367),
    float2( 0.57122462, -0.36336727),
    float2(-0.19106262,  0.71074731),
    float2(-0.36438013, -0.70158900),
    float2( 0.79055720,  0.28870858),
    float2(-0.82244178,  0.33949400),
    float2( 0.39646968, -0.84723774),
    float2( 0.29298481,  0.93407346),
};

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    float2 size = float2(width, height);
    float2 inv_size = 1.0 / size;
    int2 max_p = max(int2(int(width) - 1, int(height) - 1), int2(0, 0));
    float tan_x = tan_y * (size.x * inv_size.y);
    float2 xy_scale = float2(2.0 * tan_x * inv_size.x, -2.0 * tan_y * inv_size.y);
    float2 xy_bias = float2(tan_x * (inv_size.x - 1.0), tan_y * (1.0 - inv_size.y));
    int2 p = int2(at.xy);
    float3 c = seen_fast(p, max_p, xy_scale, xy_bias);
    float3 l = seen_fast(p + int2(-1, 0), max_p, xy_scale, xy_bias);
    float3 r = seen_fast(p + int2(1, 0), max_p, xy_scale, xy_bias);
    float3 u = seen_fast(p + int2(0, -1), max_p, xy_scale, xy_bias);
    float3 d = seen_fast(p + int2(0, 1), max_p, xy_scale, xy_bias);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        float sn, cs;
        sincos(noise * 6.2831853, sn, cs);
        float2 rot_x = float2(cs, sn) * px;
        float2 rot_y = float2(-sn, cs) * px;
        float bias = 0.004 * c.z + 0.005;
        float inv_r2 = 1.0 / (radius * radius);
        [unroll]
        for (int i = 0; i < N; i++) {
            float2 t = RAISE_AO_TAPS[i];
            float2 o = t.x * rot_x + t.y * rot_y;
            float3 v = seen_fast(p + int2(round(o)), max_p, xy_scale, xy_bias) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - bias;
            sum += max(over, 0.0) * rsqrt(vv + 1e-6) * saturate(1.0 - vv * inv_r2);
        }
        open = max(saturate(1.0 - strength * (2.0 / 12.0) * sum), 0.55);
    }
    open = isnan(open) || isinf(open) ? 1.0 : saturate(open);
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Preserve the title's light until a keep and gather have executed (unless replacing it).
    if (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0) {
        if (replace_only != 0) {
            light[p] = pack(float3(0.15, 0.145, 0.14) * open);
        }
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    uint2 grid = ready_grid();
    float2 grid_f = float2(grid);
    float inv_cz = 1.0 / c.z;
    float2 g = (float2(p) + 0.5) * inv_size * grid_f - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float4 traced = 0;
    float sum = 0;
    [unroll]
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(grid) - 1);
        uint qidx = q.y * grid.x + q.x;
        float z = points[POINTS_Z + qidx].x;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) * inv_cz);
        uint at0 = qidx * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        if (hybrid != 0 && all(grid == uint2(TX, TY))) traced += w * cells[TRACE + q.y * TX + q.x];
        sum += w;
    }
    float3 total_light = float3(sr.w, sg.w, sb.w) / sum;
    found = total_light + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * total_light, 2.5 * total_light);
    float3 room = cells[CELLS].rgb;
    room = any(isnan(room)) || any(isinf(room)) ? 0.0 : max(room, 0.0);
    found = lerp(near_room(found, room), room, MEAN_SHARE) * level * open;
    if (hybrid != 0 && all(grid == uint2(TX, TY))) {
        traced /= max(sum, 1e-6);
        if (finite4(traced)) {
            float confidence = saturate(traced.w);
            found = found * (1.0 - 0.5 * confidence) + 0.5 * max(traced.rgb, 0.0);
        }
    }
    // Indoor dark-scene safety floor: when no direct light/sun is visible on screen
    // (e.g., interior cutscene close-ups), screen-space radiance decays toward 0.
    // Keep a gentle room-tinted GI floor (modulated by depth AO `open`) so faces
    // and rooms never collapse to pitch black, while bright outdoors (found >> 1.0)
    // stays completely untouched.
    float3 floor_tint = float3(1.0, 0.96, 0.92);
    float room_luma = dot(room, LUMA);
    room_luma = isnan(room_luma) || isinf(room_luma) ? 0.0 : room_luma;
    if (room_luma > 1e-4) {
        float3 room_chroma = clamp(room / room_luma, 0.65, 1.45);
        floor_tint = lerp(floor_tint, room_chroma, 0.35);
    }
    // Minimal non-RT dark-cutscene safety floor: scales proportionally with
    // `room_luma` (capped at `FLOOR`, default 0.15) with a tiny 0.01 minimum so
    // pitch-black non-RT interior cutscenes never collapse to 0.0, while daytime,
    // indoor, and night lighting retain their scene-dependent variation.
    float adaptive_floor = (FLOOR > 0.0)
        ? min(FLOOR, max(min(FLOOR, 0.01), room_luma * 0.25))
        : 0.0;
    float3 floor_light = floor_tint * (adaptive_floor * open);
    found = (isnan(found) || isinf(found)) ? floor_light : max(found, floor_light);
    if (replace_only != 0) {
        light[p] = pack(found * least);
        return;
    }
    float3 was = unpack(light[p]);
    was = (isnan(was) || isinf(was)) ? 0.0 : max(was, 0.0);
    // Magenta/violet garbage the probes' memory held (green far under red and
    // blue): dropped, as VIctory-Belobug-AMD does (ambient.rs, "Filter magenta
    // garbage probes"). Seen on an RTX 5080 as a purple-blue glow on a lit
    // sheet of paper in the prison cell; not an AMD-only fault.
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    // And the bluer kind of it (blue over 2.5x green and over red): left as
    // a faint violet by the line above. The sky's light keeps green above
    // 0.4x blue, sunsets keep blue low, so neither is touched.
    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    if (chroma_scrub != 0) {
        // Opt-in chromatic probe-garbage scrub (`LARP_AMBIENT_CHROMA_SCRUB=1`):
        // acid-green (> 2.5x max(r, b)) and electric-cyan (r < 0.35 * min(g, b))
        // spikes left by unbuilt/stale screen probes on thin foliage edges.
        // Daylight, blue sky, coastal/deep water tones, warm sunset/lamp light,
        // and natural foliage bounce stay within these channel ratios.
        if (was.g > 2.5 * max(was.r, was.b) && was.g > 0.02) was = 0.0;
        if (was.r < 0.35 * min(was.g, was.b) && max(was.g, was.b) > 0.02) was = 0.0;
    }
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    float top = max(dot(found, LUMA) * most, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    // Never under `least` times the estimate (1 without rays; the band's with them).
    float3 now = max(was, found * least);
    light[p] = pack(now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own.
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

/// The passes' root constants (the `Set` cbuffer of [`SOURCE`]), and the
/// places in them of the band's top and floor (`most`, `least`).
const WORDS: usize = 48;
const MOST: usize = 9;
const LEAST: usize = 13;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS + 12 + 2 * 320 * 180 + 80 * 45 + 65) * 16;
// Includes the readiness element at POINTS_READY and cached per-probe linear depths at POINTS_Z.
const POINT_BYTES: u64 = (160 * 90 * 4 + 1) * 16;

/// `LARP_AMBIENT_AIR_ROOM=1` (off by default; read once, when the passes are made): the air
/// pass (`clear_air`, after the title's local-light inscattering volume) holds the air near the
/// camera to the lesser of the room's light and the light of the surface seen in that direction,
/// instead of the room's light alone. Without it, in a dark interior whose room mean is raised by a
/// menu's white text, a lamp or the outdoors of the last seconds, the near air may glow up to that
/// mean: a milky green veil over garages, bedrooms at night and the wardrobe and mod-shop menus with
/// ray tracing off (old GitHub issue #1395). Towards a bright window the cap still rises with the
/// distance to the window's light, so daylight haze and sunbeams outdoors stay. Port of
/// dheerajc8073's fork commit 23e8243c3, where it was unconditional.
/// Minimum indirect GI floor for non-RT dark cutscenes (`LARP_AMBIENT_FLOOR`;
/// defaults to 0.15 when ray tracing is off, scaled by scene luminance so
/// the floor varies with the estimated scene luminance).
fn floor_level() -> f32 {
    static FLOOR: OnceLock<f32> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_AMBIENT_FLOOR") {
            return v.trim().parse::<f32>().ok().filter(|x| x.is_finite() && *x >= 0.0).unwrap_or(0.0);
        }
        if !crate::rt::on() { 0.15 } else { 0.0 }
    })
}

fn air_room_asked() -> bool {
    match std::env::var_os("LARP_AMBIENT_AIR_ROOM") {
        Some(v) => v == "1",
        None => !crate::rt::on(),
    }
}

struct HybridPass {
    snapshot: ID3D12PipelineState,
    link: ID3D12PipelineState,
    trace: ID3D12PipelineState,
}

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    hybrid: Option<HybridPass>,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    /// `None`: it did not compile (the others stand all the same).
    bound: Option<ID3D12PipelineState>,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(
            &format!("#define {part}\n#define HOLD {:?}\n#define FLOOR {:?}\n{SOURCE}", hold(), floor_level()),
            entry,
            s!("cs_5_1"),
        )?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let hybrid = (|| -> windows::core::Result<HybridPass> {
        Ok(HybridPass {
            snapshot: pipeline("SNAPSHOT", s!("snapshot"))?,
            link: pipeline("LINK_HISTORY", s!("link_history"))?,
            trace: pipeline("TRACE_DIFFUSE", s!("trace_diffuse"))?,
        })
    })().inspect_err(|e| tracing::warn!(error = %e, "no history-aware diffuse light; keeping the legacy estimate")).ok();
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline(if air_room_asked() { "AIR\n#define AIR_ROOM" } else { "AIR" }, s!("clear_air"))?;
    let reflect = pipeline("REFLECT", s!("reflect_light"))?;
    let bound = pipeline("BOUND", s!("bound_light"))
        .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for reflections without the scene's depth"))
        .ok();
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        hybrid,
        raise,
        air,
        reflect,
        bound,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
    })
}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn build() -> Option<Pass> {
    let host = host()?;
    // Readiness starts at zero in fresh committed buffers.
    make(&host.device, |bytes| host.uav_buffer_now(bytes))
        .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
        .ok()
}

/// Whether the passes are made by a thread of ours and left out until they
/// are (`LARP_AMBIENT_ASIDE=1`). Made by the list thread that first wants
/// them, the seven creations took the driver as long as the title's own
/// pipelines in a run with an empty cache, tens of seconds; the list threads
/// behind it waited too, the submission they were translating stood at the
/// head of the line, and the present behind it with the title's thread in it
/// past the title's 30 s watchdog.
fn aside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_AMBIENT_ASIDE") {
        Ok(v) => v.trim() != "0",
        Err(_) => true,
    })
}

fn pass() -> Option<&'static Pass> {
    if !aside() {
        return PASS.get_or_init(build).as_ref();
    }
    static ASKED: std::sync::Once = std::sync::Once::new();
    ASKED.call_once(|| {
        let made = std::thread::Builder::new()
            .name("darner-ambient".into())
            .spawn(|| {
                let began = std::time::Instant::now();
                PASS.get_or_init(build);
                tracing::info!(
                    ms = began.elapsed().as_millis() as u64,
                    "the passes of the stand-in for the indirect light are made"
                );
            });
        if let Err(e) = made {
            tracing::warn!(error = %e, "no thread to make the stand-in for the indirect light");
            let _ = PASS.set(None);
        }
    });
    PASS.get()?.as_ref()
}

/// For the light of a mirror's view ([`crate::mirror`]): what the resolve's
/// stand-in gives a room, to be given to the mirror's view too. The cells
/// (their last one the slow mean of the light the picture sends out) and the
/// points (each colour's light at a place of the picture, in `w`), both
/// buffers in the unordered access state; the share of the estimate and the
/// constant. `None` while the stand-in is off or its passes are unavailable.
pub(crate) fn around() -> Option<(&'static ID3D12Resource, &'static ID3D12Resource, f32, f32)> {
    let (level, constant) = match set() {
        Set::Off => return None,
        Set::Estimate(level) => (level, 0.0),
        Set::Constant(level) => (0.0, level),
    };
    let pass = pass()?;
    Some((&pass.cells, &pass.points, level, constant))
}

/// Whether `CS_RayMiss` (`Role::Miss`) can be skipped on non-RT GPUs because
/// `ambient::without_depth` (`bound_light`) immediately overwrites 100% of `MISS_LIGHT`
/// (`sky == 0.0`, `fill_asked() == true`).
pub(crate) fn replace_miss() -> bool {
    !crate::rt::on()
        && only_mode() != OnlyMode::Off
        && fill_asked()
        && specular().is_some_and(|s| s.sky == 0.0)
}

fn uav_barrier(list: &HostList) {
    if crate::mesh_emu::precise_sync() {
        let g = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
            ),
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &g },
        };
        // SAFETY: an open list7; `g` outlives the Barrier call.
        unsafe { list.list7.Barrier(&[group]) };
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.list.ResourceBarrier(&[barrier]) };
}

fn parse_neutral(value: &str) -> Option<f32> {
    value.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).map(|v| v.min(2.0))
}

pub(crate) fn neutral_level() -> Option<f32> {
    static LEVEL: OnceLock<Option<f32>> = OnceLock::new();
    *LEVEL.get_or_init(|| parse_neutral(&std::env::var("LARP_PROBE_NEUTRAL").unwrap_or_default()))
}

fn neutral_image(role: Role, desc: &D3D12_RESOURCE_DESC) -> bool {
    role == Role::Resolve
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT
        && desc.SampleDesc.Count == 1
        && desc.DepthOrArraySize == 1
        && desc.Width > 0 && desc.Width <= u64::from(u32::MAX) && desc.Height > 0
}

/// A default UAV uses mip zero; explicit views must name a 2D R32_UINT
/// mip-zero colour plane so full-resource dispatch bounds are valid.
pub(crate) fn neutral_uav(words: Option<&[u32; 10]>) -> bool {
    words.is_none_or(|d| crate::resource::pc_format(d[0]) == 42 && d[1] == 4 && d[4] == 0 && d[5] == 0)
}

const NEUTRAL_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), DescriptorTable(UAV(u0))"
cbuffer Params : register(b0) { float level; uint width; uint height; };
RWTexture2D<uint> light : register(u0);
uint pack(float3 c) {
    float peak = max(c.r, max(c.g, c.b));
    int exponent = max(-16, int(floor(log2(max(peak, 1e-9))))) + 1;
    float scale = exp2(float(exponent - 9));
    uint3 m = uint3(floor(c / scale + 0.5));
    if (max(m.r, max(m.g, m.b)) > 511) {
        exponent++; scale *= 2; m = uint3(floor(c / scale + 0.5));
    }
    return (uint(exponent + 15) << 27) | m.r | (m.g << 9) | (m.b << 18);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void neutral(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    light[at.xy] = pack(float3(1.0, 0.98, 0.94) * level);
}
"#;

struct NeutralPass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

fn make_neutral(device: &ID3D12Device) -> windows::core::Result<NeutralPass> {
    let code = crate::host::compile(NEUTRAL_SOURCE, s!("neutral"), s!("cs_5_1"))?;
    // SAFETY: the shader contains its root signature; the code lives through creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        Ok(NeutralPass { root, pipeline: device.CreateComputePipelineState(&desc)? })
    }
}

struct ZeroPass {
    root: ID3D12RootSignature,
    u1: ID3D12PipelineState,
    f1: ID3D12PipelineState,
    f2: ID3D12PipelineState,
    f3: ID3D12PipelineState,
    f4: ID3D12PipelineState,
}

const ZERO_UAV_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(UAV(u0))"
cbuffer Params : register(b0) { uint width; uint height; };
#ifdef ZU1
RWTexture2D<uint> dst : register(u0);
[RootSignature(RS)] [numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) { if (at.x < width && at.y < height) dst[at.xy] = 0u; }
#endif
#ifdef ZF1
RWTexture2D<float> dst : register(u0);
[RootSignature(RS)] [numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) { if (at.x < width && at.y < height) dst[at.xy] = 0.0; }
#endif
#ifdef ZF2
RWTexture2D<float2> dst : register(u0);
[RootSignature(RS)] [numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) { if (at.x < width && at.y < height) dst[at.xy] = float2(0.0, 0.0); }
#endif
#ifdef ZF3
RWTexture2D<float3> dst : register(u0);
[RootSignature(RS)] [numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) { if (at.x < width && at.y < height) dst[at.xy] = float3(0.0, 0.0, 0.0); }
#endif
#ifdef ZF4
RWTexture2D<float4> dst : register(u0);
[RootSignature(RS)] [numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) { if (at.x < width && at.y < height) dst[at.xy] = float4(0.0, 0.0, 0.0, 0.0); }
#endif
"#;

fn make_zero_pass(device: &ID3D12Device) -> windows::core::Result<ZeroPass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut build = |def: &str| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {def}\n{ZERO_UAV_SOURCE}"), s!("main"), s!("cs_5_1"))?;
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let u1 = build("ZU1")?;
    let f1 = build("ZF1")?;
    let f2 = build("ZF2")?;
    let f3 = build("ZF3")?;
    let f4 = build("ZF4")?;
    Ok(ZeroPass { root: root.ok_or_else(windows::core::Error::empty)?, u1, f1, f2, f3, f4 })
}

#[derive(Clone, Copy)]
enum ZeroKind { U1, F1, F2, F3, F4 }

fn zero_kind(desc: &D3D12_RESOURCE_DESC) -> Option<ZeroKind> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
        || desc.Width > u64::from(u32::MAX)
    {
        return None;
    }
    match desc.Format {
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R8_UINT => Some(ZeroKind::U1),
        DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_R16_UNORM => Some(ZeroKind::F1),
        DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R8G8_UNORM => Some(ZeroKind::F2),
        DXGI_FORMAT_R11G11B10_FLOAT => Some(ZeroKind::F3),
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R32G32B32A32_FLOAT => Some(ZeroKind::F4),
        _ => None,
    }
}

struct AuxClampPass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

const AUX_CLAMP_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), DescriptorTable(UAV(u0)), DescriptorTable(UAV(u1)), DescriptorTable(UAV(u2)), DescriptorTable(UAV(u3)), DescriptorTable(UAV(u4)), DescriptorTable(UAV(u5))"
cbuffer Params : register(b0) { float cap; uint width; uint height; };
RWTexture2D<uint> light : register(u0);
RWTexture2D<uint> aux0 : register(u1);
RWTexture2D<uint> aux1 : register(u2);
RWTexture2D<uint> aux2 : register(u3);
RWTexture2D<uint> aux3 : register(u4);
RWTexture2D<float3> aux4 : register(u5);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
float3 unpack(uint v) {
    return float3(v & 511u, (v >> 9) & 511u, (v >> 18) & 511u) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
#define CLAMP_U(TEX) do { \
    uint raw = TEX[p]; \
    if (raw != 0u) { \
        float3 c = unpack(raw); \
        if (any(isnan(c)) || any(isinf(c))) { \
            TEX[p] = 0u; \
        } else { \
            float l = dot(c, LUMA); \
            if (l > top) { \
                TEX[p] = pack(c * (top / l)); \
            } \
        } \
    } \
} while (0)
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    uint2 p = at.xy;
    float3 base = unpack(light[p]);
    base = (any(isnan(base)) || any(isinf(base))) ? 0.0 : max(base, 0.0);
    float top = max(dot(base, LUMA) * cap, 1e-6);
    CLAMP_U(aux0);
    CLAMP_U(aux1);
    CLAMP_U(aux2);
    CLAMP_U(aux3);
    float3 c4 = aux4[p];
    if (any(isnan(c4)) || any(isinf(c4))) {
        aux4[p] = float3(0.0, 0.0, 0.0);
    } else {
        float l4 = dot(c4, LUMA);
        if (l4 > top) {
            aux4[p] = c4 * (top / l4);
        }
    }
}
"#;

fn make_aux_clamp_pass(device: &ID3D12Device) -> windows::core::Result<AuxClampPass> {
    let code = crate::host::compile(AUX_CLAMP_SOURCE, s!("main"), s!("cs_5_1"))?;
    // SAFETY: the shader contains its root signature; the code lives through creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        Ok(AuxClampPass { root, pipeline: device.CreateComputePipelineState(&desc)? })
    }
}

/// Proportionally clamps the five auxiliary light UAVs written by
/// `CS_ScreenProbes_TemporalResolve` (`s1+152, 160, 168, 200` RGB9E5 and
/// `s1+192` R11G11B10) to `LARP_AMBIENT_AUX_CAP * luma(light[p])` in a single
/// compute dispatch, keeping legitimate outdoor rough specular/subsurface
/// bit-for-bit untouched while removing non-RT doorway sky-miss white rim-glow.
pub(crate) fn clamp_aux_uavs(
    list: &HostList,
    size: [u32; 2],
    light: D3D12_GPU_DESCRIPTOR_HANDLE,
    aux_u32: [D3D12_GPU_DESCRIPTOR_HANDLE; 4],
    aux_f3: D3D12_GPU_DESCRIPTOR_HANDLE,
) -> bool {
    let Some(cap) = aux_cap() else {
        return false;
    };
    if size[0] == 0 || size[1] == 0 {
        return false;
    }
    static PASS: OnceLock<Option<AuxClampPass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        let host = host()?;
        make_aux_clamp_pass(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "ambient: aux clamp pass unavailable"))
            .ok()
    }) else {
        return false;
    };
    let words = [cap.to_bits(), size[0], size[1]];
    let l = &list.list;
    crate::cardzones::own(list, "layer: ambient aux clamp");
    // SAFETY: `ambient::after(Role::Resolve)` just finished with a UAV barrier
    // and left the title's view heap bound; all 6 UAV handles belong to live
    // textures of matching `size` from the same dispatch.
    unsafe {
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, 3, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, light);
        l.SetComputeRootDescriptorTable(2, aux_u32[0]);
        l.SetComputeRootDescriptorTable(3, aux_u32[1]);
        l.SetComputeRootDescriptorTable(4, aux_u32[2]);
        l.SetComputeRootDescriptorTable(5, aux_u32[3]);
        l.SetComputeRootDescriptorTable(6, aux_f3);
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        uav_barrier(list);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            cap,
            size = ?size,
            "ambient: proportional clamp on ScreenProbes aux light UAVs active (LARP_AMBIENT_AUX_CAP)"
        );
    });
    true
}

/// Compiled compute pass for [`lightmix_floor`].
struct LightMixPass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

/// An active `LightMixOutputCS_Scene_*` entry with `LIGHTMIX_FLAG_IRRADIANCE_AUTO`
/// (`flags & 0x100`) set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LightMixItem {
    /// Element index in `Uav s1+48` (`list_b = false`) or `Uav s1+40` (`list_b = true`).
    pub(crate) index: u32,
    pub(crate) list_b: bool,
    /// Nominal pre-curve base intensity (`offset 44` in the 128-byte input entry).
    pub(crate) base_intensity: f32,
}

/// Curve constants read from `Cbv s1+72` (`[s0, s1, s2, s3, s40]`) and raw UAV
/// byte shifts of `Uav s1+48` (`shift_a`) and `Uav s1+40` (`shift_b`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LightMixParams {
    pub(crate) s0: f32,
    pub(crate) s1: f32,
    pub(crate) s2: f32,
    pub(crate) s3: f32,
    pub(crate) s40: f32,
    pub(crate) shift_a: u32,
    pub(crate) shift_b: u32,
}

const LIGHTMIX_BATCH: usize = 16;

const LIGHTMIX_FLOOR_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=40, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), DescriptorTable(UAV(u1))"
cbuffer Params : register(b0) {
    float s0;
    float s1;
    float s2;
    float s3;
    float s40;
    float irrad_scale;
    uint count;
    uint shifts;
    uint4 items[8];
};
Texture2D<float4> exposure_tex : register(t0);
RWByteAddressBuffer out_a : register(u0);
RWByteAddressBuffer out_b : register(u1);

bool finite1(float v) { return (asuint(v) & 0x7f800000u) != 0x7f800000u; }

[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint ti = id.x;
    if (ti >= count) return;
    float exposure = exposure_tex.Load(int3(0, 0, 0)).x;
    if (!finite1(exposure) || exposure <= 1e-7) return;
    if (!finite1(s40) || s40 <= 1e-6 || !finite1(s2) || !finite1(s3) || s3 <= 0.0) return;

    // Exact LightMixOutputCS_Scene_Emitters / Scene_Lights Schlick curve with
    // camera-exposure-derived incident irradiance v10 = K / exposure:
    //   v8 = v10 / (1.0 + v10 * exposure) = (K / (1.0 + K)) / exposure
    float v8 = (irrad_scale / (1.0 + irrad_scale)) / exposure;
    float inv_s40 = 1.0 / s40;
    float p = saturate(s0 * inv_s40);
    float x = saturate(v8 * inv_s40);
    float d = s1 * (p - x);
    float c;
    if (x < p) {
        float denom = d + x;
        c = denom > 1e-7 ? (x * p) / denom : 0.0;
    } else {
        float denom = (1.00000095 - x) - d;
        c = denom > 1e-7 ? 1.0 + ((x - 1.0) * (1.0 - p)) / denom : 1.0;
    }
    float mult = max(s2, s3 * saturate(c));

    uint4 pack = items[ti >> 1];
    uint2 pair = (ti & 1u) == 0u ? pack.xy : pack.zw;
    uint is_b = pair.x >> 31;
    uint idx = pair.x & 0x7fffffffu;
    float base_i = asfloat(pair.y);
    if (!finite1(base_i) || base_i <= 0.0) return;

    uint shift = is_b != 0u ? (shifts >> 16) : (shifts & 0xffffu);
    uint byte_off = idx * 16u + shift + 12u;
    float cur = asfloat(is_b != 0u ? out_b.Load(byte_off) : out_a.Load(byte_off));
    if (!finite1(cur) || cur <= 0.0) return;

    // Reconstruct pre-curve emitter intensity bounded by nominal base_i so
    // texture-dimmed or turned-off emitters stay accurate while mid-decay
    // emitters transition smoothly without jumping or fading to black.
    float i_base_est = min(cur / max(s2, 1e-6), base_i);
    float floor_i = i_base_est * mult;
    if (floor_i > cur) {
        if (is_b != 0u) {
            out_b.Store(byte_off, asuint(floor_i));
        } else {
            out_a.Store(byte_off, asuint(floor_i));
        }
    }
}
"#;

fn make_lightmix_pass(device: &ID3D12Device) -> windows::core::Result<LightMixPass> {
    let code = crate::host::compile(LIGHTMIX_FLOOR_SOURCE, s!("main"), s!("cs_5_1"))?;
    // SAFETY: the shader embeds its root signature; bytecode stays alive across creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        Ok(LightMixPass { root, pipeline: device.CreateComputePipelineState(&desc)? })
    }
}

/// Applies an exposure-adaptive minimum intensity floor to `LightMixOutputCS_Scene_*`
/// outputs (`Uav s1+48` and `Uav s1+40`) for entries flagged with
/// `LIGHTMIX_FLAG_IRRADIANCE_AUTO` (`0x100`) when hardware ray tracing is off.
///
/// Outdoor sunlit emitters already exceed this floor (left bit-for-bit untouched);
/// indoor emitters whose `IrradianceCache` probes decay to zero without RT are
/// kept at physically exposure-matched brightness (fixes Issue #16).
pub(crate) fn lightmix_floor(
    list: &HostList,
    params: &LightMixParams,
    items: &[LightMixItem],
    exposure: D3D12_GPU_DESCRIPTOR_HANDLE,
    out_a: D3D12_GPU_DESCRIPTOR_HANDLE,
    out_b: D3D12_GPU_DESCRIPTOR_HANDLE,
) -> bool {
    let Some(scale) = emitters_scale() else {
        return false;
    };
    if items.is_empty()
        || !params.s40.is_finite()
        || params.s40 <= 1e-6
        || !params.s2.is_finite()
        || !params.s3.is_finite()
        || params.s3 <= 0.0
    {
        return false;
    }
    static PASS: OnceLock<Option<LightMixPass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        let host = host()?;
        make_lightmix_pass(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "ambient: lightmix floor pass unavailable"))
            .ok()
    }) else {
        return false;
    };
    let shifts = (params.shift_a & 0xffff) | ((params.shift_b & 0xffff) << 16);
    let l = &list.list;
    crate::cardzones::own(list, "layer: ambient lightmix floor");
    // SAFETY: `LightMixOutputCS_Scene_*` just wrote `out_a` and `out_b` on this
    // list with the title's shader-visible descriptor heap still bound; UAV
    // barriers bracket our read-modify-write so downstream passes observe it.
    unsafe {
        uav_barrier(list);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRootDescriptorTable(1, exposure);
        l.SetComputeRootDescriptorTable(2, out_a);
        l.SetComputeRootDescriptorTable(3, out_b);
        for chunk in items.chunks(LIGHTMIX_BATCH) {
            let mut words = [0u32; 40];
            words[0] = params.s0.to_bits();
            words[1] = params.s1.to_bits();
            words[2] = params.s2.to_bits();
            words[3] = params.s3.to_bits();
            words[4] = params.s40.to_bits();
            words[5] = scale.to_bits();
            words[6] = chunk.len() as u32;
            words[7] = shifts;
            for (i, item) in chunk.iter().enumerate() {
                let packed_idx = (item.index & 0x7fff_ffff) | if item.list_b { 0x8000_0000 } else { 0 };
                words[8 + i * 2] = packed_idx;
                words[8 + i * 2 + 1] = item.base_intensity.to_bits();
            }
            l.SetComputeRoot32BitConstants(0, 40, words.as_ptr().cast(), 0);
            l.Dispatch(1, 1, 1);
        }
        uav_barrier(list);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            scale,
            s0 = params.s0,
            s1 = params.s1,
            s2 = params.s2,
            s3 = params.s3,
            s40 = params.s40,
            items = items.len(),
            shift_a = params.shift_a,
            shift_b = params.shift_b,
            "ambient: exposure-adaptive floor on LightMixOutputCS_Scene_* active (LARP_AMBIENT_EMITTERS)"
        );
    });
    true
}

/// Captured G-Buffer views of an active planar mirror render pass on a command list.
#[derive(Clone, Copy)]
pub(crate) struct MirrorViews {
    /// Title resource handle of the `R11G11B10_FLOAT` mirror HDR target (`RT0`).
    pub(crate) target_rt0: usize,
    /// Title shader-visible view heap handle active when `albedo`/`depth` were resolved.
    pub(crate) heap_key: usize,
    /// Mirror G-Buffer albedo (`Srv s0+584`, linearised via `R8G8B8A8_UNORM_SRGB`).
    pub(crate) albedo: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// Mirror G-Buffer depth (`Srv s0+880`, `R32_FLOAT_X8X24_TYPELESS`).
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// Dimensions of the mirror G-Buffer and HDR target (e.g. `[960, 544]`).
    pub(crate) size: [u32; 2],
}

/// Compiled graphics pass for [`mirror_after`].
struct MirrorPass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

const MIRROR_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), UAV(u1)"
#define CELLS (64 * 36)
cbuffer Params : register(b0) {
    float level;
    float constant;
    float mirror_scale;
    float ao_strength;
    float near;
    float tan_y;
    uint width;
    uint height;
};
Texture2D<float4> albedo_tex : register(t0);
Texture2D<float> depth_tex : register(t1);
RWStructuredBuffer<float4> cells : register(u1);

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
static const float2 MIRROR_AO_TAPS[8] = {
    float2( 0.25000000,  0.00000000),
    float2(-0.31932682,  0.29254962),
    float2( 0.04887216, -0.55687696),
    float2( 0.40244572,  0.52491742),
    float2(-0.73853463, -0.13063569),
    float2( 0.69960378, -0.44503212),
    float2(-0.23399728,  0.87048418),
    float2(-0.44627266, -0.85926819),
};

bool finite1(float v) { return (asuint(v) & 0x7f800000u) != 0x7f800000u; }
bool finite3(float3 v) { return all((asuint(v) & 0x7f800000u) != 0x7f800000u); }

float3 seen_fast(int2 p, int2 max_p, float2 xy_scale, float2 xy_bias) {
    float d = depth_tex.Load(int3(clamp(p, int2(0, 0), max_p), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 xy = (float2(p) * xy_scale + xy_bias) * z;
    return float3(xy, z);
}

[RootSignature(RS)]
float4 vs_main(uint id : SV_VertexID) : SV_Position {
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * 2.0 - 1.0, 0.0, 1.0);
}

[RootSignature(RS)]
float4 ps_main(float4 pos : SV_Position) : SV_Target0 {
    int2 max_p = max(int2(int(width) - 1, int(height) - 1), int2(0, 0));
    int2 p = clamp(int2(pos.xy), int2(0, 0), max_p);
    float d = depth_tex.Load(int3(p, 0));
    if (!finite1(d) || !(d > 1e-7)) discard;

    float3 room;
    if (constant > 0.0) {
        room = float3(1.0, 0.98, 0.94) * constant;
    } else {
        float4 r4 = cells[CELLS];
        if (r4.a == 0.0 || !finite3(r4.rgb)) discard;
        room = max(r4.rgb, 0.0) * level;
        float rl = dot(room, LUMA);
        float3 tint = float3(1.0, 0.96, 0.92);
        if (rl > 1e-4) {
            tint = lerp(tint, clamp(room / rl, 0.65, 1.45), 0.35);
        }
        room = max(room, tint * clamp(rl * 0.25, 0.01, 0.15));
    }

    float3 albedo = albedo_tex.Load(int3(p, 0)).rgb;
    if (!finite3(albedo)) discard;
    albedo = max(albedo, 0.0);

    float2 size = float2(width, height);
    float2 inv_size = 1.0 / max(size, float2(1.0, 1.0));
    float tan_x = tan_y * (size.x * inv_size.y);
    float2 xy_scale = float2(2.0 * tan_x * inv_size.x, -2.0 * tan_y * inv_size.y);
    float2 xy_bias = float2(tan_x * (inv_size.x - 1.0), tan_y * (1.0 - inv_size.y));

    float3 c = seen_fast(p, max_p, xy_scale, xy_bias);
    if (c.z >= 999.0) discard;
    float3 l = seen_fast(p + int2(-1, 0), max_p, xy_scale, xy_bias);
    float3 r = seen_fast(p + int2( 1, 0), max_p, xy_scale, xy_bias);
    float3 u = seen_fast(p + int2( 0,-1), max_p, xy_scale, xy_bias);
    float3 b = seen_fast(p + int2( 0, 1), max_p, xy_scale, xy_bias);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(b.z - c.z) ? c - u : b - c;
    float3 n = normalize(cross(dy, dx) + float3(0.0, 0.0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;

    float open = 1.0;
    float radius = 0.45;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 64.0);
    if (ao_strength > 0.0 && px >= 1.5 && c.z < 200.0) {
        float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
        float sn, cs;
        sincos(noise * 6.2831853, sn, cs);
        float2 rot_x = float2(cs, sn) * px;
        float2 rot_y = float2(-sn, cs) * px;
        float bias = 0.004 * c.z + 0.005;
        float inv_r2 = 1.0 / (radius * radius);
        float occ = 0.0;
        [unroll]
        for (int i = 0; i < 8; i++) {
            float2 t = MIRROR_AO_TAPS[i];
            float2 o = t.x * rot_x + t.y * rot_y;
            float3 v = seen_fast(p + int2(round(o)), max_p, xy_scale, xy_bias) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - bias;
            occ += max(over, 0.0) * rsqrt(vv + 1e-6) * saturate(1.0 - vv * inv_r2);
        }
        open = max(saturate(1.0 - ao_strength * (2.0 / 8.0) * occ), 0.45);
    }
    if (!finite1(open)) open = 1.0;

    // Subtle overhead hemisphere shading gives faces and geometry natural 3D depth.
    float hemi = lerp(0.75, 1.15, saturate(n.y * 0.5 + 0.5));
    float3 lit = albedo * room * mirror_scale * open * hemi;
    if (!finite3(lit)) discard;
    return float4(max(lit, 0.0), 1.0);
}
"#;

fn make_mirror_pass(device: &ID3D12Device) -> windows::core::Result<MirrorPass> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    let vs = crate::host::compile(MIRROR_SOURCE, s!("vs_main"), s!("vs_5_1"))?;
    let ps = crate::host::compile(MIRROR_SOURCE, s!("ps_main"), s!("ps_5_1"))?;
    // SAFETY: `vs` embeds the root signature; both bytecodes live across PSO creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs)?;
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ONE,
            BlendOp: D3D12_BLEND_OP_MAX,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ONE,
            BlendOpAlpha: D3D12_BLEND_OP_MAX,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let raster = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: false.into(),
            ..Default::default()
        };
        let depth_stencil = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: false.into(),
            StencilEnable: false.into(),
            ..Default::default()
        };
        let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
        rtv_formats[0] = DXGI_FORMAT_R11G11B10_FLOAT;
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: raster,
            DepthStencilState: depth_stencil,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: rtv_formats,
            DSVFormat: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        Ok(MirrorPass { root, pipeline: device.CreateGraphicsPipelineState(&desc)? })
    }
}

/// Injects room ambient indirect light (`ambient::around()`) into the currently
/// bound planar mirror `R11G11B10_FLOAT` HDR target right after
/// `ps_mirror_volumetric_scattering_transmittance` (and before `ps_mirror_taa_default`),
/// using `BLEND_OP_MAX` so direct sunlight/lamps/sky stay untouched while shaded
/// indoor reflections (characters, walls, furniture) are lit with depth AO.
pub(crate) fn mirror_after(list: &HostList, views: &MirrorViews) -> bool {
    let Some(scale) = mirror_scale() else {
        return false;
    };
    if views.size[0] == 0 || views.size[1] == 0 {
        return false;
    }
    let Some((cells, _points, level, constant)) = around() else {
        return false;
    };
    static PASS: OnceLock<Option<MirrorPass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        let host = host()?;
        make_mirror_pass(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "ambient: planar mirror pass unavailable"))
            .ok()
    }) else {
        return false;
    };
    list.keep(cells);
    let [ao_strength, _] = shade();
    let words = [
        level.to_bits(),
        constant.to_bits(),
        scale.to_bits(),
        ao_strength.to_bits(),
        0.1f32.to_bits(),
        0.45f32.to_bits(),
        views.size[0],
        views.size[1],
    ];
    let l = &list.list;
    crate::cardzones::own(list, "layer: ambient mirror");
    // SAFETY: `ps_mirror_volumetric_scattering_transmittance` just finished on
    // this graphics list with `RT0` (`R11G11B10_FLOAT`), mirror viewport,
    // scissor, and shader-visible view heap still bound; `cells` is kept live
    // in `UNORDERED_ACCESS` state and only read.
    unsafe {
        l.SetGraphicsRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetGraphicsRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
        l.SetGraphicsRootDescriptorTable(1, views.albedo);
        l.SetGraphicsRootDescriptorTable(2, views.depth);
        l.SetGraphicsRootUnorderedAccessView(3, cells.GetGPUVirtualAddress());
        l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l.DrawInstanced(3, 1, 0, 0);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            scale,
            level,
            constant,
            size = ?views.size,
            "ambient: planar mirror indirect lighting pass active (LARP_AMBIENT_MIRROR)"
        );
    });
    true
}

/// Zero-clears auxiliary 2D UAV textures before skipping `CS_ScreenProbes_TemporalResolve`
/// so no downstream pass (hair, puddles, volumetrics) ever reads uninitialized aliased VRAM.
pub(crate) fn clear_zero_uavs(
    list: &HostList,
    uavs: &[(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)],
) -> bool {
    let mut plan: [(ZeroKind, u32, u32, D3D12_GPU_DESCRIPTOR_HANDLE); 16] =
        [(ZeroKind::U1, 0, 0, D3D12_GPU_DESCRIPTOR_HANDLE::default()); 16];
    if uavs.len() > plan.len() {
        return false;
    }
    for (i, (desc, handle)) in uavs.iter().enumerate() {
        let Some(kind) = zero_kind(desc) else {
            return false;
        };
        plan[i] = (kind, desc.Width as u32, desc.Height, *handle);
    }
    static PASS: OnceLock<Option<ZeroPass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        let host = host()?;
        make_zero_pass(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "ambient: zero-clear UAV pass unavailable"))
            .ok()
    }) else {
        return false;
    };
    let l = &list.list;
    unsafe {
        uav_barrier(list);
        l.SetComputeRootSignature(&pass.root);
        let mut prev_kind: Option<u8> = None;
        for &(kind, w, h, handle) in &plan[..uavs.len()] {
            let tag = kind as u8;
            if prev_kind != Some(tag) {
                let pso = match kind {
                    ZeroKind::U1 => &pass.u1,
                    ZeroKind::F1 => &pass.f1,
                    ZeroKind::F2 => &pass.f2,
                    ZeroKind::F3 => &pass.f3,
                    ZeroKind::F4 => &pass.f4,
                };
                l.SetPipelineState(pso);
                prev_kind = Some(tag);
            }
            let dims = [w, h];
            l.SetComputeRoot32BitConstants(0, 2, dims.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, handle);
            l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        }
        uav_barrier(list);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!(count = uavs.len(), "ambient: zero-cleared ScreenProbes aux UAVs and skipped TemporalResolve"));
    true
}

/// Replaces only the diffuse probe UAV, before materials and the UI are composed.
/// Called after a direct nonempty dispatch, even when no matching depth exists.
pub(crate) fn neutral_after(list: &HostList, role: Role, desc: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE) -> bool {
    let Some(level) = neutral_level().filter(|_| neutral_image(role, desc)) else { return false };
    // With rays (here only with `LARP_AMBIENT_RT`'s band, [`on`]) the
    // band's keep and raise run instead: the traced light is kept, not replaced.
    if crate::rt::on() {
        return false;
    }
    static PASS: OnceLock<Option<NeutralPass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        make_neutral(&host()?.device)
            .inspect_err(|error| tracing::warn!(%error, "neutral probe replacement unavailable"))
            .ok()
    }) else { return false };
    let words = [level.to_bits(), desc.Width as u32, desc.Height];
    let l = &list.list;
    // SAFETY: the title just wrote this UAV; its heap remains set and its
    // lifetime is held by the title's dispatch. No depth descriptor is bound.
    unsafe {
        uav_barrier(list);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 3, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, image);
        l.SetPipelineState(&pass.pipeline);
        l.Dispatch((desc.Width as u32).div_ceil(8), desc.Height.div_ceil(8), 1);
        uav_barrier(list);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!(level, "neutral probe replacement recorded (LARP_PROBE_NEUTRAL)"));
    true
}

/// `LARP_AMBIENT_SPECULAR_BOUND=1` (off by default): a dispatch of the miss
/// program whose tables hold the rays' image and no depth of the picture is
/// followed all the same, by [`without_depth`].
///
/// Why: in the title's first minutes (the office of the opening, sessions
/// 2026-11-28 00:37 and 00:45) the place of the depth held a 1x1 texture and
/// no table entry was a depth of twice the image's size, so the stand-in ran
/// in no frame for about three minutes: 241 to 570 dispatches every ten
/// seconds left with the sky's light, in a room a hundred times darker. Skin,
/// glasses and eyes mirrored the sky.
fn bound_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_AMBIENT_SPECULAR_BOUND").is_some_and(|v| v == "1"))
}

/// `LARP_AMBIENT_SPECULAR_FILL=1` (off by default; with the reflection stand-in on): every
/// dispatch of the miss program for opaque and transparent surfaces is followed by
/// [`without_depth`], which gives every texel of the rays' image the light around, in place of the
/// estimate along the reflected direction and of the bound; and the opaque layer's program, left
/// out otherwise, runs (`draw.rs`, `sky_miss_left_out`).
///
/// Why: the rays' image is written in tiles, and only the miss program writes the tiles of rays
/// that found nothing. Left out (for the white grain of its sky light on floors), those tiles kept
/// bytes of earlier frames: pieces of the picture from other views and black blocks, read by every
/// glossy surface as a shimmer that moves with the camera (a blue bucket, blinds, a counter; a
/// fork's frame capture, 2026-11-28). The estimate along the reflected direction makes its normals
/// from the depth and is the grain itself on a floor seen at a grazing angle. The light around has
/// no direction and no texel of its own: nothing to be ragged. Port of the fill in advxrsary's
/// fork commit dd8979582 (fork PR #4347), where it was on by default.
pub(crate) fn fill_asked() -> bool {
    if specular().is_none() {
        return false;
    }
    match std::env::var_os("LARP_AMBIENT_SPECULAR_FILL") {
        Some(v) => v == "1",
        None => !crate::rt::on(),
    }
}

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
    pub(crate) history_depth: bool,
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    /// Dispatches of the miss program with a pass recorded, frames they were
    /// in, and those left alone because of their layer or missing views.
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    /// Those followed without a depth ([`without_depth`]).
    bound: AtomicU64,
    last_frame: AtomicU64,
    /// Bit 0 opaque surfaces, 1 alpha, 2 water, 3 others.
    layers: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    bound: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    Ran(u32),
    Water,
    NotReady,
    /// Followed without a depth ([`without_depth`]).
    Bound,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    if specular().is_none() {
        return;
    }
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
        MissNote::Bound => {
            s.bound.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    let Specular { share, sky } = specular().unwrap_or(Specular { share: 0.0, sky: 0.0 });
    tracing::info!(
        "a stand-in for reflections (LARP_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} directional passes recorded after CS_RayMiss (surfaces: {}); {} of water or the alpha layer \
         and {} without usable views left as the title had them; {} depth-free passes recorded \
         (LARP_AMBIENT_SPECULAR_BOUND=1: now {})",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Relaxed),
        s.ran.swap(0, Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water.swap(0, Relaxed),
        s.not_ready.swap(0, Relaxed),
        s.bound.swap(0, Relaxed),
        if bound_asked() { "on" } else { "off" },
    );
}

/// After a dispatch of the miss program whose tables hold the rays' image
/// (`views.image`) and no depth of the picture, in `list` with the program's
/// view heap set ([`bound_asked`]). No point and no normal can be had, so no
/// reflected direction: every texel takes the light the points gathered
/// around the surface seen there (last frame's, by its place on screen), and
/// the room's slow mean before any were gathered. The screen-space resolve
/// that comes next still writes what it found over it, as after [`after`].
/// Replaces the list's compute root signature and pipeline; false if it
/// recorded nothing. The pass leaves the image alone until the GPU has kept
/// a room mean.
pub(crate) fn without_depth(list: &HostList, views: &Views) -> bool {
    let Some(Specular { share, sky }) = specular() else {
        return false;
    };
    if !(bound_asked() || fill_asked()) {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let Some(bound) = &pass.bound else {
        return false;
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            size = ?views.size,
            share,
            sky,
            "a stand-in for reflections without the scene's depth (LARP_AMBIENT_SPECULAR_BOUND=1)"
        );
    });
    list.ambient_used();
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip([share, sky]) {
        *to = v.to_bits();
    }
    memory_words(&mut words);
    let l = &list.list;
    // SAFETY: an open list with the heap of the view set; the title's
    // program has just used the image through this view, so its texture is in the
    // state the view needs; the pass reads no depth (the table is given the
    // image's view, as the keep is: `draw.rs`); buffers the list keeps.
    unsafe {
        uav_barrier(list);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.image);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetPipelineState(bound);
        l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
        uav_barrier(list);
    }
    true
}

/// The constants of the memory ([`memory_now`]) and the slow mean's share.
fn memory_words(words: &mut [u32; WORDS]) {
    for (i, v) in memory_now().into_iter().enumerate() {
        words[43 + i] = v.to_bits();
    }
    words[39] = held_now()[0].to_bits();
}

fn camera_words(words: &mut [u32; WORDS], size: [u32; 2], frame: u64, camera: Option<crate::dlssfg::Camera>) {
    words[15] = frame as u32;
    words[16] = (frame >> 32) as u32;
    words[17] = 0;
    let Some(c) = camera else { return };
    if frame == 0 || size.contains(&0) || !c.matrix.iter().flatten().all(|v| v.is_finite()) {
        return;
    }
    let dot = |a: [f32; 4], b: [f32; 4]| (0..3).map(|i| a[i] * b[i]).sum::<f32>();
    let [right, up, back, at] = c.matrix;
    let unit = |v| (dot(v, v) - 1.0).abs() < 0.02;
    let square = |a,b| dot(a,b).abs() < 0.02;
    let near = c.near.min(c.far);
    let far = c.near.max(c.far);
    let tan = (c.fov_degrees.to_radians() * 0.5).tan();
    let aspect = size[0] as f32 / size[1] as f32;
    if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)
        && c.near.is_finite() && c.far.is_finite() && near.is_finite() && far.is_finite()
        && near > 0.0 && far > near && (near * far).is_finite()
        && c.fov_degrees.is_finite() && (1.0..175.0).contains(&c.fov_degrees)
        && tan.is_finite() && tan > 0.0 && c.aspect.is_finite() && c.aspect > 0.0
        && (aspect - c.aspect).abs() < 0.02 * c.aspect) {
        return;
    }
    words[17] = 1;
    words[18] = near.to_bits();
    words[19] = tan.to_bits();
    let forward = [-back[0], -back[1], -back[2], 0.0];
    for (i, row) in [right, up, forward, at].into_iter().enumerate() {
        for j in 0..4 {
            words[20 + i * 4 + j] = row[j].to_bits();
        }
    }
    words[36] = far.to_bits();
    words[37] = c.aspect.to_bits();
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    let Some(pass) = pass() else {
        return false;
    };
    // The share of the estimate, and the constant (for reflections: the
    // share of the title's sky kept); the keep runs for either stand-in.
    let (level, constant) = match (role, set(), specular()) {
        (Role::Miss, _, Some(s)) => (s.share, s.sky),
        (Role::Miss, _, None) => return false,
        (Role::Radiance, Set::Off, Some(_)) => (0.0, 0.0),
        (_, Set::Off, _) => return false,
        (_, Set::Estimate(level), _) => (level, 0.0f32),
        (_, Set::Constant(level), _) => (0.0, level),
    };
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return false;
    }
    if role == Role::Alpha && (constant > 0.0 || alpha() == 0.0) {
        return false;
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 5 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.ambient_used();
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    let (least, most) = bounds();
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = 0.04f32.to_bits();
    words[MOST] = most.to_bits();
    words[10] = if role == Role::Alpha { alpha() } else { air() }.to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = u32::from(chroma_scrub());
    words[LEAST] = least.to_bits();
    let [held, fall] = held_now();
    words[39] = held.to_bits();
    words[40] = fall.to_bits();
    let [lamp, settle] = steady_now();
    words[41] = lamp.to_bits();
    words[42] = settle.to_bits();
    memory_words(&mut words);
    if words[43] != 0 && role == Role::Radiance {
        let size = if views.depth_size.contains(&0) { views.size } else { views.depth_size };
        camera_words(&mut words, size, crate::frame::current(), crate::dlssfg::current_camera());
        static AROUND: std::sync::Once = std::sync::Once::new();
        if words[17] != 0 {
            AROUND.call_once(|| {
                let at = |i: usize| f32::from_bits(words[i]);
                tracing::info!(
                    forward = ?[at(28), at(29), at(30)],
                    up = ?[at(24), at(25), at(26)],
                    "the stand-in remembers the light around the camera (LARP_AMBIENT_MEMORY)"
                );
            });
        }
    }
    words[38] = u32::from(role == Role::Resolve && overwrite_resolve());
    let hybrid = pass.hybrid.as_ref().filter(|_| !crate::rt::on() && hybrid_enabled());
    if hybrid.is_some() && matches!(role, Role::Resolve | Role::Radiance) {
        words[14] = u32::from(role == Role::Resolve && constant == 0.0);
        let camera = if role == Role::Radiance || views.history_depth {
            crate::dlssfg::current_camera()
        } else {
            None
        };
        camera_words(&mut words, views.depth_size, crate::frame::current(), camera);
        if role == Role::Resolve {
            static CAMERA_SAID: std::sync::Once = std::sync::Once::new();
            if words[17] != 0 {
                CAMERA_SAID.call_once(|| tracing::info!("non-RT diffuse: history-aware screen tracer has a usable viewport record"));
            }
        }
    }
    let l = &list.list;
    crate::cardzones::own(list, match role {
        Role::Radiance => "layer: ambient radiance",
        Role::Air | Role::Alpha => "layer: ambient air",
        Role::Resolve => "layer: ambient resolve",
        Role::Miss => "layer: ambient miss",
        Role::LightMix => return false,
    });
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(list);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(list);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                if let Some(h) = hybrid {
                    if words[17] != 0 {
                        run(&h.link, 40, 23, 1);
                    } else {
                        run(&h.link, 1, 1, 1);
                    }
                }
            }
            Role::Air | Role::Alpha => {
                run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2))
            }
            Role::Resolve => {
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    if let Some(h) = hybrid {
                        run(&pass.gather, 5, 6, 1);
                        run(&h.trace, 10, 6, 1);
                    } else {
                        run(&pass.gather, 10, 12, 1);
                    }
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                if let Some(h) = hybrid {
                    if words[17] != 0 {
                        run(&h.snapshot, 40, 23, 1);
                    } else {
                        run(&h.snapshot, 1, 1, 1);
                    }
                }
            }
            Role::Miss => {
                // The points afresh, from this frame's depth: the diffuse
                // stand-in makes them later in the frame.
                run(&pass.place, 8, 9, 1);
                run(&pass.gather, 10, 12, 1);
                run(&pass.reflect, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::LightMix => unreachable!(),
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pass compiles: one that did not would take the stand-in away
    /// at the first frame (and the one without a depth, itself alone).
    #[test]
    fn the_passes_compile() {
        let passes = [
            ("KEEP", s!("keep")),
            ("KEEP", s!("mean")),
            ("PLACE", s!("place")),
            ("GATHER", s!("gather")),
            ("SNAPSHOT", s!("snapshot")),
            ("LINK_HISTORY", s!("link_history")),
            ("TRACE_DIFFUSE", s!("trace_diffuse")),
            ("RAISE", s!("raise")),
            ("AIR", s!("clear_air")),
            ("AIR\n#define AIR_ROOM", s!("clear_air")),
            ("REFLECT", s!("reflect_light")),
            ("BOUND", s!("bound_light")),
        ];
        for (part, entry) in passes {
            let code = crate::host::compile(&format!("#define {part}\n#define FLOOR 0.55\n{SOURCE}"), entry, s!("cs_5_1"));
            assert!(code.is_ok(), "{part}: {:?}", code.err());
        }
    }

    #[test]
    fn history_camera_words_reject_bad_views_and_keep_frame_tags() {
        let camera = crate::dlssfg::Camera {
            matrix: [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[2.0,3.0,4.0,1.0]],
            near: 0.1,
            far: 1000.0,
            fov_degrees: 60.0,
            aspect: 16.0/9.0,
        };
        let mut words = [0u32; WORDS];
        camera_words(&mut words, [1920,1080], 0x1_0000_0002, Some(camera));
        assert_eq!(&words[15..18], &[2,1,1]);
        assert_eq!(f32::from_bits(words[30]), -1.0);
        assert_eq!(f32::from_bits(words[32]), 2.0);
        assert_eq!(f32::from_bits(words[36]), 1000.0);
        camera_words(&mut words, [1024,1024], 3, Some(camera));
        assert_eq!(words[17], 0);
        camera_words(&mut words, [1920,1080], 3, Some(crate::dlssfg::Camera { near: f32::NAN, ..camera }));
        assert_eq!(words[17], 0);
        camera_words(&mut words, [1920,1080], 0, Some(camera));
        assert_eq!(words[17], 0);
        camera_words(&mut words, [1920,1080], 4, None);
        assert_eq!(words[17], 0);
    }

    /// In dark interiors or menus, the near air cap must not exceed the local
    /// surface light seen in that direction, avoiding milky haze (#1395): the
    /// sum `clear_air` makes with AIR_ROOM, on numbers. (dheerajc8073's test.)
    #[test]
    fn clear_air_cap_bounds_dark_interiors() {
        let luma = [0.2126f32, 0.7152, 0.0722];
        let dot_luma = |rgb: [f32; 3]| rgb[0] * luma[0] + rgb[1] * luma[1] + rgb[2] * luma[2];

        // A screen mean raised by a white menu or a distant lamp, the camera
        // on a dark interior wall.
        let cells_luma = dot_luma([0.8, 0.8, 0.8]);
        let seen_luma = dot_luma([0.01, 0.01, 0.01]);
        let room = cells_luma.min(seen_luma);
        let air = 1.5f32;

        // Near slices (far = 0): bounded by the wall, not the menu.
        let cap_near = air * (room + (seen_luma - room) * 0.0);
        let cap_far = air * (room + (seen_luma - room) * 1.0);
        assert!((cap_near - air * seen_luma).abs() < 1e-6);
        assert!((cap_far - air * seen_luma).abs() < 1e-6);
        assert!(cap_near < 0.02, "cap_near {cap_near} should not blow out to menu level");

        // A dark room, looking towards a bright window.
        let r_luma = dot_luma([0.03, 0.03, 0.03]);
        let w_luma = dot_luma([2.0, 2.0, 2.0]);
        let room_win = r_luma.min(w_luma);
        let cap_room_near = air * (room_win + (w_luma - room_win) * 0.0);
        let cap_room_far = air * (room_win + (w_luma - room_win) * 1.0);
        assert!((cap_room_near - air * r_luma).abs() < 1e-6);
        assert!((cap_room_far - air * w_luma).abs() < 1e-6);
        assert!(cap_room_near < cap_room_far);
    }

    #[test]
    fn neutral_probe_settings_and_image_scope() {
        for value in ["", "0", "off", "-1", "nan", "inf", "constant:0.3"] {
            assert_eq!(parse_neutral(value), None, "{value}");
        }
        assert_eq!(parse_neutral(" 0.3 "), Some(0.3));
        assert_eq!(parse_neutral("100"), Some(2.0));
        assert!(neutral_uav(None));
        let mut view = [0u32; 10];
        view[0] = 42;
        view[1] = 4;
        assert!(neutral_uav(Some(&view)));
        for (word, value) in [(0, 26), (1, 5), (4, 1), (5, 1)] {
            let mut invalid = view;
            invalid[word] = value;
            assert!(!neutral_uav(Some(&invalid)));
        }
        let image = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
            Width: 1280, Height: 720, DepthOrArraySize: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(neutral_image(Role::Resolve, &image));
        for role in [Role::Radiance, Role::Air, Role::Miss] {
            assert!(!neutral_image(role, &image));
        }
        for bad in [
            D3D12_RESOURCE_DESC { Width: 0, ..image },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..image },
            D3D12_RESOURCE_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT, ..image },
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..image },
        ] {
            assert!(!neutral_image(Role::Resolve, &bad));
        }
    }


    #[test]
    fn aux_clamp_shader_compiles_and_zero_kind_accepts_r8g8() {
        let code = crate::host::compile(AUX_CLAMP_SOURCE, s!("main"), s!("cs_5_1"))
            .expect("AUX_CLAMP_SOURCE must compile with cs_5_1");
        assert!(!code.is_empty());
        assert_eq!(parse_positive_cap("0"), None);
        assert_eq!(parse_positive_cap("off"), None);
        assert_eq!(parse_positive_cap("1.25"), Some(1.25));
        let r8g8 = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8_UNORM,
            Width: 960,
            Height: 544,
            DepthOrArraySize: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(matches!(zero_kind(&r8g8), Some(ZeroKind::F2)));
    }

    #[test]
    fn lightmix_floor_shader_compiles_and_matches_roles() {
        let code = crate::host::compile(LIGHTMIX_FLOOR_SOURCE, s!("main"), s!("cs_5_1"))
            .expect("LIGHTMIX_FLOOR_SOURCE must compile with cs_5_1");
        assert!(!code.is_empty());
        assert_eq!(
            role(b"xxxxLightMixOutputCS_Scene_Emitters_352ecd94_Wrapped.pdb"),
            Some(Role::LightMix)
        );
        assert_eq!(
            role(b"xxxxLightMixOutputCS_Scene_Lights_352ecd94_Wrapped.pdb"),
            Some(Role::LightMix)
        );
        assert_eq!(
            role(b"xxxxLightMixOutputCS_CombinedThrow_ff132898_Wrapped.pdb"),
            None
        );

        // Verify exact Schlick auto-brightness curve preserves natural scaling
        // across outside, store, house, and night exposures (Issue #16).
        let eval = |exposure: f32, s40: f32| -> f32 {
            let (s0, s1, s2, s3, k) = (50.0f32, 0.36754447f32, 0.0002f32, 2.2f32, 1.0f32);
            let v8 = (k / (1.0 + k)) / exposure;
            let inv = 1.0 / s40;
            let p = (s0 * inv).clamp(0.0, 1.0);
            let x = (v8 * inv).clamp(0.0, 1.0);
            let d = s1 * (p - x);
            let c = if x < p {
                (x * p) / (d + x)
            } else {
                1.0 + ((x - 1.0) * (1.0 - p)) / ((1.00000095 - x) - d)
            };
            s2.max(s3 * c.clamp(0.0, 1.0))
        };
        let mult_outside = eval(0.000230, 5000.0);
        let mult_store = eval(0.000574, 5000.0);
        let mult_house = eval(0.0694, 5000.0);
        let mult_night = eval(0.20, 5000.0);
        assert!(mult_outside > mult_store && mult_store > mult_house && mult_house > mult_night);
        assert!(mult_house > 0.0002 * 20.0, "house floor must lift collapsed 0.0002 emitters");
        assert!(mult_store > 0.0002 * 500.0, "store floor must lift collapsed 0.0002 emitters");
    }

    #[test]
    fn mirror_pass_shaders_compile_and_match_roles() {
        let vs = crate::host::compile(MIRROR_SOURCE, s!("vs_main"), s!("vs_5_1"))
            .expect("MIRROR_SOURCE vs_main must compile with vs_5_1");
        let ps = crate::host::compile(MIRROR_SOURCE, s!("ps_main"), s!("ps_5_1"))
            .expect("MIRROR_SOURCE ps_main must compile with ps_5_1");
        assert!(!vs.is_empty() && !ps.is_empty());
        if let Some(h) = host() {
            make_mirror_pass(&h.device).expect("MirrorPass graphics PSO must create on host GPU");
        }
        assert_eq!(
            mirror_role(b"xxxxPS_MIRROR_PBR_MATERIAL_STANDARD_5f34c83e_Wrapped.pdb"),
            Some(MirrorRole::Pbr)
        );
        assert_eq!(
            mirror_role(b"xxxxPS_MIRROR_PBR_MATERIAL_SKIN_5f34c83e_Wrapped.pdb"),
            Some(MirrorRole::Pbr)
        );
        assert_eq!(
            mirror_role(b"xxxxps_mirror_volumetric_scattering_transmittance_c35156a8_Wrapped.pdb"),
            Some(MirrorRole::Fog)
        );
        assert_eq!(
            mirror_role(b"xxxxTL_PS_PBR_MATERIAL_STANDARD_42ad1e50_Wrapped.pdb"),
            None
        );
    }

    #[test]
    fn v100_ambient_pipeline_test() {
        assert!(build().is_some(), "ambient fallback full Pass must compile on host GPU");
        assert_eq!(role(b"xxxxCS_ScreenProbes_TemporalResolve.pdb"), Some(Role::Resolve));
        assert_eq!(role(b"xxxxCS_CacheScreenSpaceRadiance.pdb"), Some(Role::Radiance));
        assert_eq!(role(b"xxxxCS_AccumulateLocalLightInscatteringVolume.pdb"), Some(Role::Air));
    }
}
