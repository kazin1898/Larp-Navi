//! D3D12 GPU upload heaps (`D3D12_HEAP_TYPE_GPU_UPLOAD`: card memory the
//! CPU maps through a large BAR, Resizable BAR / Smart Access Memory) on
//! Windows before 24H2, and the switches for the layer's paths that use
//! them.
//!
//! Windows' own D3D12 runtime offers these heaps from Windows 11 24H2
//! (build 26100) on. Before it (Windows 10, Windows 11 22H2/23H2) only the
//! Agility SDK's runtime does, and only for a program that asks for the
//! experimental feature `D3D12GPUUploadHeapsOnUnsupportedOS` before it makes
//! its first device, with Windows' Developer Mode on (the d3d12.h of the
//! Agility SDK: "enable GPU upload heaps support on an unsupported OS,
//! driver support is still required"). Measured on an RX 5500 XT, driver
//! 32.0.21045, Windows 11 23H2 (22631), SAM on (BAR0 8 GB), Agility 1.620.2:
//! `GPUUploadHeapSupported` false without the request, true with it, and a
//! GPU_UPLOAD buffer made and mapped.
//!
//! - `LARP_UPLOAD_HEAPS_OPT_IN=0` (also `off`): no request ([`opt_in`]).
//! - `LARP_GPU_UPLOAD_HEAPS`: the paths that put buffers in such heaps
//!   when the host has them (bind scratch, descriptor tables, the walks'
//!   page directory, mapped windows of title memory, Wine staging).
//!   `0` / `off`: none, whatever the host has (the kill switch); `1` /
//!   `on`: all of them where the host has the heaps; unset or `auto`: on
//!   where Windows itself offers them, off where only [`opt_in`] made them
//!   available (those paths never ran there: kept off until an A/B shows
//!   them clean and not slower).
//! - `LARP_FED_MAPPED=1`: the fed graphics heap in such a heap too
//!   (`crate::heapfeed`; off unless asked, and only with the paths on).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, Interface};

/// `D3D12GPUUploadHeapsOnUnsupportedOS` (d3d12.h of the Agility SDK 1.615+).
pub const GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS: GUID = GUID::from_u128(0x45dc51f3_767f_4588_b206_0baa2b16fbae);

/// The first Windows build whose own runtime offers GPU upload heaps (24H2).
pub const NATIVE_FROM_BUILD: u32 = 26100;

/// Whether [`opt_in`]'s request was granted: GPU upload heaps the host has
/// are then those of the experimental feature.
static OPTED_IN: AtomicBool = AtomicBool::new(false);

/// What [`opt_in`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptIn {
    /// Windows offers the heaps itself (its build): nothing asked.
    Native,
    /// `LARP_UPLOAD_HEAPS_OPT_IN=0`: nothing asked.
    Off,
    /// Under Wine (vkd3d-proton reads no such request): nothing asked.
    Wine,
    /// Asked, and granted.
    Granted,
    /// Asked, and refused with this HRESULT (Developer Mode off, or a
    /// runtime without the feature).
    Refused(i32),
}

/// Whether to ask, for Windows build `build` (0: not known) and the value of
/// `LARP_UPLOAD_HEAPS_OPT_IN`.
pub(crate) fn should_opt_in(build: u32, wine: bool, switch: Option<&str>) -> Result<(), OptIn> {
    if switch.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off")) {
        return Err(OptIn::Off);
    }
    if wine {
        return Err(OptIn::Wine);
    }
    if build >= NATIVE_FROM_BUILD {
        return Err(OptIn::Native);
    }
    Ok(())
}

/// Windows' build number (`RtlGetVersion`, which no compatibility shim
/// changes); 0 if not known.
pub fn windows_build() -> u32 {
    #[repr(C)]
    struct VersionInfo {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        csd: [u16; 128],
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(info: *mut VersionInfo) -> i32;
    }
    let mut v = VersionInfo { size: size_of::<VersionInfo>() as u32, major: 0, minor: 0, build: 0, platform: 0, csd: [0; 128] };
    // SAFETY: an OSVERSIONINFOW with its size set; the call only fills it.
    if unsafe { RtlGetVersion(&mut v) } != 0 { 0 } else { v.build }
}

/// Asks the D3D12 runtime for `D3D12GPUUploadHeapsOnUnsupportedOS` on
/// Windows before 24H2, unless `LARP_UPLOAD_HEAPS_OPT_IN=0`; logs what came
/// of it. Must run before the process makes its first D3D12 device (the
/// request removes every device made before it) and after the Agility SDK
/// version is chosen (it loads `d3d12.dll`). Once per process.
pub fn opt_in() -> OptIn {
    static DONE: OnceLock<OptIn> = OnceLock::new();
    *DONE.get_or_init(|| {
        let build = windows_build();
        let switch = std::env::var("LARP_UPLOAD_HEAPS_OPT_IN").ok();
        let out = match should_opt_in(build, crate::host::on_wine(), switch.as_deref()) {
            Err(why) => why,
            // SAFETY: one GUID and no configuration structs, before any device.
            Ok(()) => match unsafe { D3D12EnableExperimentalFeatures(1, &GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS, None, None) } {
                Ok(()) => {
                    OPTED_IN.store(true, Ordering::Relaxed);
                    OptIn::Granted
                }
                Err(e) => OptIn::Refused(e.code().0),
            },
        };
        match out {
            OptIn::Granted => tracing::info!(
                build,
                "GPU upload heaps on Windows before 24H2: D3D12GPUUploadHeapsOnUnsupportedOS granted (S_OK); \
                 LARP_UPLOAD_HEAPS_OPT_IN=0 turns the request off"
            ),
            OptIn::Refused(hr) => tracing::info!(
                build,
                hr = format_args!("{:#010x}", hr as u32),
                "GPU upload heaps on Windows before 24H2: D3D12GPUUploadHeapsOnUnsupportedOS refused (Developer Mode \
                 off, or a runtime without it); the heaps stay as Windows has them"
            ),
            OptIn::Native => {
                tracing::info!(build, "GPU upload heaps: Windows 24H2 or later offers them itself; nothing asked")
            }
            OptIn::Off => tracing::info!(build, "GPU upload heaps: LARP_UPLOAD_HEAPS_OPT_IN=0, nothing asked"),
            OptIn::Wine => tracing::info!("GPU upload heaps: under Wine, nothing asked"),
        }
        out
    })
}

/// Whether the host's GPU upload heaps are those [`opt_in`] asked for.
pub(crate) fn opted_in() -> bool {
    OPTED_IN.load(Ordering::Relaxed)
}

/// `LARP_GPU_UPLOAD_HEAPS` as read: `Some(false)` for `0`/`off`,
/// `Some(true)` for `1`/`on`, `None` (auto) for anything else or unset.
pub(crate) fn switch_of(value: Option<&str>) -> Option<bool> {
    let v = value?.trim();
    if v == "0" || v.eq_ignore_ascii_case("off") {
        Some(false)
    } else if v == "1" || v.eq_ignore_ascii_case("on") {
        Some(true)
    } else {
        None
    }
}

/// Whether the layer's paths use GPU upload heaps the host has: the switch
/// (`LARP_GPU_UPLOAD_HEAPS`, [`switch_of`]), else on (since v16.7, also where
/// the heaps came only from the experimental request).
pub(crate) fn paths_on(switch: Option<bool>) -> bool {
    switch.unwrap_or(true)
}

/// [`paths_on`] for this process (`LARP_GPU_UPLOAD_HEAPS`, read once).
pub(crate) fn paths_on_now() -> bool {
    static SWITCH: OnceLock<Option<bool>> = OnceLock::new();
    let switch = *SWITCH.get_or_init(|| switch_of(std::env::var("LARP_GPU_UPLOAD_HEAPS").ok().as_deref()));
    paths_on(switch)
}

/// `LARP_OWNED_MAPPED` as read: off unless explicitly set to `1` / `on`.
pub(crate) fn owned_mapped_of(value: Option<&str>) -> bool {
    switch_of(value) == Some(true)
}

/// Buffer objects (`crate::bufobj`) and non-readback taken buffers
/// (`crate::wcheap`) placed directly in `D3D12_HEAP_TYPE_GPU_UPLOAD`
/// (`LARP_OWNED_MAPPED`, default off: `DEFAULT` + copy queue staging avoids
/// 16 MiB L3 thrashing on 6-core APUs and keeps shaders on local `DEFAULT` VRAM;
/// `1` / `on` opts into `GPU_UPLOAD`).
pub(crate) fn owned_mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = owned_mapped_of(std::env::var("LARP_OWNED_MAPPED").ok().as_deref());
        tracing::info!(
            on,
            "perf: buffer objects and non-readback taken buffers in card memory the CPU maps (LARP_OWNED_MAPPED)"
        );
        on
    })
}

/// `LARP_FED_MAPPED` as read: on unless `0` / `off` (since v16.7).
pub(crate) fn fed_mapped_of(value: Option<&str>) -> bool {
    switch_of(value) != Some(false)
}

/// The title's graphics heap fed straight into card memory the CPU maps
/// (`LARP_FED_MAPPED`; on since v16.7, `0` turns it off). Ported from LumeGX-RDNA1
/// (GPL-3, `perf_flags::fed_mapped`, d9b9e5e, there on by default), itself
/// from ka1qux/clancy-larp 25f21397 (CLANCY_FED_MAPPED). Takes effect only
/// where the host has GPU upload heaps and [`paths_on_now`].
pub(crate) fn fed_mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = fed_mapped_of(std::env::var("LARP_FED_MAPPED").ok().as_deref());
        tracing::info!(on, "perf: the fed graphics heap in card memory the CPU maps (LARP_FED_MAPPED)");
        on
    })
}

/// Whether `device` offers GPU upload heaps
/// (`D3D12_OPTIONS16.GPUUploadHeapSupported`); false where the runtime does
/// not know the query (Windows' own before 24H2).
pub fn supported(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    asked.is_ok() && options.GPUUploadHeapSupported.as_bool()
}

/// A committed buffer of `size` bytes in a GPU upload heap, in the common
/// state, with unordered access if `uav` (`Host::card_mapped_buffer_as`).
pub fn committed_buffer(device: &ID3D12Device, size: u64, uav: bool) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
    let desc = buffer_desc(size, uav);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with valid descriptions.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }?;
    buffer.ok_or_else(windows::core::Error::empty)
}

/// A heap of `bytes` in a GPU upload heap for buffers only
/// (`Host::uav_buffer_in_mapped_heap`).
pub fn buffer_heap(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes.max(1),
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateHeap(&desc, &mut heap) }?;
    heap.ok_or_else(windows::core::Error::empty)
}

/// A row-major buffer description of `size` bytes.
pub(crate) fn buffer_desc(size: u64, uav: bool) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    }
}

/// Maps `buffer` for writing only (no range read): its first byte.
pub fn map_for_writing(buffer: &ID3D12Resource) -> windows::core::Result<*mut u8> {
    let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: a buffer of a CPU-visible heap; no range is read.
    unsafe { buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut data)) }?;
    if data.is_null() { Err(windows::core::Error::empty()) } else { Ok(data.cast()) }
}

/// What [`round_trip`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoundTrip {
    /// No hardware D3D12 device.
    NoDevice,
    /// The device offers no GPU upload heaps (`supported` false).
    Unavailable,
    /// A committed buffer and a buffer placed in a heap, both in GPU upload
    /// heaps, written by the CPU through their mapping and read back by the
    /// GPU (a copy into a readback buffer): every byte as written.
    Checked { bytes: u64 },
}

/// A check of the paths' GPU upload heaps on the default hardware adapter,
/// for tests: the same calls as the layer's ([`supported`],
/// [`committed_buffer`], [`buffer_heap`], [`map_for_writing`]). The caller
/// chooses the runtime and asks for [`opt_in`] first, as `larp` does.
#[doc(hidden)]
pub fn round_trip() -> Result<RoundTrip, String> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    let err = |what: &'static str| move |e: windows::core::Error| format!("{what}: {e}");
    const SIZE: u64 = 1 << 20;
    // From 128 KiB in its heap, as the fed heap's buffer (`shadow::LEAD`).
    const LEAD: u64 = 2 << 16;
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the default adapter.
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
        return Ok(RoundTrip::NoDevice);
    }
    let Some(device) = device else { return Ok(RoundTrip::NoDevice) };
    if !supported(&device) {
        return Ok(RoundTrip::Unavailable);
    }
    let committed = committed_buffer(&device, SIZE, true).map_err(err("a committed GPU_UPLOAD buffer"))?;
    let heap = buffer_heap(&device, LEAD + SIZE).map_err(err("a GPU_UPLOAD heap"))?;
    let mut placed: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(&heap, LEAD, &buffer_desc(SIZE, true), D3D12_RESOURCE_STATE_COMMON, None, &mut placed) }
        .map_err(err("a buffer placed in a GPU_UPLOAD heap"))?;
    let placed = placed.ok_or("no placed buffer")?;
    let pattern = |seed: u32, i: u64| (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
    for (seed, buffer) in [(1u32, &committed), (7, &placed)] {
        let data = map_for_writing(buffer).map_err(err("mapping"))?.cast::<u32>();
        for i in 0..SIZE / 4 {
            // SAFETY: inside the mapped buffer of SIZE bytes; written only.
            unsafe { data.add(i as usize).write_volatile(pattern(seed, i)) };
        }
    }
    let readback_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        device.CreateCommittedResource(
            &readback_heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(2 * SIZE, false),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut readback,
        )
    }
    .map_err(err("a readback buffer"))?;
    let readback = readback.ok_or("no readback buffer")?;
    // SAFETY: plain D3D12 calls on live objects; the CPU waits for the fence before reading.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .map_err(err("a queue"))?;
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err("an allocator"))?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).map_err(err("a list"))?;
        list.CopyBufferRegion(&readback, 0, &committed, 0, SIZE);
        list.CopyBufferRegion(&readback, SIZE, &placed, 0, SIZE);
        list.Close().map_err(err("closing the list"))?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(err("the list"))?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err("a fence"))?;
        queue.Signal(&fence, 1).map_err(err("signal"))?;
        let started = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            if started.elapsed() > std::time::Duration::from_secs(10) {
                return Err(format!("the copy did not finish in 10 s (device: {:?})", device.GetDeviceRemovedReason()));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: (2 * SIZE) as usize }), Some(&mut data)).map_err(err("mapping the readback"))?;
        let words = std::slice::from_raw_parts(data.cast::<u32>(), (2 * SIZE / 4) as usize);
        let half = (SIZE / 4) as usize;
        for (seed, part) in [(1u32, &words[..half]), (7, &words[half..])] {
            if let Some(i) = (0..half).find(|&i| part[i] != pattern(seed, i as u64)) {
                return Err(format!("word {i} of buffer {seed}: {:#x} read back, {:#x} written", part[i], pattern(seed, i as u64)));
            }
        }
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
    }
    Ok(RoundTrip::Checked { bytes: 2 * SIZE })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_is_made_only_before_24h2_on_windows_and_unless_turned_off() {
        assert_eq!(should_opt_in(22631, false, None), Ok(()));
        assert_eq!(should_opt_in(19045, false, Some("1")), Ok(()));
        assert_eq!(should_opt_in(0, false, None), Ok(()));
        assert_eq!(should_opt_in(26100, false, None), Err(OptIn::Native));
        assert_eq!(should_opt_in(26200, false, None), Err(OptIn::Native));
        assert_eq!(should_opt_in(22631, true, None), Err(OptIn::Wine));
        assert_eq!(should_opt_in(22631, false, Some("0")), Err(OptIn::Off));
        assert_eq!(should_opt_in(22631, false, Some(" off ")), Err(OptIn::Off));
        assert_eq!(should_opt_in(22631, true, Some("OFF")), Err(OptIn::Off));
    }

    #[test]
    fn the_kill_switch_turns_every_path_off_and_auto_is_on() {
        // Kill switch: off whatever the host has and wherever it came from.
        assert!(!paths_on(switch_of(Some("0"))));
        assert!(!paths_on(switch_of(Some(" off"))));
        // Asked on.
        assert!(paths_on(switch_of(Some("1"))));
        assert!(paths_on(switch_of(Some("ON"))));
        // Auto (since v16.7): on where the host has the heaps, whether
        // Windows offers them itself or the experimental request made them
        // available.
        assert!(paths_on(switch_of(None)));
        assert!(paths_on(switch_of(Some("auto"))));
    }

    #[test]
    fn owned_mapped_is_off_unless_turned_on() {
        assert!(!owned_mapped_of(None));
        assert!(!owned_mapped_of(Some("0")));
        assert!(!owned_mapped_of(Some(" off ")));
        assert!(!owned_mapped_of(Some("auto")));
        assert!(owned_mapped_of(Some("1")));
        assert!(owned_mapped_of(Some(" on ")));
    }

    #[test]
    fn fed_mapped_is_on_unless_turned_off() {
        assert!(fed_mapped_of(None));
        assert!(!fed_mapped_of(Some("0")));
        assert!(!fed_mapped_of(Some(" off ")));
        assert!(fed_mapped_of(Some("auto")));
        assert!(fed_mapped_of(Some("1")));
        assert!(fed_mapped_of(Some(" on ")));
    }

    /// The heaps where this test's runtime has them: Windows' own here (no
    /// Agility SDK exports in a test of this crate), so before 24H2 the
    /// check is `apps/larp`'s, with the Agility SDK and the request.
    #[test]
    fn gpu_upload_heaps_where_offered_hold_what_the_cpu_wrote() {
        let found = round_trip();
        eprintln!("GPU upload heaps (Windows' own runtime, no request): {found:?}");
        assert!(matches!(found, Ok(RoundTrip::NoDevice | RoundTrip::Unavailable | RoundTrip::Checked { .. })), "{found:?}");
    }

    /// Only the GUID of d3d12.h: a wrong one would be refused (or turn on
    /// another experiment).
    #[test]
    fn the_feature_guid_is_d3d12_h_s() {
        assert_eq!(format!("{:?}", GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS), "45DC51F3-767F-4588-B206-0BAA2B16FBAE");
    }
}
