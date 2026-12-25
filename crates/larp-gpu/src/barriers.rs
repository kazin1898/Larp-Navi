//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
mod scope;
pub(crate) use scope::{ACCESS_COMMON, LAYOUT_UNDEFINED, SYNC_ALL, SYNC_NONE};
use scope::{ACCESS_NO_ACCESS, texture_scope};
const SYNC_DRAW: u32 = 0x2;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_COPY: u32 = 0x200;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_SPLIT: u32 = 0x8000_0000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
#[derive(Clone, Copy)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<BufferRecord>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A buffer barrier on a host buffer (`D3D12_BUFFER_BARRIER`'s layout):
/// sync and access before and after, the buffer (borrowed: whoever
/// records the barrier holds it), and byte range (`0`, `u64::MAX` for the
/// whole buffer).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Buffer {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

impl Buffer {
    /// Whole-buffer enhanced barrier on a raw resource pointer.
    #[cfg(test)]
    pub(crate) fn whole_raw(resource: *mut core::ffi::c_void, sync: [u32; 2], access: [u32; 2]) -> Self {
        Self {
            sync,
            access,
            resource,
            offset: 0,
            size: u64::MAX,
        }
    }

    /// Whole-buffer enhanced barrier on `resource`.
    pub(crate) fn whole(resource: &ID3D12Resource, sync: [u32; 2], access: [u32; 2]) -> Self {
        Self {
            sync,
            access,
            resource: resource.as_raw(),
            offset: 0,
            size: u64::MAX,
        }
    }

    const fn clamp_after_scopes() -> ([u32; 2], [u32; 2]) {
        ([SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT], [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT])
    }

    pub(crate) fn clamp_after(dst: &ID3D12Resource) -> Self {
        let (sync, access) = Self::clamp_after_scopes();
        Self::whole(dst, sync, access)
    }

    const fn copy_before_scopes(access_after: u32) -> ([u32; 2], [u32; 2]) {
        ([SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, access_after])
    }

    pub(crate) fn copy_before(resource: &ID3D12Resource, access_after: u32) -> Self {
        let (sync, access) = Self::copy_before_scopes(access_after);
        Self::whole(resource, sync, access)
    }

    const fn copy_between_scopes(access_before: u32, access_after: u32) -> ([u32; 2], [u32; 2]) {
        ([SYNC_COPY, SYNC_COPY], [access_before, access_after])
    }

    pub(crate) fn copy_between(resource: &ID3D12Resource, access_before: u32, access_after: u32) -> Self {
        let (sync, access) = Self::copy_between_scopes(access_before, access_after);
        Self::whole(resource, sync, access)
    }

    const fn copy_after_scopes(access_before: u32) -> ([u32; 2], [u32; 2]) {
        ([SYNC_COPY, SYNC_ALL], [access_before, ACCESS_COMMON])
    }

    pub(crate) fn copy_after(resource: &ID3D12Resource, access_before: u32) -> Self {
        let (sync, access) = Self::copy_after_scopes(access_before);
        Self::whole(resource, sync, access)
    }

    pub(crate) fn shader_uav_to_compute_srv(resource: &ID3D12Resource) -> Self {
        Self::whole(resource, [SYNC_ALL, SYNC_COMPUTE_SHADING], [ACCESS_COMMON, ACCESS_SHADER_RESOURCE])
    }

    pub(crate) fn compute_uav(resource: &ID3D12Resource) -> Self {
        Self::whole(
            resource,
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        )
    }

    #[cfg(test)]
    pub(crate) fn raw_resource(self) -> *mut core::ffi::c_void {
        self.resource
    }
}

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        LAYOUT_UNORDERED_ACCESS if depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    let (access, sync) = texture_scope(layout, access, sync);
    (layout, access, sync)
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts() {
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    let held = if layout == LAYOUT_UNDEFINED { ACCESS_NO_ACCESS } else { ACCESS_COMMON };
    let (held, sync) = texture_scope(layout, held, SYNC_ALL);
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[], barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_COMMON || after == ACCESS_COMMON {
            return after == ACCESS_COMMON && before != ACCESS_NO_ACCESS;
        }
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        let textures = (before | after) & LAYOUTS.iter().fold(0, |all, l| all | l);
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    /// Whether `self` enforces every synchronization and cache-visibility edge
    /// that `other` enforces when both appear in the same `Barrier` call (after
    /// [`Read::host_access`] has normalized access pairs).
    fn subsumes(self, other: Global) -> bool {
        let sync_covers = |a: u32, b: u32| (a & SYNC_ALL != 0) || (b & !a) == 0;
        let access_covers = |a: u32, b: u32| a == ACCESS_COMMON || (b != ACCESS_COMMON && (b & !a) == 0);
        sync_covers(self.sync[0], other.sync[0])
            && sync_covers(self.sync[1], other.sync[1])
            && access_covers(self.access[0], other.access[0])
            && access_covers(self.access[1], other.access[1])
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    says: Vec<(usize, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Depth textures with twins (places in `copies`) an entry discards or
    /// takes from or to UNDEFINED: their twins are no longer known to hold
    /// what they do (`crate::host::HostList::twin_forget`, `LARP_TWIN_KEEP`;
    /// ported from LumeGX-RDNA1, d9b9e5e).
    forget: Vec<usize>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// The entries in `textures` that [`plan_zero`] picked to clear to zero
    /// before taking them to the layout the title named ([`title_groups`];
    /// `LARP_ALIAS_CLEAR_UAV`, ported from LumeGX-RDNA1).
    zeroed: Vec<ZeroEntry>,
    /// The call is on a direct list (`D3D12_COMMAND_LIST_TYPE_DIRECT`).
    direct: bool,
    /// The call is on a compute list (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
    compute: bool,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.forget.clear();
    read.refused = 0;
    read.zeroed.clear();
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 && g.sync[1] & SYNC_ALL == 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
                if g.sync[1] & SYNC_ALL == 0 && g.sync[1] != SYNC_NONE && g.sync[1] != SYNC_SPLIT {
                    g.sync[1] |= SYNC_COMPUTE_SHADING;
                }
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Deduplicates, same-sync merges, and subsumption-prunes global barriers
    /// within a single `Barrier` call in place (`LARP_BARRIER_MERGE=0` disables merge/subsumption).
    fn coalesce_globals(&mut self) {
        dedup_globals(&mut self.kept);
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        let Some((copy, twin)) = (!resource.is_null()).then(|| crate::resource::host_side(resource)).flatten() else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let [before, after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy.clone());
                self.copies.len() - 1
            }
        };
        if let Some(twin) = twin {
            // The shaders' unordered access is the twin's, a texture the
            // entry does not name: its sync and access also as a global
            // barrier, which orders the twin's writes and reads as the
            // entry orders the depth texture's.
            self.take(Global { sync: r.sync, access: r.access });
            let [from, to] = r.layout;
            if from == LAYOUT_UNDEFINED || to == LAYOUT_UNDEFINED || r.flags != 0 {
                self.forget.push(at);
            }
            if to == LAYOUT_UNORDERED_ACCESS && !matches!(from, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((true, at, twin, r.sub));
            } else if from == LAYOUT_UNORDERED_ACCESS && !matches!(to, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((false, at, twin, r.sub));
            }
        }
        if let Some(method) = plan_zero(r, &copy.texture, self.direct, self.compute) {
            self.zeroed.push(ZeroEntry { index: self.textures.len(), method });
        }
        // D3D12 only permits D3D12_TEXTURE_BARRIER_FLAG_DISCARD (bit 0) when
        // transitioning out of LAYOUT_UNDEFINED.
        let flags = if before.0 == LAYOUT_UNDEFINED { r.flags & 1 } else { 0 };
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: copy.texture.as_raw(),
            sub: r.sub,
            flags,
        });
        self.says.push((at, written_layout(r.layout[1])));
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    fn take(&mut self, mut g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            // D3D12 forbids combining D3D12_BARRIER_SYNC_ALL with any other sync bit.
            for s in &mut g.sync {
                if *s & SYNC_ALL != 0 {
                    *s = SYNC_ALL;
                }
            }
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// After a dispatch, direct or indirect, of a compute program whose
    /// writes later work reads with no barrier of the title's between
    /// ([`after_dispatch`]).
    AfterDispatch,
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    CopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    fn global(self) -> Global {
        match self {
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            Wait::AfterDispatch => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            },
            Wait::CopyBefore => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter => Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::ClampAfter => "after a clamp",
            Wait::AfterDispatch => "after a dispatch whose writes later work reads",
            Wait::CopyBefore => "before a copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::ClampAfter => stats::SITE_CLAMP_AFTER,
            Wait::AfterDispatch => stats::SITE_AFTER_DISPATCH,
            Wait::CopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// `CS_DistanceWindowEmissivesCulling`: culls the distant windows' emissive
/// cards, writing the visibility list and the indirect draw arguments the
/// window draws after it read. The title puts no barrier between: without
/// one the host could run those draws before the culling had written, and
/// distant windows at night flickered or went missing.
pub(crate) const WINDOW_CULLING: &str = "a1f6cdf8874960a9";

/// The wait of ours that follows each dispatch, direct or indirect, of
/// compute program `hash`, if it needs one.
pub(crate) fn after_dispatch(hash: &str) -> Option<Wait> {
    (hash == WINDOW_CULLING).then_some(Wait::AfterDispatch)
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    record(&list.list7, &[wait.global()], &[]);
}

fn has_split(g: Global) -> bool {
    g.sync.iter().any(|&s| s & SYNC_SPLIT != 0)
}

fn expand_sync(s: u32) -> u32 {
    let mut bits = s;
    if s & SYNC_DRAW != 0 {
        bits |= SYNC_INDEX_INPUT | SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET;
    }
    if s & SYNC_ALL_SHADING != 0 {
        bits |= SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING;
    }
    bits
}

fn sync_covers(a: u32, b: u32) -> bool {
    a & SYNC_ALL != 0 || expand_sync(a) & expand_sync(b) == expand_sync(b)
}

fn access_covers(a: u32, b: u32) -> bool {
    a == b
        || (a == ACCESS_COMMON && b != ACCESS_NO_ACCESS)
        || (a != ACCESS_NO_ACCESS && b != ACCESS_NO_ACCESS && b != ACCESS_COMMON && a & b == b)
}

fn merge_access(a: u32, b: u32) -> Option<u32> {
    if a == ACCESS_NO_ACCESS || b == ACCESS_NO_ACCESS {
        return None;
    }
    Some(if a == ACCESS_COMMON || b == ACCESS_COMMON { ACCESS_COMMON } else { a | b })
}

fn barrier_merge_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("LARP_BARRIER_MERGE").ok().as_deref().map(str::trim), Some("0")))
}

fn dedup_globals(kept: &mut Vec<Global>) {
    let merge_enabled = barrier_merge_enabled();
    if merge_enabled && kept.len() > 1 {
        if kept.contains(&FULL) {
            let splits: Vec<Global> = kept.iter().copied().filter(|&g| has_split(g)).collect();
            kept.clear();
            kept.push(FULL);
            kept.extend(splits);
            return;
        }
        let mut merged: Vec<Global> = Vec::with_capacity(kept.len());
        for &g in kept.iter() {
            if has_split(g) {
                merged.push(g);
                continue;
            }
            let mut combined = false;
            for prev in &mut merged {
                if has_split(*prev) {
                    continue;
                }
                if prev.sync == g.sync
                    && let (Some(a0), Some(a1)) =
                        (merge_access(prev.access[0], g.access[0]), merge_access(prev.access[1], g.access[1]))
                {
                    let candidate = Global { sync: prev.sync, access: [a0, a1] };
                    if candidate.global_takes() {
                        *prev = candidate;
                        combined = true;
                        break;
                    }
                }
            }
            if !combined {
                merged.push(g);
            }
        }
        kept.clear();
        for (i, &g) in merged.iter().enumerate() {
            let covered = !has_split(g)
                && merged.iter().enumerate().any(|(j, &other)| {
                    i != j
                        && !(g == other && i < j)
                        && !has_split(other)
                        && sync_covers(other.sync[0], g.sync[0])
                        && sync_covers(other.sync[1], g.sync[1])
                        && access_covers(other.access[0], g.access[0])
                        && access_covers(other.access[1], g.access[1])
                });
            if !covered {
                kept.push(g);
            }
        }
        return;
    }
    if kept.len() <= 1 {
        return;
    }
    if kept.contains(&FULL) {
        kept.clear();
        kept.push(FULL);
        return;
    }
    let mut write = 0;
    for read in 0..kept.len() {
        let g = kept[read];
        if !kept[..write].contains(&g) {
            kept[write] = g;
            write += 1;
        }
    }
    kept.truncate(write);
}

/// Sanitizes an enhanced-barrier `D3D12_BARRIER_SYNC` mask for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list (`LARP_ASYNC_COMPUTE=1`).
fn compute_sync(sync: u32) -> u32 {
    // Valid D3D12_BARRIER_SYNC bits on D3D12_COMMAND_LIST_TYPE_COMPUTE:
    // ALL (0x1), COMPUTE_SHADING (0x80), RAYTRACING (0x100), COPY (0x200),
    // EXECUTE_INDIRECT/PREDICATION (0x800), EMIT_RTAS_POSTBUILD_INFO (0x4000),
    // CLEAR_UNORDERED_ACCESS_VIEW (0x8000), BUILD_RTAS (0x80_0000), COPY_RTAS (0x100_0000).
    const VALID: u32 = 0x1 | 0x80 | 0x100 | 0x200 | 0x800 | 0x4000 | 0x8000 | 0x80_0000 | 0x100_0000;
    if sync == SYNC_NONE || sync == SYNC_ALL || sync == SYNC_SPLIT {
        return sync;
    }
    if sync & SYNC_ALL != 0 {
        return SYNC_ALL;
    }
    if sync & SYNC_SPLIT != 0 {
        return SYNC_SPLIT;
    }
    let kept = sync & VALID;
    if sync & !VALID != 0 {
        kept | SYNC_COMPUTE_SHADING
    } else {
        kept
    }
}

/// Ensures `sync` includes every `D3D12_BARRIER_SYNC` stage required by the
/// bits present in `access` on a `COMPUTE` command list, and strips stages
/// incompatible with `access` (e.g. `COMPUTE_SHADING` paired only with copy).
fn compute_sync_for_access(mut sync: u32, access: u32) -> u32 {
    if sync == SYNC_ALL || sync == SYNC_NONE || sync == SYNC_SPLIT || access == ACCESS_COMMON || access == ACCESS_NO_ACCESS {
        return sync;
    }
    const ACCESS_CBV: u32 = 0x2;
    const ACCESS_RTAS_READ: u32 = 0x4000;
    const ACCESS_RTAS_WRITE: u32 = 0x8000;
    const SYNC_RAYTRACING: u32 = 0x100;
    const SYNC_CLEAR_UAV: u32 = 0x8000;
    const SYNC_BUILD_RTAS: u32 = 0x80_0000;
    const SYNC_COPY_RTAS: u32 = 0x100_0000;

    let mut allowed = 0u32;
    if access & (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE) != 0 {
        allowed |= SYNC_COPY;
    }
    if access & ACCESS_INDIRECT_ARGUMENT != 0 {
        allowed |= SYNC_EXECUTE_INDIRECT;
    }
    if access & (ACCESS_CBV | ACCESS_SHADER_RESOURCE) != 0 {
        allowed |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    if access & ACCESS_UNORDERED_ACCESS != 0 {
        allowed |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV;
    }
    if access & ACCESS_RTAS_READ != 0 {
        allowed |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
    }
    if access & ACCESS_RTAS_WRITE != 0 {
        allowed |= SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
    }
    sync &= allowed;

    if access & (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE) != 0 {
        sync |= SYNC_COPY;
    }
    if access & ACCESS_INDIRECT_ARGUMENT != 0 {
        sync |= SYNC_EXECUTE_INDIRECT;
    }
    if access & (ACCESS_CBV | ACCESS_SHADER_RESOURCE) != 0 && sync & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING) == 0 {
        sync |= SYNC_COMPUTE_SHADING;
    }
    if access & ACCESS_UNORDERED_ACCESS != 0
        && sync & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV) == 0
    {
        sync |= SYNC_COMPUTE_SHADING;
    }
    if access & ACCESS_RTAS_READ != 0
        && sync & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS) == 0
    {
        sync |= SYNC_COMPUTE_SHADING;
    }
    if access & ACCESS_RTAS_WRITE != 0 && sync & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS) == 0 {
        sync |= SYNC_BUILD_RTAS;
    }
    sync
}

fn compute_global_side(sync: u32, access: u32) -> (u32, u32) {
    let sync = compute_sync(sync);
    if sync == SYNC_NONE || sync == SYNC_SPLIT || access == ACCESS_NO_ACCESS {
        return (sync, ACCESS_NO_ACCESS);
    }
    // Valid D3D12_BARRIER_ACCESS bits on D3D12_COMMAND_LIST_TYPE_COMPUTE:
    // CONSTANT_BUFFER (0x2), UNORDERED_ACCESS (0x10), SHADER_RESOURCE (0x80),
    // INDIRECT_ARGUMENT/PREDICATION (0x200), COPY_DEST (0x400), COPY_SOURCE (0x800),
    // RTAS_READ (0x4000), RTAS_WRITE (0x8000).
    const VALID: u32 = 0x2 | 0x10 | 0x80 | 0x200 | 0x400 | 0x800 | 0x4000 | 0x8000;
    if access == ACCESS_COMMON {
        return (sync, ACCESS_COMMON);
    }
    let kept = access & VALID;
    if kept == 0 {
        (SYNC_NONE, ACCESS_NO_ACCESS)
    } else {
        (compute_sync_for_access(sync, kept), kept)
    }
}

fn compute_layout(layout: u32, allow_undefined: bool) -> u32 {
    match layout {
        LAYOUT_UNDEFINED if allow_undefined => LAYOUT_UNDEFINED,
        LAYOUT_COMMON
        | LAYOUT_GENERIC_READ
        | LAYOUT_UNORDERED_ACCESS
        | LAYOUT_SHADER_RESOURCE
        | LAYOUT_COPY_SOURCE
        | LAYOUT_COPY_DEST
        | 24..=29 => layout,
        // D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON..=COPY_DEST (18..=23)
        // map 1:1 to COMPUTE_QUEUE_COMMON..=COPY_DEST (24..=29).
        18..=23 => layout + 6,
        _ => LAYOUT_COMMON,
    }
}

fn compute_texture_side(sync: u32, access: u32, layout: u32, allow_undefined: bool) -> (u32, u32, u32) {
    let layout = compute_layout(layout, allow_undefined);
    if layout == LAYOUT_UNDEFINED {
        return (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
    }
    let sync = compute_sync(sync);
    if sync == SYNC_NONE || sync == SYNC_SPLIT || access == ACCESS_NO_ACCESS {
        return (sync, ACCESS_NO_ACCESS, layout);
    }
    // D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_* enum values (Windows SDK / windows crate):
    // 24=COMMON, 25=GENERIC_READ, 26=UNORDERED_ACCESS, 27=SHADER_RESOURCE,
    // 28=COPY_SOURCE, 29=COPY_DEST.
    let layout_mask = match layout {
        LAYOUT_COMMON | 24 => ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE | ACCESS_COPY_DEST | ACCESS_COPY_SOURCE,
        LAYOUT_GENERIC_READ | 25 => ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
        LAYOUT_UNORDERED_ACCESS | 26 => ACCESS_UNORDERED_ACCESS,
        LAYOUT_SHADER_RESOURCE | 27 => ACCESS_SHADER_RESOURCE,
        LAYOUT_COPY_SOURCE | 28 => ACCESS_COPY_SOURCE,
        LAYOUT_COPY_DEST | 29 => ACCESS_COPY_DEST,
        _ => 0,
    };
    let is_common_layout = matches!(layout, LAYOUT_COMMON | 24);
    if access == ACCESS_COMMON {
        return if is_common_layout {
            (sync, ACCESS_COMMON, layout)
        } else {
            (compute_sync_for_access(sync, layout_mask), layout_mask, layout)
        };
    }
    let kept = access & layout_mask;
    if kept != 0 {
        (compute_sync_for_access(sync, kept), kept, layout)
    } else if is_common_layout {
        (sync, ACCESS_COMMON, layout)
    } else {
        (SYNC_NONE, ACCESS_NO_ACCESS, layout)
    }
}

fn sanitize_compute_global(b: &Global) -> Global {
    let (sb, ab) = compute_global_side(b.sync[0], b.access[0]);
    let (sa, aa) = compute_global_side(b.sync[1], b.access[1]);
    let mut g = Global { sync: [sb, sa], access: [ab, aa] };
    // Enforce D3D12's global access-pair rule (e.g. ACCESS_COMMON before requires
    // ACCESS_COMMON after) whenever neither side is SYNC_NONE/SYNC_SPLIT.
    let no_side = |s: u32| s == SYNC_NONE || s == SYNC_SPLIT;
    if !no_side(sb) && !no_side(sa) && !g.global_takes() {
        g.access = [ACCESS_COMMON, ACCESS_COMMON];
    }
    g
}

fn sanitize_compute_texture(b: &Texture) -> Texture {
    let (sb, ab, lb) = compute_texture_side(b.sync[0], b.access[0], b.layout[0], true);
    let (sa, aa, la) = compute_texture_side(b.sync[1], b.access[1], b.layout[1], false);
    Texture { sync: [sb, sa], access: [ab, aa], layout: [lb, la], ..*b }
}

fn sanitize_compute_buffer(b: &Buffer) -> Buffer {
    let (sb, ab) = compute_global_side(b.sync[0], b.access[0]);
    let (sa, aa) = compute_global_side(b.sync[1], b.access[1]);
    Buffer { sync: [sb, sa], access: [ab, aa], ..*b }
}

/// Records the wait `wait` of the layer's own into `list` using targeted
/// buffer barriers on `buffers` (`D3D12_BARRIER_TYPE_BUFFER`).
pub(crate) fn wait_buffers(
    list: &HostList,
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] wait: Wait,
    buffers: &[Buffer],
) {
    if buffers.is_empty() {
        return;
    }
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| format!("wait (ours, {}): {} buffer barriers", wait.name(), buffers.len()));
        recorded(list, wait.site());
        crate::passes::by(wait.site());
    }
    record_buffers(&list.list7, buffers);
}

/// One `Barrier` call of the buffer barriers `buffers` into `list7`.
pub(crate) fn record_buffers(list7: &ID3D12GraphicsCommandList7, buffers: &[Buffer]) {
    if buffers.is_empty() {
        return;
    }
    record_groups(list7, &[], buffers, &[]);
}

/// One `Barrier` call of the global barriers `globals` and the texture
/// barriers `textures` (not both empty), a group of each kind there is.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    record_groups(list7, globals, &[], textures);
}

/// One `Barrier` call of `globals`, `buffers`, and `textures`.
fn record_groups(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) {
    let on_compute = crate::queues::async_compute()
        && unsafe { list7.GetType() }
            == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
    if on_compute {
        let g: Vec<Global> = globals.iter().map(sanitize_compute_global).collect();
        let b: Vec<Buffer> = buffers.iter().map(sanitize_compute_buffer).collect();
        let t: Vec<Texture> = textures.iter().map(sanitize_compute_texture).collect();
        let mut groups = [D3D12_BARRIER_GROUP::default(); 3];
        let mut count = 0;
        if !g.is_empty() {
            groups[count] = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: g.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: g.as_ptr().cast() },
            };
            count += 1;
        }
        if !b.is_empty() {
            groups[count] = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: b.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: b.as_ptr().cast() },
            };
            count += 1;
        }
        if !t.is_empty() {
            groups[count] = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: t.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: t.as_ptr().cast() },
            };
            count += 1;
        }
        // SAFETY: an open compute list; `g`, `b`, and `t` outlive the call.
        if count > 0 {
            unsafe { list7.Barrier(&groups[..count]) };
        }
        return;
    }
    let mut groups = [D3D12_BARRIER_GROUP::default(); 3];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !buffers.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    if count == 0 {
        return;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout,
    // `Buffer` `D3D12_BUFFER_BARRIER`'s, and `Texture` `D3D12_TEXTURE_BARRIER`'s,
    // the barriers outlive the call, and the resources they borrow are held
    // by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

// LARP_ALIAS_CLEAR_UAV: pooled textures the title takes out of UNDEFINED with
// discard are cleared to zero, as the console's discard leaves them. Ported
// from LumeGX-RDNA1 (https://github.com/gabztoo/LumeGX-RDNA1, d9b9e5e,
// crates/larp-gpu/src/barriers.rs plan_zero, zero_textures and the clears;
// poolheap.rs pooled), which has it from the Imontlaji/larp RDNA 1 line
// (#4307, 69f09456 + cff10e37), GPL-3.0-or-later.

const ACCESS_RENDER_TARGET: u32 = 0x8;
const SYNC_CLEAR_UAV: u32 = 0x8000;
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
const LAYOUT_COMPUTE_UNORDERED_ACCESS: u32 = 26;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClearValueKind {
    Float,
    Uint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClearMethod {
    Rtv(u32),
    Uav(u32, ClearValueKind),
}

#[derive(Clone, Copy)]
struct ZeroEntry {
    index: usize,
    method: ClearMethod,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AliasClearMode {
    /// Baseline `#4307` only (direct typed RTV `UNDEFINED + DISCARD -> READ`).
    Off,
    /// Default extended mode: clears large (`>= 256x128`) multi-channel color
    /// `TEXTURE2D` targets (`R11G11B10_FLOAT`, `R16G16B16A16_*`, `R8G8B8A8_*`,
    /// `R10G10B10A2_*`, `R32G32B32A32_*`, `B8G8R8A8_*`) on `-> READ` and
    /// `-> UNORDERED_ACCESS` (RTV, pure UAV, typeless, Compute queue), while
    /// skipping tiny luminance/exposure pyramids (`1x1`..`140x78`), 1/2-channel
    /// or integer stats textures (`R32_UINT`, `R32_FLOAT`, `R16_FLOAT`, ...),
    /// and `TEXTURE3D` volumes.
    Color2D,
    /// Like `Color2D`, but only extends `-> READ` (not `-> UNORDERED_ACCESS`).
    ReadOnly,
    /// Broad mode for A/B debugging (all non-depth clearable formats & sizes).
    All,
}

const MIN_EXTENDED_CLEAR_WIDTH: u64 = 256;
const MIN_EXTENDED_CLEAR_HEIGHT: u32 = 128;

/// Mode for extended alias-pool discard clearing (`LARP_ALIAS_CLEAR_UAV`,
/// ported from Imontlaji/larp 69f09456 + cff10e37). `Color2D` by default on a
/// card that shares the alias pool and has no ray queries (the RX 5700 XT:
/// it takes away the dark blocks over water at night, for about 0.5 ms of
/// the CPU's frame, since each UAV clear sets a heap of its own and the next
/// bind sets the title's again); `0`/`off`/`false` turns it off,
/// `1`/`on`/`color` on anywhere, `read` limits it to `-> READ`, `all` clears
/// broadly.
fn alias_clear_uav_mode() -> AliasClearMode {
    static MODE: std::sync::OnceLock<AliasClearMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let share_pool = crate::cardmem::share_pool();
        let ray_queries = !larp_shader::emit::sites::missed();
        let mode = alias_clear_uav_for(
            share_pool && !ray_queries,
            std::env::var("LARP_ALIAS_CLEAR_UAV").ok().as_deref(),
        );
        tracing::info!(
            ?mode,
            share_pool,
            ray_queries,
            "alias pool clear: pooled textures the title discards are cleared to zero (LARP_ALIAS_CLEAR_UAV; 0 turns it off, Off: nothing cleared)"
        );
        mode
    })
}

/// [`alias_clear_uav_mode`] for a card that shares the pool with no ray
/// queries (`by_default`) and the switch's value.
fn alias_clear_uav_for(by_default: bool, override_val: Option<&str>) -> AliasClearMode {
    match override_val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => {
            AliasClearMode::Off
        }
        Some(v) if v.eq_ignore_ascii_case("read") => AliasClearMode::ReadOnly,
        Some(v) if v.eq_ignore_ascii_case("all") => AliasClearMode::All,
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("color") =>
        {
            AliasClearMode::Color2D
        }
        _ if by_default => AliasClearMode::Color2D,
        _ => AliasClearMode::Off,
    }
}

/// Multi-channel HDR/color formats used by reflection/color targets; excludes
/// single/2-channel luminance/exposure formats and integer histogram/counter
/// formats (`R32_UINT`, `R32_FLOAT`, `R16_FLOAT`, `R16G16_FLOAT`, etc.).
fn is_color_reflection_format(format: u32) -> bool {
    matches!(format, 1 | 2 | 9 | 10 | 11 | 23 | 24 | 26 | 27 | 28 | 29 | 87 | 90 | 91)
}

/// Whether `layout` is an unordered-access layout (generic, direct-queue, or
/// compute-queue).
fn is_uav_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS
    )
}

/// Depth/stencil or depth-stencil-capable typeless DXGI formats: never cleared
/// by the alias-pool color/UAV zeroing path.
fn is_depth_format(format: u32) -> bool {
    matches!(format, 19 | 20 | 21 | 22 | 40 | 44 | 45 | 46 | 47 | 55)
}

/// A typeless format (`DXGI_FORMAT_*_TYPELESS`), which a render target or UAV
/// view cannot be created in directly without mapping to a concrete format.
fn typeless(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97)
}

/// Maps a non-depth DXGI format to a concrete format + value kind suitable for
/// `ClearRenderTargetView` (`for_uav == false`) or
/// `ClearUnorderedAccessViewFloat`/`Uint` (`for_uav == true`).
fn resolve_clear_format(format: u32, allow_typeless: bool, for_uav: bool) -> Option<(u32, ClearValueKind)> {
    if is_depth_format(format) {
        return None;
    }
    if typeless(format) {
        if !allow_typeless {
            return None;
        }
        let mapped = match format {
            1 => 2,   // R32G32B32A32_TYPELESS -> R32G32B32A32_FLOAT
            9 => 10,  // R16G16B16A16_TYPELESS -> R16G16B16A16_FLOAT
            15 => 16, // R32G32_TYPELESS -> R32G32_FLOAT
            23 => 24, // R10G10B10A2_TYPELESS -> R10G10B10A2_UNORM
            27 => 28, // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
            33 => 34, // R16G16_TYPELESS -> R16G16_FLOAT
            39 => 41, // R32_TYPELESS -> R32_FLOAT
            48 => 49, // R8G8_TYPELESS -> R8G8_UNORM
            53 => 54, // R16_TYPELESS -> R16_FLOAT
            60 => 61, // R8_TYPELESS -> R8_UNORM
            90 => 87, // B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM
            _ => return None,
        };
        return Some((mapped, ClearValueKind::Float));
    }
    if !for_uav {
        // Typed RTV formats (including sRGB, float, unorm, snorm, uint, sint).
        return match format {
            2 | 10 | 11 | 13 | 16 | 24 | 26 | 28 | 29 | 31 | 34 | 35 | 37 | 41 | 49 | 51 | 54 | 56 | 58 | 61 | 63
            | 87 | 88 | 91 | 93 => Some((format, ClearValueKind::Float)),
            3 | 4 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64 => {
                Some((format, ClearValueKind::Uint))
            }
            _ => None,
        };
    }
    // UAV-compatible concrete formats (no sRGB, no depth).
    match format {
        2 | 10 | 11 | 13 | 16 | 24 | 26 | 28 | 31 | 34 | 35 | 37 | 41 | 49 | 51 | 54 | 56 | 58 | 61 | 63 | 87 => {
            Some((format, ClearValueKind::Float))
        }
        3 | 4 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64 => {
            Some((format, ClearValueKind::Uint))
        }
        _ => None,
    }
}

/// Pure decision helper for [`plan_zero`]: decides whether a pooled texture
/// transitioning with `layout` / `flags` on a `direct` or `compute` list should
/// be cleared via RTV, UAV, or skipped (with a reason for diagnostics).
#[allow(clippy::too_many_arguments)]
fn plan_zero_desc(
    layout: [u32; 2],
    barrier_flags: u32,
    direct: bool,
    compute: bool,
    mode: AliasClearMode,
    dimension: u32,
    width: u64,
    height: u32,
    resource_flags: u32,
    sample_count: u32,
    format: u32,
) -> Result<ClearMethod, Option<&'static str>> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let to_read = discarded_into_read(layout, barrier_flags);
    let allow_uav_target = matches!(mode, AliasClearMode::Color2D | AliasClearMode::All);
    let to_uav = allow_uav_target && layout[0] == LAYOUT_UNDEFINED && barrier_flags & 1 != 0 && is_uav_layout(layout[1]);
    if !to_read && !to_uav {
        return Err(None);
    }
    if resource_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32 != 0 || is_depth_format(format) {
        return Err(None);
    }
    if dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32
        && dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 as u32
    {
        return Err(Some("unsupported_dimension"));
    }
    if sample_count > 1 {
        return Err(Some("multisampled"));
    }
    let has_rtv = resource_flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32 != 0;
    let has_uav = resource_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32 != 0;

    // Baseline `#4307`: direct-queue typed RTV discarded straight into a read layout.
    if direct && has_rtv && to_read {
        if let Some((fmt, _)) = resolve_clear_format(format, false, false) {
            return Ok(ClearMethod::Rtv(fmt));
        }
    }
    if mode == AliasClearMode::Off {
        if typeless(format) {
            return Err(Some("typeless_disabled"));
        }
        return Err(Some("unsupported_format_or_queue"));
    }
    // Narrowed Color2D / ReadOnly scope: only large multi-channel color Texture2D targets
    // (protects tiny auto-exposure/luminance pyramids, 1/2-channel/integer histograms, and 3D volumes).
    if matches!(mode, AliasClearMode::Color2D | AliasClearMode::ReadOnly) {
        if dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32 {
            return Err(Some("filtered_non_2d"));
        }
        if width < MIN_EXTENDED_CLEAR_WIDTH || height < MIN_EXTENDED_CLEAR_HEIGHT {
            return Err(Some("filtered_small_dim"));
        }
        if !is_color_reflection_format(format) {
            return Err(Some("filtered_non_color_format"));
        }
    }
    // Prefer RTV clear on Direct lists (no descriptor heap switch, lowest cost).
    if direct && has_rtv {
        if let Some((fmt, _)) = resolve_clear_format(format, true, false) {
            return Ok(ClearMethod::Rtv(fmt));
        }
    }
    // Extended path: fall back to UAV clear for pure-UAV textures or Compute lists.
    if (direct || compute) && has_uav {
        if let Some((fmt, kind)) = resolve_clear_format(format, true, true) {
            return Ok(ClearMethod::Uav(fmt, kind));
        }
        return Err(Some("unsupported_uav_format"));
    }
    if !direct && !compute {
        return Err(Some("copy_queue"));
    }
    if !has_rtv && !has_uav {
        return Err(Some("no_rtv_or_uav_flag"));
    }
    Err(Some("unsupported_format_or_queue"))
}

/// Whether title entry `r` on host texture `texture` should be cleared to zero
/// before entering its target layout, and how (`RTV` vs `UAV`).
fn plan_zero(r: &TextureRecord, texture: &ID3D12Resource, direct: bool, compute: bool) -> Option<ClearMethod> {
    let mode = alias_clear_uav_mode();
    // Off: nothing at all, as before the port (LumeGX keeps the baseline RTV
    // clear there; here `0` is the kill switch).
    if mode == AliasClearMode::Off {
        return None;
    }
    let extended = true;
    let to_read = discarded_into_read(r.layout, r.flags);
    let allow_uav_target = matches!(mode, AliasClearMode::Color2D | AliasClearMode::All);
    let to_uav = allow_uav_target && r.layout[0] == LAYOUT_UNDEFINED && r.flags & 1 != 0 && is_uav_layout(r.layout[1]);
    if !to_read && !to_uav {
        return None;
    }
    if !crate::poolheap::pooled(texture) {
        return None;
    }
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    match plan_zero_desc(
        r.layout,
        r.flags,
        direct,
        compute,
        mode,
        desc.Dimension.0 as u32,
        desc.Width,
        desc.Height,
        desc.Flags.0 as u32,
        desc.SampleDesc.Count,
        desc.Format.0 as u32,
    ) {
        Ok(method) => {
            if extended {
                note_alias_clear_hit(
                    desc.Width,
                    desc.Height,
                    desc.Format.0,
                    desc.Flags.0 as u32,
                    r.layout[1],
                    method,
                    direct,
                );
            }
            Some(method)
        }
        Err(Some(reason)) => {
            if extended {
                note_alias_clear_skip(
                    desc.Width,
                    desc.Height,
                    desc.Format.0,
                    desc.Flags.0 as u32,
                    r.layout[1],
                    reason,
                    direct,
                );
            }
            None
        }
        Err(None) => None,
    }
}

fn note_alias_clear_hit(
    width: u64,
    height: u32,
    dxgi_format: i32,
    resource_flags: u32,
    layout_after: u32,
    method: ClearMethod,
    direct: bool,
) {
    let path = match method {
        ClearMethod::Rtv(_) => "rtv",
        ClearMethod::Uav(_, ClearValueKind::Float) => "uav-float",
        ClearMethod::Uav(_, ClearValueKind::Uint) => "uav-uint",
    };
    static LOGGED: std::sync::Mutex<Option<std::collections::HashSet<(u64, u32, i32, u32, u32, &'static str)>>> =
        std::sync::Mutex::new(None);
    let mut guard = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    let set = guard.get_or_insert_with(std::collections::HashSet::new);
    if set.len() < 64 && set.insert((width, height, dxgi_format, resource_flags, layout_after, path)) {
        tracing::info!(
            width,
            height,
            dxgi_format,
            resource_flags = format_args!("{resource_flags:#x}"),
            layout_after,
            clear_path = path,
            direct,
            "alias pool clear: zeroed pooled texture (first hit)"
        );
    }
}

fn note_alias_clear_skip(
    width: u64,
    height: u32,
    dxgi_format: i32,
    resource_flags: u32,
    layout_after: u32,
    reason: &'static str,
    direct: bool,
) {
    static LOGGED: std::sync::Mutex<Option<std::collections::HashSet<(u64, u32, i32, u32, u32, &'static str)>>> =
        std::sync::Mutex::new(None);
    let mut guard = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    let set = guard.get_or_insert_with(std::collections::HashSet::new);
    if set.len() < 32 && set.insert((width, height, dxgi_format, resource_flags, layout_after, reason)) {
        tracing::info!(
            width,
            height,
            dxgi_format,
            resource_flags = format_args!("{resource_flags:#x}"),
            layout_after,
            reason,
            direct,
            "alias pool clear: skipped pooled texture (first hit)"
        );
    }
}

/// An entry from the undefined layout, with the discard flag, into a
/// layout the title only reads a texture in ([`plan_zero`]).
fn discarded_into_read(layout: [u32; 2], flags: u32) -> bool {
    layout[0] == LAYOUT_UNDEFINED && flags & 1 != 0 && layout[1] != LAYOUT_UNDEFINED && !written_layout(layout[1])
}

/// Small ring-buffered shader-visible CBV_SRV_UAV descriptor heap (4,096 slots,
/// ~128 KB) dedicated to [`clear_uav_range`] so GPU reads of `ViewGPUHandleInCurrentHeap`
/// never race with subsequent CPU recordings on the same or other command lists.
const CLEAR_UAV_RING_SIZE: u32 = 4096;

struct ClearUavGpuHeap {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    cpu_start: usize,
    gpu_start: u64,
    step: u32,
    next: std::sync::atomic::AtomicU32,
}

// SAFETY: `ID3D12DescriptorHeap` is free-threaded and `next` is atomic.
unsafe impl Send for ClearUavGpuHeap {}
unsafe impl Sync for ClearUavGpuHeap {}

fn clear_uav_gpu_heap() -> Option<&'static ClearUavGpuHeap> {
    use windows::Win32::Graphics::Direct3D12::*;
    static HEAP: std::sync::OnceLock<Option<ClearUavGpuHeap>> = std::sync::OnceLock::new();
    HEAP.get_or_init(|| {
        let host = crate::host::host()?;
        // SAFETY: plain shader-visible CBV_SRV_UAV heap creation.
        let heap = unsafe {
            host.device
                .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: CLEAR_UAV_RING_SIZE,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
        }
        .ok()?;
        // SAFETY: plain queries on a live shader-visible heap and device.
        let (cpu_start, gpu_start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            )
        };
        Some(ClearUavGpuHeap {
            heap,
            cpu_start,
            gpu_start,
            step,
            next: std::sync::atomic::AtomicU32::new(0),
        })
    })
    .as_ref()
}

/// Records the call's barriers with the entries [`plan_zero`] picked sent to
/// `RENDER_TARGET` or `UNORDERED_ACCESS`, clears what those name to zero, and
/// takes them on to the layout the title named.
fn zero_textures(list: &HostList, read: &Read) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CLEARED: AtomicU64 = AtomicU64::new(0);
    let mut first = read.textures.clone();
    let mut then = Vec::with_capacity(read.zeroed.len());
    let mut has_uav_clear = false;
    for entry in &read.zeroed {
        let t = read.textures[entry.index];
        match entry.method {
            ClearMethod::Rtv(_) => {
                first[entry.index].layout[1] = LAYOUT_RENDER_TARGET;
                first[entry.index].access[1] = ACCESS_RENDER_TARGET;
                first[entry.index].sync[1] = SYNC_RENDER_TARGET;
                then.push(Texture {
                    sync: [SYNC_RENDER_TARGET, t.sync[1]],
                    access: [ACCESS_RENDER_TARGET, t.access[1]],
                    layout: [LAYOUT_RENDER_TARGET, t.layout[1]],
                    resource: t.resource,
                    sub: t.sub,
                    flags: 0,
                });
            }
            ClearMethod::Uav(_, _) => {
                has_uav_clear = true;
                first[entry.index].layout[1] = LAYOUT_UNORDERED_ACCESS;
                first[entry.index].access[1] = ACCESS_UNORDERED_ACCESS;
                first[entry.index].sync[1] = SYNC_CLEAR_UAV;
                then.push(Texture {
                    sync: [SYNC_CLEAR_UAV, t.sync[1]],
                    access: [ACCESS_UNORDERED_ACCESS, t.access[1]],
                    layout: [LAYOUT_UNORDERED_ACCESS, t.layout[1]],
                    resource: t.resource,
                    sub: t.sub,
                    flags: 0,
                });
            }
        }
    }
    record(&list.list7, &read.kept, &first);
    let gpu_uav_heap = if has_uav_clear {
        clear_uav_gpu_heap().inspect(|gpu| {
            list.keep(&gpu.heap);
            // SAFETY: an open direct or compute list and a live shader-visible heap.
            unsafe { list.list7.SetDescriptorHeaps(&[Some(gpu.heap.clone())]) };
            list.note_pass_state_left();
        })
    } else {
        None
    };
    for entry in &read.zeroed {
        let t = &read.textures[entry.index];
        // SAFETY: the texture is borrowed from `read.copies`, live for the call.
        let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
        match entry.method {
            ClearMethod::Rtv(view_format) => clear_rtv_range(&list.list7, texture, t.sub, view_format),
            ClearMethod::Uav(view_format, kind) => {
                if let Some(gpu) = gpu_uav_heap {
                    clear_uav_range(&list.list7, gpu, texture, t.sub, view_format, kind);
                }
            }
        }
    }
    record(&list.list7, &[], &then);
    if CLEARED.fetch_add(read.zeroed.len() as u64, Relaxed) == 0 {
        tracing::info!(
            "alias pool: a pooled texture the title discards is cleared to zero, as the console's discard leaves it (said once)"
        );
    }
}

/// Clears subresource range `sub` (a [`Texture::sub`]) of render target
/// `texture`, in RENDER_TARGET, to zero using concrete view format `view_format`.
fn clear_rtv_range(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6], view_format: u32) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    thread_local! {
        static VIEWS: std::cell::RefCell<Option<(ID3D12DescriptorHeap, u32)>> = const { std::cell::RefCell::new(None) };
    }
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    let count = mip_range.len() as u32 * slice_range.len() as u32;
    if count == 0 {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, capacity)| *capacity < count) {
            let capacity = count.max(16);
            // SAFETY: a plain creation on our device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: capacity,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return };
            *views = Some((made, capacity));
        }
        let Some((heap, _)) = views.as_ref() else { return };
        // SAFETY: plain queries of a live heap and device.
        let (start, step) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart(), host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV))
        };
        let mut slot = 0usize;
        for mip in mip_range {
            for slice in slice_range.clone() {
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + slot * step as usize };
                slot += 1;
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT(view_format as i32), ..Default::default() };
                match desc.Dimension {
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D if desc.DepthOrArraySize > 1 => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    _ => return,
                }
                // SAFETY: a slot of our heap no other clear of this call
                // uses, a live resource and a view of a subresource it has.
                unsafe {
                    host.device.CreateRenderTargetView(texture, Some(&view), handle);
                    list.ClearRenderTargetView(handle, &[0.0; 4], None);
                }
            }
        }
    });
}

/// Clears subresource range `sub` of `texture` in `UNORDERED_ACCESS` to zero
/// using `ClearUnorderedAccessViewFloat`/`Uint` (valid on both Direct and
/// Compute lists). `gpu` must already be bound on `list`.
fn clear_uav_range(
    list: &ID3D12GraphicsCommandList7,
    gpu: &ClearUavGpuHeap,
    texture: &ID3D12Resource,
    sub: [u32; 6],
    view_format: u32,
    kind: ClearValueKind,
) {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    thread_local! {
        static CPU_VIEWS: std::cell::RefCell<Option<(ID3D12DescriptorHeap, u32)>> = const { std::cell::RefCell::new(None) };
    }
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    let count = mip_range.len() as u32 * slice_range.len() as u32;
    if count == 0 || count > CLEAR_UAV_RING_SIZE {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    CPU_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, capacity)| *capacity < count) {
            let capacity = count.max(16);
            // SAFETY: non-shader-visible CBV_SRV_UAV heap creation.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: capacity,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            };
            let Ok(made) = made else { return };
            *views = Some((made, capacity));
        }
        let Some((cpu_heap, _)) = views.as_ref() else { return };
        // SAFETY: plain queries on live heap and device.
        let (cpu_start, step) = unsafe {
            (
                cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        let mut slot = 0usize;
        for mip in mip_range {
            for slice in slice_range.clone() {
                let cpu_handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + slot * step };
                slot += 1;
                let ring = gpu.next.fetch_add(1, Relaxed) % CLEAR_UAV_RING_SIZE;
                let gpu_cpu_handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: gpu.cpu_start + ring as usize * gpu.step as usize };
                let gpu_handle = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.gpu_start + u64::from(ring) * u64::from(gpu.step) };
                let mut view = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT(view_format as i32), ..Default::default() };
                match desc.Dimension {
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                        view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D if desc.DepthOrArraySize > 1 => {
                        view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                        view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_UAV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    _ => return,
                }
                // SAFETY: `cpu_handle` is in a non-shader-visible heap, `gpu_handle`
                // is in the bound shader-visible ring heap, and `texture` is live in
                // UNORDERED_ACCESS.
                unsafe {
                    host.device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view), cpu_handle);
                    host.device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view), gpu_cpu_handle);
                    match kind {
                        ClearValueKind::Float => {
                            list.ClearUnorderedAccessViewFloat(gpu_handle, cpu_handle, texture, &[0.0; 4], &[]);
                        }
                        ClearValueKind::Uint => {
                            list.ClearUnorderedAccessViewUint(gpu_handle, cpu_handle, texture, &[0; 4], &[]);
                        }
                    }
                }
            }
        }
    });
}

/// The mips and slices [`clear_range`] clears for a barrier's subresource
/// range `sub` of a texture of `mips` levels and `slices` slices: all, one
/// subresource by index (`sub[1] == 0`), or a range of each, cut to the
/// texture's.
fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        let (mip, slice) = (sub[0] % mips, (sub[0] / mips) % slices);
        (mip..mip + 1, slice..slice + 1)
    } else {
        (sub[0]..(sub[0] + sub[1]).min(mips), sub[2]..(sub[2] + sub[3].max(1)).min(slices))
    }
}

fn focus_mask_candidate(layout: [u32; 2], flags: u32, sub: [u32; 6], width: u64, height: u32, format: i32, mips: u16, layers: u16, samples: u32) -> bool {
    layout[0] == LAYOUT_UNDEFINED
        && matches!(layout[1], LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ)
        && flags == 1 && sub == WHOLE
        && width == 1920 && height == 1080 && matches!(format, 28 | 49)
        && mips == 1 && layers == 1 && samples == 1
}

#[test]
fn focus_mask_clear_is_narrow() {
    let layouts = [LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ];
    assert!(focus_mask_candidate(layouts, 1, WHOLE, 1920, 1080, 28, 1, 1, 1));
    assert!(focus_mask_candidate(layouts, 1, WHOLE, 1920, 1080, 49, 1, 1, 1));
    assert!(!focus_mask_candidate(layouts, 0, WHOLE, 1920, 1080, 28, 1, 1, 1));
    assert!(!focus_mask_candidate(layouts, 1, WHOLE, 1280, 720, 28, 1, 1, 1));
    assert!(!focus_mask_candidate(layouts, 1, WHOLE, 1920, 1080, 28, 2, 1, 1));
    assert!(!focus_mask_candidate(layouts, 1, WHOLE, 1920, 1080, 28, 1, 1, 4));
    assert!(!focus_mask_candidate([LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ], 1, WHOLE, 1920, 1080, 28, 1, 1, 1));
}

fn focus_clear_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FOCUS_MASK_CLEAR").as_deref() == Ok("1"))
}

fn focus_mask_indices(read: &Read) -> Vec<usize> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL};
    if !focus_clear_on() {
        return Vec::new();
    }
    read.textures.iter().enumerate().filter_map(|(i, t)| {
        if t.layout[0] != LAYOUT_UNDEFINED || t.flags != 1 || t.sub != WHOLE
            || !matches!(t.layout[1], LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ) {
            return None;
        }
        if read.textures.iter().filter(|other| other.resource == t.resource).count() != 1 {
            return None;
        }
        let texture = &read.copies[read.says[i].0].texture;
        let d = unsafe { texture.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
            return None;
        }
        focus_mask_candidate(t.layout, t.flags, t.sub, d.Width, d.Height, d.Format.0, d.MipLevels, d.DepthOrArraySize, d.SampleDesc.Count).then_some(i)
    }).collect()
}

fn focus_zero_buffer() -> Option<std::sync::Arc<ID3D12Resource>> {
    const SIZE: u64 = 1920 * 1080 * 4;
    static BUFFER: std::sync::Mutex<Option<std::sync::Arc<ID3D12Resource>>> = std::sync::Mutex::new(None);
    let mut buffer = BUFFER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(b) = buffer.as_ref() {
        return Some(b.clone());
    }
    let host = crate::host::host_if_initialized()?;
    let (b, data) = host.upload_buffer(crate::hostmem::Pool::Copies, SIZE)?;
    unsafe { std::ptr::write_bytes(data, 0, SIZE as usize) };
    let b = std::sync::Arc::new(b);
    *buffer = Some(b.clone());
    Some(b)
}

fn record_focus_masks(list: &HostList, read: &Read, indices: &[usize], zero: &ID3D12Resource) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION,
        D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    };
    let mut first = read.textures.clone();
    for &i in indices {
        first[i].layout[1] = LAYOUT_COPY_DEST;
        first[i].access[1] = ACCESS_COPY_DEST;
        first[i].sync[1] = SYNC_COPY;
    }
    record(&list.list7, &read.kept, &first);
    let mut after = Vec::with_capacity(indices.len());
    for &i in indices {
        let t = read.textures[i];
        let texture = &read.copies[read.says[i].0].texture;
        let d = unsafe { texture.GetDesc() };
        let pitch = if d.Format.0 == 28 { 7680 } else { 3840 };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(zero) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: d.Format, Width: 1920, Height: 1080, Depth: 1, RowPitch: pitch },
            } },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        after.push(Texture {
            sync: [SYNC_COPY, t.sync[1]],
            access: [ACCESS_COPY_DEST, t.access[1]],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        });
    }
    record(&list.list7, &[], &after);
    list.keep(zero);
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNT.fetch_add(indices.len() as u64, std::sync::atomic::Ordering::Relaxed);
    if n == 0 {
        tracing::info!("focus mask: experimental discarded read masks cleared (LARP_FOCUS_MASK_CLEAR)");
    }
}

/// Whether a title call read as so many global and texture barriers, twins
/// to give or be given their depth textures, and textures to clear
/// ([`Read`]) records commands: a batch of emulated mesh draws held back
/// then goes on the list ahead of them. A call of which nothing is left
/// orders nothing, and the batch stays open over it.
fn records_commands(kept: usize, textures: usize, twins: usize, zeroed: usize) -> bool {
    kept + textures + twins + zeroed != 0
}

#[cfg(test)]
#[test]
fn only_barrier_calls_that_record_close_a_mesh_batch() {
    assert!(!records_commands(0, 0, 0, 0));
    assert!(records_commands(1, 0, 0, 0));
    assert!(records_commands(0, 1, 0, 0));
    assert!(records_commands(0, 0, 1, 0));
    assert!(records_commands(0, 0, 0, 1));
    assert!(records_commands(2, 3, 1, 1));
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        // SAFETY: a plain query on a live list.
        let list_type = unsafe { list.list7.GetType() };
        read.direct = list_type == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;
        read.compute = list_type == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
        self::read(count, groups, read);
        read.widen();
        read.host_access();
        read.coalesce_globals();
        if records_commands(read.kept.len(), read.textures.len(), read.twins.len(), read.zeroed.len()) {
            list.flush_mesh_emu();
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        let mut zero_indices = focus_mask_indices(read);
        let zero = if zero_indices.is_empty() { None } else { focus_zero_buffer() };
        if zero.is_none() {
            zero_indices.clear();
        }
        list.stated_many(
            read.textures
                .iter()
                .zip(&read.says)
                .enumerate()
                .map(|(i, (texture, &(at, says)))| {
                    (&read.copies[at], texture.sub, texture.layout[1], says || zero_indices.contains(&i))
                }),
        );
        for at in &read.forget {
            list.twin_forget(Some(&read.copies[*at]));
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        if !(read.kept.is_empty() && read.textures.is_empty()) {
            if !read.kept.is_empty() {
                list.noted_barrier();
            }
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            if let Some(zero) = zero.as_ref() {
                record_focus_masks(list, read, &zero_indices, zero.as_ref());
            } else if read.zeroed.is_empty() {
                record(&list.list7, &read.kept, &read.textures);
            } else {
                zero_textures(list, read);
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.forget.clear();
        read.orders_indirect
    })
}

/// Owned deep copy of a title `BarrierX(count, groups)` call for deferred
/// replay onto a materialized or merged host command list.
#[derive(Clone)]
enum SavedGroup {
    Buffer(Vec<BufferRecord>),
    Texture(Vec<TextureRecord>),
    Invalid,
}

#[derive(Clone)]
pub(crate) struct SavedGroups {
    groups: Vec<SavedGroup>,
    invalid_header: bool,
}

/// Deep-copies `count` `D3D12_BARRIER_GROUP` structs and their buffer/texture
/// barrier record arrays from title memory at record time so the call can be
/// replayed verbatim by [`replay_title_groups`].
pub(crate) fn save_title_groups(count: u32, groups: *const u8) -> SavedGroups {
    if groups.is_null() || count > MOST_GROUPS {
        return SavedGroups {
            groups: Vec::new(),
            invalid_header: true,
        };
    }
    // SAFETY: the title passes `count` barrier groups at record time.
    let raw_groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    let mut saved = Vec::with_capacity(raw_groups.len());
    for group in raw_groups {
        if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
            saved.push(SavedGroup::Invalid);
            continue;
        }
        match group.kind {
            GROUP_BUFFER => {
                // SAFETY: the group holds `group.count` buffer barriers.
                let records = unsafe {
                    std::slice::from_raw_parts(
                        group.records.cast::<BufferRecord>(),
                        group.count as usize,
                    )
                };
                saved.push(SavedGroup::Buffer(records.to_vec()));
            }
            GROUP_TEXTURE => {
                // SAFETY: the group holds `group.count` texture barriers.
                let records = unsafe {
                    std::slice::from_raw_parts(
                        group.records.cast::<TextureRecord>(),
                        group.count as usize,
                    )
                };
                saved.push(SavedGroup::Texture(records.to_vec()));
            }
            _ => saved.push(SavedGroup::Invalid),
        }
    }
    SavedGroups {
        groups: saved,
        invalid_header: false,
    }
}

/// Returns true if two adjacent [`SavedGroups`] calls have no invalid entries
/// and touch completely disjoint texture resources, so they can be emitted as
/// a single `title_groups()` / `Barrier()` call without violating sequential
/// per-resource layout transitions.
pub(crate) fn can_merge_groups(a: &SavedGroups, b: &SavedGroups) -> bool {
    if a.invalid_header || b.invalid_header || a.groups.is_empty() || b.groups.is_empty() {
        return false;
    }
    let total_groups = a.groups.len().saturating_add(b.groups.len());
    if total_groups > MOST_GROUPS as usize {
        return false;
    }
    let mut a_tex: Vec<usize> = Vec::new();
    for g in &a.groups {
        match g {
            SavedGroup::Invalid => return false,
            SavedGroup::Buffer(_) => {}
            SavedGroup::Texture(recs) => {
                for r in recs {
                    a_tex.push(r.resource);
                }
            }
        }
    }
    for g in &b.groups {
        match g {
            SavedGroup::Invalid => return false,
            SavedGroup::Buffer(_) => {}
            SavedGroup::Texture(recs) => {
                for r in recs {
                    if a_tex.contains(&r.resource) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Replays a slice of mutually disjoint [`SavedGroups`] in a single
/// [`title_groups`] call.
pub(crate) fn replay_title_groups_merged(list: &HostList, saved_batch: &[&SavedGroups]) -> bool {
    if saved_batch.len() == 1 {
        return replay_title_groups(list, saved_batch[0]);
    }
    let total: usize = saved_batch.iter().map(|s| s.groups.len()).sum();
    if total == 0 {
        return false;
    }
    let mut raw: Vec<Group> = Vec::with_capacity(total);
    for saved in saved_batch {
        for group in &saved.groups {
            match group {
                SavedGroup::Buffer(records) => raw.push(Group {
                    kind: GROUP_BUFFER,
                    count: records.len() as u32,
                    records: records.as_ptr().cast(),
                }),
                SavedGroup::Texture(records) => raw.push(Group {
                    kind: GROUP_TEXTURE,
                    count: records.len() as u32,
                    records: records.as_ptr().cast(),
                }),
                SavedGroup::Invalid => raw.push(Group {
                    kind: 0,
                    count: 0,
                    records: std::ptr::null(),
                }),
            }
        }
    }
    title_groups(list, raw.len() as u32, raw.as_ptr().cast())
}

/// Replays a [`SavedGroups`] captured at record time through [`title_groups`].
pub(crate) fn replay_title_groups(list: &HostList, saved: &SavedGroups) -> bool {
    if saved.invalid_header {
        return title_groups(list, 1, std::ptr::null());
    }
    if saved.groups.is_empty() {
        return false;
    }
    let mut raw: Vec<Group> = Vec::with_capacity(saved.groups.len());
    for group in &saved.groups {
        match group {
            SavedGroup::Buffer(records) => raw.push(Group {
                kind: GROUP_BUFFER,
                count: records.len() as u32,
                records: records.as_ptr().cast(),
            }),
            SavedGroup::Texture(records) => raw.push(Group {
                kind: GROUP_TEXTURE,
                count: records.len() as u32,
                records: records.as_ptr().cast(),
            }),
            SavedGroup::Invalid => raw.push(Group {
                kind: 0,
                count: 0,
                records: std::ptr::null(),
            }),
        }
    }
    title_groups(list, raw.len() as u32, raw.as_ptr().cast())
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    let record = TextureRecord {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    list.noted_barrier();
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    record(&list.list7, &[FULL], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(test)]
mod coalesce_tests {
    use super::{
        ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT,
        ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, FULL, Global, Read, SYNC_ALL,
        SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_EXECUTE_INDIRECT,
    };

    #[test]
    fn duplicate_global_barriers_collapse_to_one() {
        let g = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![g; 32], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![g]);
    }

    #[test]
    fn full_barrier_subsumes_all_others() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![narrow, FULL, narrow], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![FULL]);
    }

    #[test]
    fn broader_barrier_subsumes_narrower_in_either_order() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let broad = Global {
            sync: [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };

        let mut forward = Read { kept: vec![broad, narrow], ..Default::default() };
        forward.coalesce_globals();
        assert_eq!(forward.kept, vec![broad]);

        let mut reverse = Read { kept: vec![narrow, broad], ..Default::default() };
        reverse.coalesce_globals();
        assert_eq!(reverse.kept, vec![broad]);
    }

    #[test]
    fn incomparable_barriers_are_both_preserved() {
        let a = Global {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![a, b, a, b], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![a, b]);
    }

    #[test]
    fn specific_access_never_subsumes_access_common_and_widen_coalesces() {
        let specific = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let common = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        assert!(!specific.subsumes(common));
        assert!(common.subsumes(specific));

        // After widen(), an execute-indirect barrier and an already-widened one match and merge.
        let raw_indirect = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let pre_widened = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![raw_indirect, pre_widened], ..Default::default() };
        read.widen();
        read.host_access();
        read.coalesce_globals();
        assert_eq!(read.kept, vec![pre_widened]);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    pub(crate) const SITE_AFTER_DISPATCH: usize = 34;
    const COUNTERS: usize = 35;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp, {:.1} after a dispatch whose writes later work reads; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[SITE_AFTER_DISPATCH],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn after_dispatch_orders_window_culling_and_is_compute_safe() {
        assert_eq!(after_dispatch(WINDOW_CULLING), Some(Wait::AfterDispatch));
        assert_eq!(after_dispatch("0000000000000000"), None);
        let g = Wait::AfterDispatch.global();
        assert_eq!(sanitize_compute_global(&g), g);
    }

    #[test]
    fn texture_sides_do_not_depend_on_submission_boundaries() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_COMMON, SYNC_ALL),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_ALL),
        );
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    #[test]
    fn compute_sanitizer_maps_direct_and_compute_layouts_accurately() {
        // DIRECT_QUEUE_COMMON..=COPY_DEST (18..=23) -> COMPUTE_QUEUE_COMMON..=COPY_DEST (24..=29)
        for direct in 18..=23u32 {
            assert_eq!(compute_layout(direct, false), direct + 6);
        }
        // Verify each COMPUTE_QUEUE_* layout keeps its exact SDK access mask.
        assert_eq!(
            compute_texture_side(SYNC_COMPUTE_SHADING, ACCESS_COMMON, 25, false),
            (SYNC_COMPUTE_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, 25),
        );
        assert_eq!(
            compute_texture_side(SYNC_COMPUTE_SHADING, ACCESS_COMMON, 26, false),
            (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, 26),
        );
        assert_eq!(
            compute_texture_side(SYNC_COMPUTE_SHADING, ACCESS_COMMON, 27, false),
            (SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE, 27),
        );
        assert_eq!(
            compute_texture_side(SYNC_COMPUTE_SHADING, ACCESS_COMMON, 28, false),
            (SYNC_COPY, ACCESS_COPY_SOURCE, 28),
        );
        assert_eq!(
            compute_texture_side(SYNC_COMPUTE_SHADING, ACCESS_COMMON, 29, false),
            (SYNC_COPY, ACCESS_COPY_DEST, 29),
        );
        // Global barrier with ACCESS_COMMON before must normalize after to ACCESS_COMMON.
        assert_eq!(
            sanitize_compute_global(&Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
                access: [ACCESS_COMMON, ACCESS_COPY_DEST | ACCESS_COPY_SOURCE],
            }),
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
                access: [ACCESS_COMMON, ACCESS_COMMON],
            },
        );
        // LayoutAfter may never stay UNDEFINED.
        let (_, _, la) = compute_texture_side(SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED, false);
        assert_eq!(la, LAYOUT_COMMON);
        // SYNC_SPLIT is never combined with another bit and pairs with ACCESS_NO_ACCESS.
        assert_eq!(
            compute_global_side(SYNC_SPLIT | SYNC_PIXEL_SHADING, ACCESS_UNORDERED_ACCESS),
            (SYNC_SPLIT, ACCESS_NO_ACCESS),
        );
        // Video access bits (0x10_0000 | 0x20_0000) must be stripped on compute lists.
        assert_eq!(
            compute_global_side(SYNC_COMPUTE_SHADING, 0x10_0000 | 0x20_0000),
            (SYNC_NONE, ACCESS_NO_ACCESS),
        );
    }

    #[test]
    fn buffer_barriers_encode_expected_layout_and_scopes() {
        assert_eq!(size_of::<Buffer>(), size_of::<D3D12_BUFFER_BARRIER>());
        assert_eq!(align_of::<Buffer>(), align_of::<D3D12_BUFFER_BARRIER>());

        let fake: *mut core::ffi::c_void = std::ptr::dangling_mut::<u8>().cast();
        let (clamp_sync, clamp_access) = Buffer::clamp_after_scopes();
        let clamp = Buffer::whole_raw(fake, clamp_sync, clamp_access);
        assert_eq!(clamp.sync, [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT]);
        assert_eq!(clamp.access, [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT]);
        assert_eq!(clamp.offset, 0);
        assert_eq!(clamp.size, u64::MAX);
        assert_eq!(clamp.raw_resource(), fake);

        assert_eq!(
            Buffer::copy_before_scopes(ACCESS_COPY_DEST),
            ([SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, ACCESS_COPY_DEST])
        );
        assert_eq!(
            Buffer::copy_between_scopes(ACCESS_COPY_DEST, ACCESS_COPY_SOURCE),
            ([SYNC_COPY, SYNC_COPY], [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE])
        );
        assert_eq!(
            Buffer::copy_after_scopes(ACCESS_COPY_SOURCE),
            ([SYNC_COPY, SYNC_ALL], [ACCESS_COPY_SOURCE, ACCESS_COMMON])
        );
    }

    #[test]
    fn compute_list_accepts_sanitized_enhanced_barriers_on_host_gpu() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ID3D12CommandAllocator, ID3D12Device10,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(dev10) = host.device.cast::<ID3D12Device10>() else {
            return;
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe {
            dev10.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT(0),
                None,
                None,
                None,
                &mut tex,
            )
        }
        .expect("CreateCommittedResource3 failed");
        let tex = tex.unwrap();
        let alloc: ID3D12CommandAllocator = unsafe {
            host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
        }
        .expect("CreateCommandAllocator(COMPUTE) failed");
        let list: ID3D12GraphicsCommandList7 = unsafe {
            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None)
        }
        .expect("CreateCommandList(COMPUTE) failed");

        let globals = [
            sanitize_compute_global(&Global { sync: [SYNC_ALL_SHADING, SYNC_DRAW], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] }),
            sanitize_compute_global(&Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COPY_DEST | ACCESS_COPY_SOURCE] }),
            sanitize_compute_global(&Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] }),
        ];
        let layouts = [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, LAYOUT_COPY_DEST, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29];
        let mut textures = Vec::new();
        for &l in &layouts {
            let raw = Texture {
                sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_COMMON, ACCESS_COMMON],
                layout: [LAYOUT_COMMON, l],
                resource: tex.as_raw(),
                sub: WHOLE,
                flags: 0,
            };
            textures.push(sanitize_compute_texture(&raw));
            let back = Texture {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_COMMON, ACCESS_COMMON],
                layout: [l, LAYOUT_COMMON],
                resource: tex.as_raw(),
                sub: WHOLE,
                flags: 0,
            };
            textures.push(sanitize_compute_texture(&back));
        }
        let groups = [
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: globals.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
            },
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: textures.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
            },
        ];
        unsafe {
            list.Barrier(&groups);
            list.Close().expect("COMPUTE command list failed to close with sanitized barriers");
        }
    }

    #[test]
    fn global_take_and_widen_preserve_d3d12_sync_rules() {
        let mut r = Read::default();
        // SYNC_ALL combined with other bits must collapse to SYNC_ALL alone.
        r.take(Global { sync: [SYNC_ALL | SYNC_COMPUTE_SHADING, SYNC_ALL | SYNC_EXECUTE_INDIRECT], access: [ACCESS_COMMON, ACCESS_COMMON] });
        assert_eq!(r.kept.len(), 1);
        assert_eq!(r.kept[0].sync, [SYNC_ALL, SYNC_ALL]);
        // Widening SYNC_ALL must never OR SYNC_COMPUTE_SHADING back onto SYNC_ALL.
        r.widen();
        assert_eq!(r.kept[0].sync, [SYNC_ALL, SYNC_ALL]);

        // Widening ACCESS_INDIRECT_ARGUMENT when sync lacks COMPUTE_SHADING must add both.
        let mut r2 = Read::default();
        r2.take(Global { sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT], access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT] });
        r2.widen();
        assert_eq!(r2.kept[0].sync[1], SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING);
        assert_eq!(r2.kept[0].access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
    }
}

/// `LARP_ALIAS_CLEAR_UAV` (ported from LumeGX-RDNA1, d9b9e5e, with its tests).
#[cfg(test)]
mod alias_clear_tests {
    use super::*;

    #[test]
    fn only_a_discard_into_a_read_layout_is_cleared() {
        let u = LAYOUT_UNDEFINED;
        assert!(discarded_into_read([u, LAYOUT_SHADER_RESOURCE], 1));
        assert!(discarded_into_read([u, LAYOUT_COPY_SOURCE], 1));
        assert!(discarded_into_read([u, LAYOUT_DIRECT_GENERIC_READ], 1));
        assert!(!discarded_into_read([u, LAYOUT_SHADER_RESOURCE], 0));
        for written in [LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COPY_DEST] {
            assert!(!discarded_into_read([u, written], 1));
        }
        assert!(!discarded_into_read([LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 1));
        assert!(!discarded_into_read([LAYOUT_SHADER_RESOURCE, u], 1));
        // The host's own constants for the clear's barriers (D3D12's).
        assert_eq!((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET), (0x40, 0x8));
        assert_eq!(
            SYNC_CLEAR_UAV,
            windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32
        );
        assert_eq!(
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32
        );
        assert_eq!(
            LAYOUT_COMPUTE_UNORDERED_ACCESS,
            windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32
        );
    }

    /// On by default for a card that shares the pool with no ray queries,
    /// off elsewhere; the words each mode takes.
    #[test]
    fn alias_clear_uav_switch_policy_table() {
        for (by_default, override_val, expected) in [
            (false, None, AliasClearMode::Off),
            (true, None, AliasClearMode::Color2D),
            (true, Some(""), AliasClearMode::Color2D),
            (false, Some(""), AliasClearMode::Off),
            (true, Some("0"), AliasClearMode::Off),
            (true, Some("off"), AliasClearMode::Off),
            (true, Some("false"), AliasClearMode::Off),
            (false, Some("1"), AliasClearMode::Color2D),
            (false, Some("on"), AliasClearMode::Color2D),
            (false, Some("true"), AliasClearMode::Color2D),
            (false, Some("color"), AliasClearMode::Color2D),
            (false, Some(" Color "), AliasClearMode::Color2D),
            (true, Some("read"), AliasClearMode::ReadOnly),
            (false, Some("all"), AliasClearMode::All),
            (true, Some("invalid"), AliasClearMode::Color2D),
            (false, Some("invalid"), AliasClearMode::Off),
        ] {
            assert_eq!(
                alias_clear_uav_for(by_default, override_val),
                expected,
                "by_default={by_default} override={override_val:?}"
            );
        }
    }

    #[test]
    fn resolve_clear_format_maps_typeless_and_rejects_depth_and_uav_srgb() {
        // Non-depth typeless formats map when allow_typeless=true and reject when false.
        for (src, dst) in [
            (1, 2),
            (9, 10),
            (15, 16),
            (23, 24),
            (27, 28),
            (33, 34),
            (39, 41),
            (48, 49),
            (53, 54),
            (60, 61),
            (90, 87),
        ] {
            assert_eq!(resolve_clear_format(src, false, false), None);
            assert_eq!(resolve_clear_format(src, true, false), Some((dst, ClearValueKind::Float)));
            assert_eq!(resolve_clear_format(src, true, true), Some((dst, ClearValueKind::Float)));
        }
        // Depth/stencil formats (typed and typeless) are never cleared.
        for depth in [19, 20, 21, 22, 40, 44, 45, 46, 47, 55] {
            assert_eq!(resolve_clear_format(depth, true, false), None, "depth {depth} RTV");
            assert_eq!(resolve_clear_format(depth, true, true), None, "depth {depth} UAV");
        }
        // sRGB allowed for RTV, rejected for UAV.
        assert_eq!(resolve_clear_format(29, true, false), Some((29, ClearValueKind::Float)));
        assert_eq!(resolve_clear_format(29, true, true), None);
        // Packed radiance integer formats use Uint clear.
        assert_eq!(resolve_clear_format(42, true, true), Some((42, ClearValueKind::Uint)));
        assert_eq!(resolve_clear_format(17, true, true), Some((17, ClearValueKind::Uint)));
        assert_eq!(resolve_clear_format(26, true, true), Some((26, ClearValueKind::Float)));
    }

    #[test]
    fn plan_zero_desc_covers_rtv_uav_typeless_and_compute_safely() {
        use windows::Win32::Graphics::Direct3D12::*;
        let tex2d = D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32;
        let tex3d = D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 as u32;
        let buf = D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32;
        let rtv = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
        let dsv = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32;
        let u = LAYOUT_UNDEFINED;

        // Baseline (#4307, Off): Direct typed RTV -> READ clears via RTV;
        // -> UAV, typeless, pure UAV, and Compute queue do not.
        assert_eq!(
            plan_zero_desc([u, LAYOUT_SHADER_RESOURCE], 1, true, false, AliasClearMode::Off, tex2d, 1920, 1080, rtv, 1, 26),
            Ok(ClearMethod::Rtv(26))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Off, tex2d, 960, 540, rtv | uav, 1, 26),
            Err(None)
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_SHADER_RESOURCE], 1, true, false, AliasClearMode::Off, tex2d, 960, 540, rtv, 1, 9),
            Err(Some("typeless_disabled"))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_SHADER_RESOURCE], 1, false, true, AliasClearMode::Off, tex2d, 960, 540, uav, 1, 26),
            Err(Some("unsupported_format_or_queue"))
        );

        // Default narrowed Color2D mode: clears large multi-channel color Texture2D targets.
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 960, 540, rtv | uav, 1, 10),
            Ok(ClearMethod::Rtv(10))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 960, 540, rtv | uav, 1, 9),
            Ok(ClearMethod::Rtv(10))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 960, 540, uav, 1, 26),
            Ok(ClearMethod::Uav(26, ClearValueKind::Float))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_COMPUTE_UNORDERED_ACCESS], 1, false, true, AliasClearMode::Color2D, tex2d, 960, 540, rtv | uav, 1, 10),
            Ok(ClearMethod::Uav(10, ClearValueKind::Float))
        );
        // Color2D filters out tiny luminance/exposure pyramids, 1/2-channel & integer stats, and 3D volumes!
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 1, 1, uav, 1, 10),
            Err(Some("filtered_small_dim"))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 140, 78, uav, 1, 26),
            Err(Some("filtered_small_dim"))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 960, 540, uav, 1, 42),
            Err(Some("filtered_non_color_format"))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 960, 540, uav, 1, 41),
            Err(Some("filtered_non_color_format"))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex3d, 256, 256, uav, 1, 10),
            Err(Some("filtered_non_2d"))
        );
        // ReadOnly mode skips -> UNORDERED_ACCESS, still clears -> READ.
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::ReadOnly, tex2d, 960, 540, uav, 1, 26),
            Err(None)
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_SHADER_RESOURCE], 1, true, false, AliasClearMode::ReadOnly, tex2d, 960, 540, uav, 1, 26),
            Ok(ClearMethod::Uav(26, ClearValueKind::Float))
        );
        // All mode still clears R32_UINT / small / 3D for A/B debugging.
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::All, tex2d, 960, 540, uav, 1, 42),
            Ok(ClearMethod::Uav(42, ClearValueKind::Uint))
        );
        // Safety rejections: depth flag, depth format, buffer, MSAA, copy queue.
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::All, tex2d, 960, 540, dsv | uav, 1, 41),
            Err(None)
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::All, tex2d, 960, 540, uav, 1, 44),
            Err(None)
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::All, buf, 960, 540, uav, 1, 42),
            Err(Some("unsupported_dimension"))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_UNORDERED_ACCESS], 1, true, false, AliasClearMode::Color2D, tex2d, 960, 540, rtv, 4, 10),
            Err(Some("multisampled"))
        );
        assert_eq!(
            plan_zero_desc([u, LAYOUT_SHADER_RESOURCE], 1, false, false, AliasClearMode::Color2D, tex2d, 960, 540, rtv | uav, 1, 10),
            Err(Some("copy_queue"))
        );
    }

    #[test]
    #[ignore = "requires a D3D12 device with enhanced barriers and debug layer"]
    fn targeted_buffer_barriers_pass_debug_layer() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12InfoQueue, ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::core::Interface;

        const CHILD: &str = "TEST_BUFFER_BARRIERS_DEBUG_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
                .args([
                    "--exact",
                    "barriers::alias_clear_tests::targeted_buffer_barriers_pass_debug_layer",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("LARP_D3D12_DEBUG", "1")
                .output()
                .expect("child process started");
            let said = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(out.status.success() && said.contains("1 passed;"), "{said}");
            return;
        }

        let host = crate::host::host().expect("D3D12 host with enhanced barriers");
        let queue: ID3D12InfoQueue = host.device.cast().expect("the debug layer's info queue");
        // SAFETY: self-contained D3D12 debug-layer validation on a fresh host list.
        unsafe {
            queue.ClearStoredMessages();
            let make_buf = || -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 4096,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut res,
                    )
                    .expect("a default buffer");
                res.expect("a default buffer")
            };
            let buf_a = make_buf();
            let buf_b = make_buf();

            let list = host.new_list().expect("a host list with enhanced barriers");
            record_buffers(
                &list.list7,
                &[Buffer::copy_before(&buf_a, ACCESS_COPY_DEST), Buffer::copy_before(&buf_b, ACCESS_COPY_SOURCE)],
            );
            record_buffers(&list.list7, &[Buffer::copy_between(&buf_a, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE)]);
            record_buffers(
                &list.list7,
                &[Buffer::copy_after(&buf_a, ACCESS_COPY_SOURCE), Buffer::copy_after(&buf_b, ACCESS_COPY_SOURCE)],
            );
            record_buffers(&list.list7, &[Buffer::shader_uav_to_compute_srv(&buf_a)]);
            record_buffers(&list.list7, &[Buffer::compute_uav(&buf_a)]);
            record_buffers(&list.list7, &[Buffer::clamp_after(&buf_a)]);
            list.list.Close().expect("list closed cleanly");

            let n = queue.GetNumStoredMessages();
            let mut texts = Vec::new();
            for i in 0..n {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut storage = vec![0u8; len];
                let ptr = storage.as_mut_ptr().cast();
                if queue.GetMessage(i, Some(ptr), &mut len).is_ok() {
                    let msg = &*ptr;
                    let desc = std::slice::from_raw_parts(msg.pDescription, msg.DescriptionByteLength.saturating_sub(1));
                    texts.push(String::from_utf8_lossy(desc).into_owned());
                }
            }
            assert_eq!(n, 0, "D3D12 debug layer reported messages: {texts:#?}");
        }
    }
}
