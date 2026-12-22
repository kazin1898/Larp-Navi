# Building Larp-Navi v16.9.1 (RDNA 1)

🌐 [Português (BR)](BUILD.md) | **English**

Use a clean checkout of tag `v16.9.1` on Windows x64, outside any game installation folder. Install stable Rust for MSVC, Visual Studio 2022 Build Tools with C++, Windows SDK, DXC (`dxc.exe` and `dxil.dll`), and .NET Framework 4. Run from an x64 Developer PowerShell.

## Runtime

```powershell
$env:RUSTFLAGS = '-C target-cpu=x86-64-v3'
cargo build --locked --release -p larp
```

The release profile enables full LTO. The output binary is `target\release\larp.exe`. Do not enable diagnostic Cargo features. On the first build, the build script fetches and verifies shaders from FidelityFX SDK 2.4.0. For offline builds, vendor Cargo dependencies and set `LARP_FFX_DIR` to the verified shader folder as described in [patches/README.md](patches/README.md), then pass `--offline`.

## Launchers & Offline Tests

```powershell
.\launcher\build.cmd
cargo test --locked --workspace --no-fail-fast -- --test-threads=2
```

`build.cmd` outputs `Larp-Navi.exe` and `Larp-Navi Seletor.exe` in the parent directory of the launcher sources (`launcher-src` inside the release package). Verify [the test matrix](launcher/README.md#test-oracle) with `-ExtraStates` and synthetic data. The common profile writes `LARP_MESH_EMU_MB=4`, `LARP_MESH_COMPACT_MB=4`, and `LARP_MESH_EMU_RING=40` (combined with the built-in 4 × 12 MiB jumbo slots via `LARP_MESH_EMU_JUMBO_MB=12` for 34 regular + 4 jumbo = 325 MiB and 501 groups for 25,088-byte terrain shaders). Compare `Larp-Navi.exe --dry-run` against `Larp-Navi Seletor.exe --dry-run --choices 2/8/1`, both with and without `--sem-mouse`.

## Packaging

External redistributables are not stored in this repository. v16.9.1 preserves the layout, scripts, redistributable DLLs, replacement shaders, and licenses from the [v16.7 package](https://github.com/kazin1898/Larp-Navi/releases/tag/v16.7). Start from a verified original ZIP rather than a played installation. Update `bin\larp.exe`, the launcher sources, both launcher executables, and the documentation. Never bundle the test oracle, PDB debug symbols, game files, personal configs, saves, logs, or caches. Generate the final SHA-256 checksum with `Get-FileHash -Algorithm SHA256`.
