# Larp-Navi launchers

C# sources of the two launchers in the package root. `Larp-Navi Seletor.exe` is the entry point; `Larp-Navi.exe` is the one-click launcher (Seletor choices `2 / 8 / 1`). Both write `user.env`, switch `data\7952987A\settings.ini` and start `bin\launch.ps1` on their own; they do not call any `.cmd` file.

| File | What it is |
|---|---|
| `LarpNaviCore.cs` | Shared code: the choice behind each key, the `user.env` lines, the `settings.ini` / `settings.mode` switch (with `settings.rdna1.ini`), the first-run game folder picker and the `launch.ps1` run. |
| `LarpNaviSeletor.cs` | The Seletor window (keyboard, mouse, XInput controller). |
| `LarpNaviControls.cs` | The Controls window of the Seletor (per-action keys in `controls.ini`). Its `K(...)` / `V(...)` tables mirror `CONTROLS`, `parse_vk` and `vk_name` in `crates/larp-hle/src/modules/gameinput/mouse.rs`; the test `launcher_table_matches_controls` there compares them, so keep one row per line. |
| `LarpNavi.cs` | The one-click launcher. |
| `build.cmd` | Builds both exes with the .NET Framework 4 `csc.exe` that ships with Windows, one folder above this one (in the package this folder is `launcher-src\`). |
| `larp-navi.ico`, `make-ico.ps1` | The icon and the script that made it. |
| `test-oracle/` | The test oracle (below). Not shipped in the release zip. |

## Test oracle

Na v16.9.1, tanto o perfil comum dos dois executáveis quanto os valores esperados no oráculo usam `LARP_MESH_EMU_MB=4`, `LARP_MESH_COMPACT_MB=4` e `LARP_MESH_EMU_RING=40`. Com os 4 slots jumbo dedicados de 12 MiB (`LARP_MESH_EMU_JUMBO_MB=12` por padrão no runtime), o MeshEmu troca automaticamente 6 slots regulares pelos 4 slots jumbo, resultando em 34 slots regulares + 4 slots jumbo = 325 MiB exatos (neutro em VRAM) e capacidade de 501 grupos para shaders pesados de terreno (25.088 bytes/grupo). O oráculo acompanha essa mudança de perfil; a comparação de linhas e dos arquivos de configuração continua estrita.

The launchers reproduce the old text-mode selector, `Jogar - RDNA1 v8 XeSS (Escolher Qualidade).cmd`. The `.cmd` launchers were removed from the package in v16.7, but a copy of that selector is kept in [`test-oracle/`](test-oracle/) so launcher changes can still be checked against it. It is not part of the release zip and is not meant for playing.

[`test-oracle/matrix.ps1`](test-oracle/matrix.ps1) runs the oracle and `Larp-Navi Seletor.exe --dry-run` side by side in scratch folders, for all 171 combinations the `.cmd` accepts in 6 starting states of `data\7952987A` (plus 18 with `-ExtraStates`), with and without `--sem-mouse`. It never starts the game:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File launcher\test-oracle\matrix.ps1 `
  -Seletor "<package>\Larp-Navi Seletor.exe" -Work <empty scratch folder> -Out matrix.csv -ExtraStates
```

A launcher change passes when every row has `env_ok`, `settings_ok`, `dryrun_igual` and the `semmouse_*` columns true and all exit codes 0: the generated `user.env` differs only in line 1 (the comment naming who wrote it), and `settings.ini` / `settings.mode` / `settings.rdna1.ini` match byte for byte. A deliberate change to the presets needs the same change in the oracle first.

Hidden test options: `"Larp-Navi Seletor.exe" --dry-run <file.env> [<data\7952987A folder>] --choices 2/8/1 [--sem-mouse]` and `Larp-Navi.exe --dry-run <file.env> [<data\7952987A folder>] [--sem-mouse]`. They write only the files they are given. `"Larp-Navi Seletor.exe" --test-controls` checks the `controls.ini` code (exit code 0: passed) and touches no file outside the temp folder.
