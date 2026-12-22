# Compilar o Larp-Navi v16.9.1 (RDNA 1)

🌐 **Português (BR)** | [English](BUILD.en.md)

Use um checkout limpo da tag `v16.9.1` no Windows x64, fora de uma instalação do jogo. Instale Rust estável para MSVC, Visual Studio 2022 Build Tools com C++, Windows SDK, DXC (`dxc.exe` e `dxil.dll`) e .NET Framework 4. Execute no PowerShell de desenvolvedor x64.

## Runtime

```powershell
$env:RUSTFLAGS = '-C target-cpu=x86-64-v3'
cargo build --locked --release -p larp
```

O perfil release usa LTO completo. A saída padrão é `target\release\larp.exe`. Não habilite recursos de diagnóstico. Na primeira compilação, o build busca e verifica os shaders do FidelityFX SDK 2.4.0. Para compilar offline, prepare as dependências do Cargo e indique a pasta verificada em `LARP_FFX_DIR` conforme [patches/README.md](patches/README.md). Acrescente `--offline` ao comando.

## Launchers e testes sem o jogo

```powershell
.\launcher\build.cmd
cargo test --locked --workspace --no-fail-fast -- --test-threads=2
```

O script gera `Larp-Navi.exe` e `Larp-Navi Seletor.exe` acima da pasta de fontes. No pacote, ela se chama `launcher-src`. Confira [a matriz de testes](launcher/README.md#test-oracle) com `-ExtraStates` e dados sintéticos. O perfil comum escreve `LARP_MESH_EMU_MB=4`, `LARP_MESH_COMPACT_MB=4` e `LARP_MESH_EMU_RING=40` (com 4 slots jumbo de 12 MiB por padrão via `LARP_MESH_EMU_JUMBO_MB=12`, resultando em 34 slots regulares + 4 jumbo = 325 MiB e 501 grupos para terreno de 25.088 bytes/grupo). Compare o `--dry-run` do launcher de um clique com o do Seletor em `--choices 2/8/1`, também com `--sem-mouse`.

## Pacote

Os binários externos não ficam neste repositório. A v16.9.1 mantém a estrutura, os scripts, as DLLs redistribuíveis, os shaders de substituição e as licenças do [pacote v16.7](https://github.com/kazin1898/Larp-Navi/releases/tag/v16.7). Use um ZIP original verificado, não uma instalação usada. Atualize `bin\larp.exe`, as fontes dos launchers, os dois executáveis e a documentação. Não inclua o oráculo de testes, símbolos de depuração, dados do jogo, configurações pessoais, saves, logs ou caches. Gere o SHA-256 do ZIP final com `Get-FileHash -Algorithm SHA256`.
