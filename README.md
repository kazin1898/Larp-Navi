# Larp-Navi

🌐 **Português (BR)** | [English](README.en.md)

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Base: LarpCity v1.3.1-amd-rc.4](https://img.shields.io/badge/base-LarpCity%20v1.3.1--amd--rc.4-informational)](https://github.com/larpcity/larp)
[![Target: AMD RDNA 1 (Navi 10 / 14)](https://img.shields.io/badge/target-AMD%20RDNA%201%20(RX%205000)-red)](CREDITS.md)
[![Apoie no Ko-fi](https://img.shields.io/badge/Ko--fi-Apoie%20o%20projeto-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/kazin1898)

**Larp-Navi** é um fork comunitário do [LarpCity](https://github.com/larpcity/larp) voltado para AMD RDNA 1 (RX 5500 XT, 5600 XT, 5700 e 5700 XT), sem Mesh Shaders nem ray tracing em hardware. A base é o **LarpCity v1.3.1-amd-rc.4** com o **larp-nomesh-patch**.

O pacote não contém o jogo. Você precisa da sua própria cópia legal. O projeto não tem vínculo com a desenvolvedora nem com a distribuidora do jogo.

> [!NOTE]
> **Sobre o projeto:** Eu faço o **Larp-Navi** apenas por diversão e sem nenhuma obrigação com o projeto. O objetivo inicial era fazer só uma build privada para eu conseguir jogar na minha própria placa de vídeo, que era mais fraca, e o projeto acabou tomando proporções muito maiores do que a intenção inicial. Agradeço de coração o apoio de todo mundo!

---

## Versão atual: v17.7

[**Baixar Larp-Navi-v17.7-RDNA1.zip**](https://github.com/kazin1898/Larp-Navi/releases/download/v17.7/Larp-Navi-v17.7-RDNA1.zip) · [Notas e SHA256SUMS.txt](https://github.com/kazin1898/Larp-Navi/releases/tag/v17.7) · [Instalação](#instalação-rdna-1) · [Compilação](BUILD.md)

> **Cache de shaders:** quem já está na **v17.5 ou v17.6** atualiza com **ZERO recompilação de shaders (`Cache: NONE`)**. Quem vem da v17.4 ou anterior compila o cache uma única vez (devido aos passes do tradutor RDNA 1 e correções #13/#14 da v17.5).

### v17.7 — Otimizações Profundas de CPU, Streaming SSD L2, Áudio & FastMesh (Zero Corte Gráfico)

- **CPU Thread Placement por papel + MMCSS `"Games"` & isolamento de background (`larp-hle` / `larp-gpu`):**
  - Distribuição automática das threads críticas do frame pelos núcleos físicos (`SetThreadIdealProcessorEx` + `SetThreadSelectedCpuSets` em CPUs assimétricas + MMCSS `"Games"`), isolando workers de background (compilação de pipelines, gravação de blobs, reaper, sweep e threads XMA/DSP de áudio com prioridade elevada) em núcleos secundários/SMT para evitar preempção de `Subrender`/`Render`.
  - Desativação de recompilação silenciosa de shaders em background pelo driver D3D12 via `ID3D12Device6::SetBackgroundProcessingMode(DISABLE_BACKGROUND_WORK)` quando o Modo de Desenvolvedor do Windows permite (`LARP_DRIVER_BG_WORK=1` restaura o padrão).
  - Cópia em bloco na mixagem de áudio (`audio.rs::step`) e eliminação de locks/clones desnecessários em `attach_heap_views`.
- **Cache persistente em SSD L2 para blocos `zlib` do DirectStorage (`cache/dstorage_zlib`):**
  - Persiste em disco blocos `ZLIB` já descompactados (`32 KiB..=4 MiB`, verificado por CRC-32, apenas em SSD/NVMe, limite padrão de `8 GiB` via `LARP_ZLIB_CACHE_GB` preservando ao menos `10 GiB` livres), cortando drasticamente a carga de descompressão na CPU durante streaming de cidade e reduzindo hitches para **0 em 12+ minutos seguidos** de gameplay medido em RX 5500 XT + Ryzen 5 5500.
- **FastMesh (`mesh_emu`) & Pipeline GPU sem perda visual:**
  - **Ordenação em janela (`OPAQUE_SORT_WINDOW = 64`) para G-buffer opaco (`opaque_dw` / classe 3)** com guarda de `DepthBias == 0` e stencil seguro + **chave secundária de localidade de bindings** na Fase 2 (compute), Fase 3 (raster) e jumbo refill — reduzindo trocas de PSO em **~20%** e trocas de Root Signature em **~18%–20%** em cenas densas (`7k–11k` draws) enquanto preserva o Early-Z macro.
  - **Rebalanceamento do pool `mesh_emu` (`36 MiB` arena + `19` slots jumbo + teto direto 75%)** mantendo zero VRAM extra e reduzindo estouros `ring_full`.
  - **Inlining de `copyback::behind` em listas finais `ends_at_write`:** absorve `~5,8` listas de readback/frame direto na última command list aberta da submissão, eliminando quebras de `ExecuteCommandLists`/`Signal` e reduzindo a bolha de `between lists`.
- **Hotpaths de gravação de CPU (`Subrender` / `tablefill` / `draw.rs`):**
  - Cache de layouts de descriptor tables expandido de `64 → 256` slots com hash Fibonacci (`tablefill.rs`), `LocalScratch` com `(heap_key, view)` + `LOCAL_CARVE = 4096` (eliminando ~60.000 lookups de `HashMap` e reduzindo em 4× os locks de `HostList::scratch`/frame) e remoção de checagens redundantes `heapfeed::holds` (~90.000 loads `Acquire`/frame a menos).
- **Novo toggle opcional ao vivo no menu F10: `Heat haze` (Distorção de calor):**
  - Ligado por padrão (zero mudança visual); desligar pula o passe de máscara + deslocamento de calor sem reiniciar o jogo, traduzido nos 11 idiomas.

## Histórico

### v17.6 — Correção do Celular em Interiores (#16), Reflexo em Tempo Real nos Espelhos e Keymapping Contextual no Launcher

- **Corrigida a tela do celular apagando em interiores (Fixes #16):**
  - Piso adaptativo por exposição (`LARP_AMBIENT_EMITTERS=1.0`, `RUNTIME_ONLY`, `< 0,01 ms`) executado logo após `LightMixOutputCS_Scene_Emitters` e `LightMixOutputCS_Scene_Lights` quando o hardware RT está desligado, estimando a irradiância ambiente a partir da textura `1×1` `PS_CalculateExposure` do próprio jogo e aplicando a mesma curva Schlick de autobrilho.
  - Mantém áreas externas, emissores desligados e emissores sem autobrilho intactos bit a bit, mantendo a tela do celular nítida em casas escuras, lojas iluminadas e à noite (sem apagar após ~8s).
- **Reflexo em tempo real nos espelhos sem RT (`LARP_AMBIENT_MIRROR=1.0`, `RUNTIME_ONLY`):**
  - Novo `MirrorPass` (`vs_5_1` + `ps_5_1`, `BLEND_OP_MAX`, `< 0,03 ms` na área scissor do espelho) executado logo após `ps_mirror_volumetric_scattering_transmittance` e antes do `ps_mirror_taa_default`.
  - Injeta a luz ambiente do cômodo (`ambient::around()`) com **AO de profundidade 8-taps** e **sombreamento hemisférico** sobre o G-Buffer planar já rasterizado pelo jogo, suavizado pelo TAA do espelho sem acúmulo e mantendo sol, lâmpadas, céu e espelhos externos intactos.
- **Keymapping contextual por ação (Teclado/Mouse) e editor integrado no Seletor (`v17.6.0.0`):**
  - Suporte no `larp-hle` a binds independentes a pé e no veículo (`foot_*` / `veh_*`) com *latch* de transição de contexto, permitindo separar ações como recarregar, ataque corpo-a-corpo e freio de mão em teclas distintas.
  - Nova aba de **Keymapping** direto no `Larp-Navi Seletor.exe` (pesquisar, remapear, restaurar padrão e salvar em `controls.ini`, acompanhado de `controls.example.ini`).

### v17.5 — Tradutor 100% Nativo RDNA 1, Ganhos de CPU/GPU e Correções Visuais (#13, #14 e Brilho em Portas)

- **Tradutor 100% nativo RDNA 1 (zero shaders legados externos):**
  - Aposentados os 8 shaders legados externos — o Larp-Navi roda 100% no tradutor nativo DXIL para RDNA 1.
  - Novos passes (`T1–T5` + Mina #3): expansão de workgroup (`numthreads(512,1,1)`) + hoisting invariante de loop (`fd465200`: **~−0,60 ms** GPU), guarda uniforme de região (`6318f669`: **−0,135 ms** GPU), relaxamento de NaN-split e análise `wave_uniform_set` ampliada.
  - **Cache e manifesto mais inteligentes (`S1–S4`):** identidade de cache isolada em `larp-shader` (updates apenas em `larp-gpu` preservam 100% do cache) e **53+ variáveis em `RUNTIME_ONLY`**.
- **Correções visuais validadas em hardware (zero cortes gráficos):**
  - **Pneus brancos corrigidos (`Fixes #13`):** revertido o `FMad` em `norm_quotient`/`Snorm` na AMD para o caminho inteiro exato sem divisão + análise de observadores de sinal de zero (`sz_obs` → `!dx.precise FMad(a, b, +0.0)` em 1 ciclo antes de `rcp`/`fdiv`).
  - **Pálpebra esquerda do Jason corrigida (`Fixes #14`):** `LARP_NATIVE_F16=1` passa a operar em modo `PixelOnly` (mantendo o ganho de `half` nos pixel shaders e precisão `f32 + F16_HW_CVT` nos rigs faciais e deformadores neurais em CS/VS/MS; `LARP_NATIVE_F16=all` ativa em todos os estágios).
  - **Brilho branco/leitoso em portas e varandas corrigido:** clamp proporcional em 1 dispatch (`LARP_AMBIENT_AUX_CAP=1.0`, `< 0,15 ms`) nas 5 UAVs auxiliares de `CS_ScreenProbes_TemporalResolve` + teto difuso `LARP_AMBIENT_CAP=1.5` e suporte a `R8G8_UNORM` em `zero_kind` (`LARP_AMBIENT_ONLY=fast`).
  - **Paridade completa com Issues #2/#4/#6/#8/#10** nas flags `RUNTIME_ONLY`.
- **Ganhos de CPU, Copy Queue e GPU:**
  - Hotpaths de gravação de CPU (`A1–A5`) + pre-warm/delta attach híbrido de heap views para trânsito denso (`7.5k–9.5k+` draws/frame).
  - Copy Queue antecipada + deduplicação de uploads em `object_send` (**~394 mil** uploads redundantes eliminados por sessão), coalescência `PreGraphics` na AMD e ordenação de PSO `depth-only` na Fase 3 (`B2/B3/B4`).

### v17.4 — Compilador RDNA 1, Memória/Streaming, Depth Twins 1-Pass, FastMesh 1024-Draw & Correções da Comunidade

- **Compilador de Shaders RDNA 1 (zero cortes gráficos):**
  - **Caminho rápido NaN-checked para `legacy_mul` + destravamento em `SV_Position` e fusão `FMad`:** reduz drasticamente o custo de multiplicações em cadeia e transformações `mat4*vec4` na RDNA 1 (mais de **50%–70%** mais rápido em microbenchmarks de shader).
  - **Colapso de divisão IEEE RDNA 2 (`v_div_scale`/`fmas`/`fixup`) → `fdiv` preciso nativo:** troca ~123 operações emuladas por 1 divisão precisa de hardware.
  - **Instruções nativas RDNA 1:** hint `WaveSize(32)` em compute, preservação de `v_mul_u24/i24`, `Ubfe`/`Ibfe` e `IMin`/`IMax`/`UMin`/`UMax` em hardware, cadeia nativa `f16` `pkrtz`, `norm_quotient` com FMA e eliminação de clamps `UMin` redundantes em buffers AMD nativos e `MESH_EMU_SPACE`.
  - **Otimizações de leitura e FastMesh VS:** SRV hoisting em laços respeitando limite de SGPRs, coalescência ampliada de raw loads (incluindo handles `Select` e view-heap), resgate pós-DCE de FastMesh VS sem uso real de LDS e `v_readfirstlane_b32`.
- **GPU, FastMesh & Depth Twins:**
  - **Depth Twins em 1 passe único (`TwinOut::OnePass` via `SV_StencilRef`):** escreve profundidade e stencil juntos com barreiras agrupadas (`own_use_pair`), reduzindo o tempo do passe em **~25%–30%**.
  - **Arena FastMesh ampliada (`512 → 1024` draws/batch) + Half-Ring Jumbo Refill + `PREP_ARENA_BATCH` em 2 barreiras:** reduz `mesh emulation compute` em mais de **30%** e praticamente zera estouros `ring_full` na arena (**−85%+**).
  - **Ambient GI em tiles com LDS:** reduz o custo do passe de radiância ambiente em quase **40%**.
- **CPU, Memória, Copy Queue & Streaming:**
  - **Cópia esparsa por hash de página 4 KiB (AES-NI) + `LARP_OWNED_MAPPED=0` padrão:** pula **~86%–96%** dos bytes inalterados de `bufobj` sem sobrecarregar cache L3, com envio antecipado da Copy Queue no início do `submit`.
  - **Cache reciclador de 32 MiB no `pager`:** corta **até ~50%** dos page faults durante navegação limpa e reduz travamentos de `VirtualFree`/`VirtualAlloc` no streaming.
  - **Compactação de texturas (`LARP_COMPACT_TEXTURES`) assíncrona em background:** tira picos de `CreatePlacedResource` da thread de envio.
  - **Gravação e descritores muito mais leves:** `flush_mesh_emu` lock-free, `LocalScratch`, tabelas transientes in-place sem seqlock, eliminação de dezenas de milhares de chamadas COM `GetGPUVirtualAddress()` por frame, `Host::sweep` assíncrono, `sparse.rs` sem waits falsos em unmaps (**−22%** waits de fila) e fila `pieces` separada do lock principal.
- **Correções da Comunidade (Issues #4 e #5):**
  - Patches da Issue #4 (race de dispatch de malha, ghosting de carro em FSR FG, `ambient` steady/memory, fechamento limpo de janela e luz de câmera opcional) e heap de views 2M sem teto + shaders parametrizados (Issue #5).

### v17.3 — Wave Bit-Count FastMesh, Async Compute Pre-Flush, `Saturate`/`med3` + `f16` Safe FMad & Ports Upstream

- **Compactação FastMesh via Wave Bit-Count em Hardware (RDNA 1):**
  - Substitui as duas reduções DPP butterfly no epílogo FastMesh pelos intrínsecos de ciclo único em hardware RDNA (`WavePrefixBitCount` / `v_mbcnt`, `WaveAllBitCount` / `s_bcnt1` e `WaveIsFirstLane` / `s_ff1`), validados pelo `dxil.dll` + `dxc` — reduzindo **`mesh emulation compute` em −32% a −41%** (`1,65–1,91 ms → 1,12 ms`).
  - Rebalanceamento neutro em VRAM do `arena_pool_plan`: expande **`jumbo_slots` de `16 → 19`** dentro do mesmo orçamento (`≤ 321 MiB`), cortando wraps de slots jumbo em **−30% a −50%**.
- **Escalonamento de Filas, Async Compute & Copyback Inline:**
  - Sob `LARP_ASYNC_COMPUTE=1`, faz o flush imediato dos envios `pre` (`PreGraphics::flush` + `sends_signal`) logo após as listas de upload em vez de retê-los atrás do passe gráfico pesado — reduzindo **`between lists` em −1,54 a −2,30 ms/frame** (`10,00–10,75 ms → 8,46 ms`) e derrubando waits entre filas (`waits of several kinds`: `0,48–0,76 → 0,12 ms`).
  - **`copyback::behind` inline:** grava o readback direto na última lista gráfica aberta antes do `ExecuteCommandLists` (`~5,2–6,9` listas economizadas/frame).
  - Telemetria leve `queues/frame` em `LARP_CARD_TIMES=1` e correção do curto-circuito `E_ABORT` durante `WARMING` em hits de disco `mesh-fast-cs` (eliminando >26.500 recusas indevidas no log e aquecendo também `mesh-fast-gfx`).
- **Compilador de Shaders (zero perda visual, IEEE/NaN-safe):**
  - **Safe Non-Strict `FMad` em `f16` e cross-block:** estende `contract_non_strict_fmad` para `half` (`dx.op.tertiary.f16(46)`) e `FMul` de uso único entre blocos (fora de laços ou com fator constante), junto com dobras bit-exatas de sinal `half`, `SDiv` por potência de 2 e `dx.op.unary.f16` (`Saturate`/`FAbs`).
  - **Dobras exatas de `Saturate` e `v_med3_f32` / `f16`:** desbloqueia `FMin(FMax(x, 0), 1) → Saturate(x)` e colapso `med3` 100% bit-exatos no caminho `allow_fmad_contract` (padrão AMD sem `fast_fp`), acelerando o compute shader `#1` do jogo (`39f0e9aeb156a61c`) de `1,99–2,05 ms → 1,75–1,92 ms`.
- **Ports de Performance do Upstream (`#5573`, `#5664`, `#2264`, `#4169`, `#5602`):**
  - Pool de command allocators com afinidade por thread (`#5573`) + flag atômica `recording` lock-free; `HeapPass` atômico lock-free antes de `WHOLE_PASS` (`#5664`); convolução particionada de áudio DSP com AVX2+FMA em runtime (`#2264`); batching de cópias lineares de texturas `≤ 64 KiB` (`#4169`); e timeout de `fence_wait_detour` elevado de `1 ms → 25 ms` (`#5602`).

### v17.2 — Arena Linear FastMesh, Deferred Close + Absorção de Listas, Safe FMad & Ambient 3× Mais Rápido

- **Arena Linear Double-Buffered FastMesh + Rebalanceamento Arena-Aware (`LARP_MESH_ARENA=1`):**
  - Alocador linear atômico double-buffered na GPU (`fast_arena[2]`, `2 × 32 MiB`, até **512 draws por batch**) para todos os draws FastMesh `indices_only` (compactados e blended em ordem, diretos e indiretos), ajustável via `LARP_MESH_ARENA_MB`.
  - Planejador `arena_pool_plan` neutro em VRAM: libera a folga do `fast_arena` e do buffer `compact` dos slots regulares para expandir **`jumbo_slots` de `4 → 16` (4×)** e **`regular_slots` de `8 → 13`** dentro do mesmo orçamento (`~321 MiB`), derrubando flushes de `mesh_emu` de ~114–143 para **`~51–64`/frame** (**−55% a −64%**), `ring_full` em **−80%** (`reg = 0`) e elevando `avg_batch` para **`101–145` draws/flush**.
- **Coalescência de Command Lists + Deferred Close (`LARP_MERGE_LISTS=1`):**
  - `cut` / `end_at_write` preguiçosos e gravação deferida de listas leves (`LightBuf`: barreiras, clears, cópias de textura, resolves, bottom-of-pipe writes) com coalescência no envio.
  - **Deferred Close** nas listas gráficas `heavy`: executa a finalização da thread de gravação (`flush_mesh_emu`, `query::close`, `at_close.run`) no `Close()` do título e mantém o command list aberto até `ExecuteCommandLists` para absorver **~64–78 listas `light`/frame** direto no fim da lista `heavy` (respeitando limites `ends_at_write` e `Repeat::syncs`), reduzindo o total de command lists gráficas de **~214 → ~89–97/frame (−56%)** e cortando pela metade `list start` e `lists of one submission`.
- **Compilador de Shaders, Root Flags & Ambient GI (zero perda visual):**
  - **Safe Non-Strict `FMad` (`LARP_SAFE_FMAD=1`) + dobras float IEEE/NaN-safe:** habilita contração segura de `FMad` (incluindo `Sub(Mul, b)` / `Sub(a, Mul)`) e simplificações exatas na RDNA 1 sem `nnan`/`ninf`, preservando `SV_Position`/`SV_Depth*` e transcendentais — reduzindo o tempo dos principais compute shaders em **6%–20%** sem fireflies.
  - **Port do upstream PR `#5497` (`DATA_STATIC_WHILE_SET_AT_EXECUTE`):** marca descritores root somente-leitura (`SLOT_STRIDES`, `SLOT_SHIFTS` e SRVs da Fase 3 do `mesh_emu`) para melhor caching no driver D3D12.
  - **`ambient::gather` & `ambient::raise` ~3× mais rápidos (`0,79 ms → 0,25 ms`):** fatoração algébrica + `[unroll(4)]` no loop quente de `gather` (33M iterações/frame) e cache de depth por probe (`POINTS_Z`), eliminando 4 leituras espalhadas de depth por pixel em `raise` e `reflect_light` com saída bit-idêntica.

### v17.1 — Compactação FastMesh In-Shader, `pieces_copy_queue`, Sliders F10 ao Vivo e Fixes de XeSS-FG / MVFG

- **Otimizações de GPU & Shaders (zero perda de qualidade gráfica):**
  - **Compactação Wave-Atômica FastMesh In-Shader + `fast_ib_pool` contíguo + anel de 128 slots (`LARP_MESH_FAST_COMPACT=1`):** compacta ~90% dos draws de malha rápidos diretamente no epílogo do shader via `private_global` + wave atomics (`60/60` mesh shaders reais do GTA 6 validados no `dxil.dll`), unificando os buffers de índices em um único recurso contíguo (**1 barreira** em vez de 51+), com `INIT_FAST_COMPACT` via bitmask escalar imune ao bug do driver AMD `32.0.21045`. Rebalanceado para **`24 × 256 KiB`** (direct) + **`49 × 4 MiB`** (indirect em `4/4/40`, ou **`37 × 4 MiB`** em `4/4/32`) com **−2 MiB de VRAM**.
  - **Fila dedicada `pieces_copy_queue` (`LARP_SPLIT_PIECES_COPY=1`) + coalescência e barreiras direcionadas:** isola uploads leves de geometria esparsa (`~0,29 MB`) das cópias pesadas de buffer objects (`~22 MB/frame`), junto com coalescência de listas, barreiras direcionadas de buffer, shaders `uint4` da camada e pooling de uploads do overlay (#2268).
  - **Compilador de shaders & Wave32:** port do upstream PR #5460 (`t252` shift packing, passes de IR Wave64/DXIL, mesh lowering) + `wave_base` Wave32 single-lane (`ed8fef0c` + `d2e46a63`) + fixes de segurança em `opt.rs`.
- **Sliders ao vivo no menu F10 + edição desbloqueada:**
  - Novos sliders ao vivo no F10 (**Draw distance scale** `20%–150%`, **Crowd density** `0%–150%` e **Traffic density** `0%–150%`) na aba clássica e na aba Desempenho, com tradução nos 11 idiomas.
  - **Fim do travamento do F10:** o Launcher v17.1 grava resolução, upscaler, escala, Frame Gen e densidades diretamente em `data\7952987A\settings.ini` em vez de travá-los via `LARP_*` no `user.env`, permitindo alternar Upscaler e Frame Generation ao vivo dentro do jogo.
- **Correções de XeSS-FG, HUDless e MVFG:**
  - **XeSS-FG sem vibração / queda de frames:** `MAX_INPUT_COPIES` ampliado de `4` para `8` (evitando esgotamento do pool com `xefg::kept_inputs`) e captura **HUDless real** com lease de leitura até a GPU finalizar.
  - **HUDless com fence/lease + repaint de barras:** evita sobrescrita prematura de slots e artefatos de borda/barras em FSR-FG e MVFG.
  - **MVFG anti-flicker:** desempate atômico (`PASS == 8`), limites ativos da pirâmide e escala A/B ao mudar resolução, mantendo as otimizações de barreiras da v17.1.
- **Refino do Launcher v17.1:**
  - Padrão seguro na primeira execução (`Series S Nativo` + `1080p` + `AMD FSR 3.1 Qualidade` + `Frame Generation Desligado`).
  - `Larp-Navi.exe` abre o Seletor na primeira execução se ainda não configurado e, depois disso, respeita a última escolha salva.
  - Rótulos mais claros e dicas contextuais para `1440p` e Frame Generation.

### v17.0 — Novo Launcher WPF bilingue + Atualizador GitHub + Otimizações RDNA 1 & PengVIn

- **Novo `Larp-Navi Seletor.exe` (WPF acelerado por hardware, 0 dependências externas):**
  - Layout compacto e limpo (`Segoe UI Variable` + DirectWrite), animações 60 FPS (indicador deslizante nas seleções, dropdowns escuros arredondados) e alternância instantânea **PT-BR / English**.
  - **Transparência total dos presets:** **`RDNA 1 Otimizado`** e **`Series S Nativo`** marcados como **★ Recomendado**, com resumo dinâmico do que cada preset corta ou mantém + janela **"Comparar os 3 presets"** lado a lado.
  - **Seletor de resolução de saída** (`720p`, `936p`, `1080p`, `1440p`) com cálculo ao vivo da resolução interna.
  - **Upscaler completo:** Intel XeSS, **AMD FSR 3.1** (todas as 6 escalas, de Ultra Performance a Native AA) e TAAU Nativo.
  - **Frame Generation com `MVFG 2x`** adicionado junto com `MVFG 3x/4x/6x`, `XeSS-FG 2x/3x/4x + XeLL` e `FSR 3.1 FG 2x`.
  - **Botão `↻ Atualizar / Update` direto do GitHub (`kazin1898/Larp-Navi`):** detecta novos releases, valida integridade (ZIP + SHA-256) e atualiza preservando **100% intactos** `data\7952987A\saves`, `game-dir.txt`, `user.ps1`, `Larp-Navi Seletor.ini`, `cache\` e `logs\`.
  - **Modal `⚙ Avançado`:** flags da engine v17 (`LARP_OPT_SKIP_UNTOUCHED_LISTS=1` ativo por padrão, `LARP_ONE_QUEUE`, `LARP_CARD_TIMES`), editor integrado do `user.ps1`, `Pasta do Jogo` e `Abrir play.log`. Navegação completa por mouse, teclado e controle Xbox (XInput).
- **Otimizações de GPU, CPU e Memória (sem corte de qualidade gráfica):**
  - **Split-Pool 3 camadas do `mesh_emu` (`LARP_MESH_SPLIT_POOL=1`):** reaproveita os buffers `output` não usados por draws `indices_only` para expandir o pool de `34 regulares + 4 jumbo` (`38` slots / `325 MiB`) para **`51 fast-only + 8 completos + 4 jumbo` (`63` slots / `324 MiB`, −1 MiB VRAM)** — elevando `avg_batch` de ~23 para `30–36,7` e reduzindo ~30% dos flushes/barreiras Compute↔Graphics.
  - **Coalescência de listas da camada (`LARP_COALESCE_LAYER_LISTS=1`) + `LARP_OPT_SKIP_UNTOUCHED_LISTS=1`:** agrupa uploads da fila gráfica no mesmo `ExecuteCommandLists`, eliminando a bolha de `~2,25 ms` de `mip handles' copies` e cortando `between lists` em ~2,5–3 ms/frame.
  - **Pulo do shader de sombra NVIDIA `191ecaed` na AMD por padrão:** o tradutor nativo é muito mais rápido na RDNA 1 (`~4,3 ms` → `< 0,26 ms`).
  - **Ports do PengVIn-for-RDNA1 para Windows:**
    - `LARP_MESH_COMPACT_STREAMS=1`: compacta outputs não lidos pelo PS no slow-path do `mesh_emu`.
    - `LARP_BVH_BOX_KEYS=1`: ordenação de hits BVH inline com chaves `u32` na AMD.
    - `LARP_MESH_ROOT_DELTA=1`: reuso de root bindings (`output`/`base`/`map`) no `mesh_emu`.
    - **Tuning de baixa RAM no `mimalloc` (`purge_delay=200 ms`, `page_commit_on_demand=1`):** reduz commit de processo em ~0,8–2,1 GB em PCs de 16 GB RAM.
    - **Cache de `zlib` decodificado no DirectStorage (`LARP_INFLATE_CACHE_MB`, 128 MiB automático em 16 GB RAM):** evita reler/descompactar blocos repetidos ao girar a câmera.
    - **Áudio DSP assíncrono (`LARP_DSP_ASYNC=1`):** convolução FFT de reverb em worker threads de prioridade acima do normal com drenagem segura `in_flight`.
    - **`codegen-units = 1` + Fat LTO** no binário release (`−290 KB`, maior inlining entre `larp-hle` e `larp-gpu`).

### v16.9.1 — estabilidade, sombras/terreno sem buracos e slots jumbo neutros em VRAM (`3c6e8e12`)

- **Sem buracos pretos no terreno / slots jumbo neutros em VRAM (`LARP_MESH_EMU_JUMBO_MB=12`):** o MeshEmu dedica 4 slots de 12 MiB para shaders pesados de terreno/tesselação no slow-path (ex.: `795eb95b` com 25.088 B/grupo, que sobe de 167/250 para **501 grupos** com `capskip=0`), trocando automaticamente slots regulares para manter o pool exatamente em **325 MiB** (0 MiB extras de VRAM no perfil `4/4/40` dos launchers: 34 regulares + 4×12 MiB jumbo).
- **Correções de sombras, terreno e janelas distantes (Bug #2):**
  - Precisão de amostragem pontual na cascata solar (`CS_MinMaxGenerateMipMaps`, `LARP_CASCADE_POINT=1`, corrige flicker de sombra em areia/terreno — Issue #9).
  - Correção da máscara de redução (`0x180`) em samplers imediatos de comparação.
  - Reescrita global de desvios negados na AMD (`LARP_AMD_BRANCHES=1`) preservando a proteção contra laços longos.
  - Barreira de sincronização após `CS_DistanceWindowEmissivesCulling`.
- **Blindagem contra crash `a host command list did not close (0x80004005)` (Bug #1 — Issues #4 e #6):** sanitização estrita de Enhanced Barriers em listas `COMPUTE`, sincronização de `slot_map` no MeshEmu e diagnóstico detalhado em `HostList::close`.
- **Guarda defensiva em `XMemFreeDefault`:** validação de alinhamento e cabeçalho antes de liberar blocos de heap (inspirada em `PengVIn-for-RDNA1` `42967ae` / upstream `9006c5bc`).
- **Validado em jogo (RX 5500 XT 8 GB):** buracos poligonais na estrada de terra e flicks de sombra eliminados sem perda de qualidade gráfica nem queda de FPS (`18.3–20.6` FPS nativos / `35.5–40.7` com XeSS-FG 2×, `0` dropped draws).

## Histórico (v16.x)

### v16.9 — terreno em placas AMD (`918d0895`)

- O compilador usa diretamente a condição de reserva de itens em 24 variantes de shader do terreno na AMD. Os destinos do desvio são trocados para manter a lógica e a proteção contra laços longos.
- Os dois launchers reservam 6 MiB para saída e 4 MiB para compactação em 32 posições. Para grupos de 25.088 bytes, cabem 250 em vez de 167.
- Inclui a mudança da v16.8 (`992974ad`): limpeza de texturas de cor descartadas no pool compartilhado nas RX 5000 elegíveis (`LARP_ALIAS_CLEAR_UAV=color`).

### v16.7 — LumeGX-RDNA1 and larp-more-better ports, GPU upload heaps on Windows 11 23H2 (`ac7dc0b4`)
Everything below is **on by default**; each line names its kill switch. The launchers (`Larp-Navi Seletor.exe`, `Larp-Navi.exe`) rewrite `user.env` on every launch, so put kill switches in **`user.ps1`** next to `user.env` (create it; `bin\launch.ps1` runs it after reading `user.env`, and no launcher touches it), one line each, e.g. `$env:LARP_FED_MAPPED = '0'`. Only when you start `series-s.cmd` with your own `user.env` can the `NAME=0` line go in `user.env`.
- **BCPack AVX2 decoder** (larp-more-better `309fb14`): byte for byte the same output as the previous decoder (tests). `LARP_BCPACK_AVX2=0`. The decoded-result store under `cache\dstorage` is rebuilt once.
- **Mip/loaded textures made on the detiling thread** (larp-more-better `309fb14`): `LARP_MIPS_PRECREATE=0`.
- **Depth twins kept** (LumeGX-RDNA1 `d9b9e5e`): copies between a depth texture and its twins left out where both already match. `LARP_TWIN_KEEP=0` (`census` only counts).
- **8 LumeGX-RDNA1 shader replacements** (`d9b9e5e`, SonicRaT's shaders, LumeGX-RDNA1 #45): composite, exposure histogram, deferred and cloth lighting, local-light shadow masks. `LARP_LUMEGX_REPLACE=0` (or a list of hashes).
- **GPU upload heaps on Windows before 24H2** (`D3D12GPUUploadHeapsOnUnsupportedOS`) and every path that uses them: `LARP_GPU_UPLOAD_HEAPS=0` (all paths), `LARP_UPLOAD_HEAPS_OPT_IN=0` (do not ask).
- **Fed graphics heap in card memory the CPU maps** (LumeGX-RDNA1 `d9b9e5e`, from ka1qux/clancy-larp): `LARP_FED_MAPPED=0`.
- **Requirements for the last two on Windows 11 23H2 (and earlier):** Windows **Developer Mode** on (*Settings → System → For developers*) and **Resizable BAR / Smart Access Memory** enabled in the BIOS (and a driver that offers it). Without them Windows does not grant the upload heaps, and `LARP_GPU_UPLOAD_HEAPS` / `LARP_FED_MAPPED` simply stay unused (the old copy paths run); the `GPU upload heaps` and `the title's graphics heap` lines in `logs\play.log` say which. Windows 11 24H2+ offers the heaps without the opt-in.
- **Hitch flight recorder** (larp-more-better `5c6340c`): every frame of 100 ms or more writes a headline and the last frames to `logs\play.log`, with a hitch histogram every minute and at exit. `LARP_FLIGHT_RECORDER=0`; `LARP_FLIGHT_RECORDER_MS` sets the threshold.
- Off unless asked: `LARP_PHASE_LOG=<csv>`, `LARP_SAMPLE=<start s>,<seconds>` (in-process sampling profiler, LumeGX-RDNA1), `LARP_RECORD_TIMES=1` (LumeGX-RDNA1).
- None of these switches invalidates the warm pipeline manifest except `LARP_LUMEGX_REPLACE`, which changes shader code. Details in [`docs/environment-variables.md`](docs/environment-variables.md).
- **First launch after updating is slow, once:** the new build rebuilds the pipeline cache (~85,000 pipelines) and empties the decoded-texture store `cache\dstorage` (~3 GB), which refills while you play. Expect a long load, dark or missing objects for a few minutes, and more streaming hitches in that first session. Judge performance from the second session.
- If something breaks: visual glitch → `LARP_LUMEGX_REPLACE=0` first; black screen, freeze or "device removed" → `LARP_FED_MAPPED=0`, then `LARP_GPU_UPLOAD_HEAPS=0`. Rolling back to v16.4 means restoring its `bin\larp.exe` **and** removing the 14 LumeGX `.dxil` files from `bin\shader-replace\` (v16.4 has no switch for them and would use them).
- Tests (debug): larp-core 51, larp-formats 76, larp-loader 38, larp-hle 435, larp-gpu 680 passed (one failure, `ambient::tests::v100_ambient_pipeline_test`, fails the same way on v16.4), larp bins 152.

### v16.4 — Hide the cursor while playing with a controller (`0ec16b3a`)
- **`LARP_HIDE_CURSOR=auto|always|never`** (default `auto`): while the mouse is not captured (game start, the world map, and after closing the map), the Windows cursor is hidden over the game window whenever the last pointer input came from a controller. Moving the mouse at least 4 px or clicking shows it again, and the next controller input hides it. `always` hides it over the game at all times; `never` keeps the v16.3 behavior. The title bar and window borders keep the normal cursor.
- **`LARP_KBM=0`** (also `off`, `false`, `no`, `desligado`): mouse and keyboard stop being game input (controller only). It forces pad mode (no Raw Input, mouse capture, map mouse, or mouse camera), no keyboard key reaches the title, and the cursor stays hidden over the game. The runtime F10 menu still reads the keyboard. Without the variable nothing changes.
- Input code only (`crates/larp-hle/src/modules/gameinput/`) plus [`docs/environment-variables.md`](docs/environment-variables.md); no rendering changes. Tests: `larp-hle` 435 passed (including 4 new cursor/KBM tests), `larp-gpu` 663 passed.
- In-game verification with a controller is still pending.

### v16.3 — PREP_FAST_BATCH shader fix for the AMD per-lane root-constant bug (`42d0fca2`)
- **Root cause:** on the AMD driver 32.0.21045 (RX 5500 XT), a dynamic index into root constants that differs per lane (`items[i >> 1]`) is treated as uniform, so each `PREP_FAST_BATCH` dispatch only wrote its first 2 items; items 3+ kept indirect args from an earlier draw. FXC emits correct DXBC (`dynamicIndexed`), so the defect is in the driver.
- **Fix (shader only, no host changes):** each lane selects its own `uint4` with an `[unroll]` loop over constant indices, so the DXBC becomes `immediateIndexed` and no per-lane dynamic indexing is left for the driver.
- The v16 PREP grouping is back as an opt-in only, `LARP_MESH_PREP_GROUP=1` (clean with the fixed shader, but no fps gain measured). The default keeps the v16.2 order.
- New GPU test `prep_fast_batch_writes_every_item_of_a_full_dispatch` (`#[ignore]`, needs a D3D12 GPU): fails with the v16.2 shader (52 wrong slots), passes with v16.3.
- In-game (FG off): 14.0 fps, clean over a 685 s stability run, no `0x887A0006`.

### v16.2 — Revert the v16 PREP_GROUP (graphical glitches and GPU hangs) (`abc6dd9f`)
- The v16 `PREP_FAST_BATCH` grouping (shadow base + 32-bit offset, sorted by `args_base`) packed up to 26 items per dispatch and triggered the driver bug above: stretched geometry, car bodies disappearing, flickering sky, and GPU hangs (`DXGI_ERROR_DEVICE_HUNG 0x887A0006`) in 3 of 7 test runs with it versus 0 of 11 without.
- Reverted to the v15 addressing (16-byte-aligned root SRV address, title order) through `mesh_emu::indirect_args_root`. Everything else from v16 is kept.
- If you added `LARP_MESH_EMU_BATCH_LIMIT=1` to `user.env` as a workaround for the v16 glitches, remove it: v16.2 runs at 7.7 fps with it and 14 fps without.
- In-game: 14.1 fps FG off (724 s in the world, no device removal); XeSS-FG 2x 13.4 real / ~26.9 presented fps.

Earlier: **v16** (`3c17f8c3`) VRAM reclaim (alias-pool/copyheaps/ownedslab) and MeshEmu Turbo; **v15** (`26cb0882`) native SM 6.2 half/i16 DXIL (`LARP_NATIVE_F16=1`).

---

## Performance (measured)

Test system: Ryzen 5 5500, 16 GB RAM, Radeon RX 5500 XT 8 GB (Navi 14), AMD driver 32.0.21045.29003. Preset: **Xbox Series S native** (stock in-game settings, no cuts), **1920×1080**, **AMD FSR 3.1 Native AA (100%)** unless noted. Scene: fixed save, parked car at a gas station at dusk, idle camera (no driving), warm pipeline cache. "Real" is rendered frames per second; "presented" includes generated frames.

| Build | Upscaler / frame generation | Real fps | Presented fps |
|---|---|---|---|
| v16 (`3c17f8c3`) | FSR 3.1 Native AA, FG off | 13.2 (with the v16 glitches) | = real |
| v16.2 (`abc6dd9f`) | FSR 3.1 Native AA, FG off | 14.1 (median 14.0, min 13.3 over 724 s) | = real |
| v16.2 (`abc6dd9f`) | FSR 3.1 Native AA + XeSS-FG 2x + XeLL | 13.4 | ~26.9 |
| v16.2 (`abc6dd9f`) | XeSS Quality (67%), FG off — data point, lower internal resolution | 16.4 | = real |
| v16.3 (`42d0fca2`) | FSR 3.1 Native AA, FG off | 13.7–14.0 (3 runs) | = real |

v16.4 only changes input/cursor code and was not benchmarked separately.

**v16.7, first session, author's PC (not comparable with the table above).** One free-roam play session right after updating (17 Dec 2026), on the same PC (Windows 11 23H2, build 22631; upload heaps granted, `LARP_FED_MAPPED` in use, all 8 LumeGX-RDNA1 replacements active). Preset: Xbox Series S native, 1080p output, **Intel XeSS Quality (67%) + XeSS-FG 2x + XeLL**, controller only. It was the **first** launch of the new build, so the pipeline cache had just been rebuilt (it reached 0 pipelines pending before the world loaded) and the `cache\dstorage` store started empty. Numbers from `logs\play.log` over ~8 minutes in the world (93 five-second windows with 500+ draws per frame):

| v16.7 first session | Value |
|---|---|
| Real fps | mean **18.8**, median 18.0 (5-s windows 14.9–29.3) |
| Presented fps (XeSS-FG 2x) | mean **~36**, median 34.5 |
| Hitches ≥ 100 ms (flight recorder) | **8 in the world**: 6 of 100–200 ms, 1 of 200–500 ms, 1 of 865.7 ms (as the world finished loading); none ≥ 1 s. 14 over the whole run (11,021 frames), the other 6 during loading |
| Stability | no device removed, normal exit; its only error lines are 19 `larp_gpu::regions` lines about title memory reads inside GPU-owned buffers, the same kind as in a v16.4 log (21 there) |

Different preset (XeSS 67% instead of FSR Native AA), free roam instead of the fixed scene, and a cold texture store, so this is a first impression, not an A/B against v16.4. A measured A/B with a warm cache is still to be done.

**Where the time goes** (v16.3, FG off, GPU timestamps): the frame is **GPU-bound at ~72 ms** with the graphics queue ~97% busy, while the CPU prepares a frame in ~5 ms. About 60 ms is the game's own 1080p rendering (game compute 25–27 ms, emulated mesh-shader geometry 18–21 ms for ~20 M primitives per frame, regular draws 7–9 ms, RTGI probes ~5 ms, FSR ~2.5 ms); the runtime's own overhead is ~8–10 ms.

### Known Limitations
- **~14 real fps at native 1080p on the RX 5500 XT, GPU-bound.** Even removing all runtime overhead would leave ~62 ms per frame (~16 fps); our estimate for the remaining image-identical optimizations is ~15–16 real fps. 30 real fps is not reachable on this GPU without lowering image quality.
- XeSS-FG 2x roughly doubles presented frames (~25–27 fps), but the real frame rate stays ~13–14 fps.
- **Stutters under investigation:** multi-second hitches were seen late in long sessions while the GPU was mostly idle; suspected streaming of new map areas and RAM pressure (16 GB system). Not confirmed yet.
- Only tested on an RX 5500 XT; other RDNA 1 cards are untested.
- The first launch after replacing `larp.exe` is slower while the pipeline cache is rebuilt for the new build (v16.7 also empties `cache\dstorage` once).
- v16.7: `LARP_FED_MAPPED` and the LumeGX-RDNA1 shader replacements have only one play session behind them (above). The visual match of the replacements has not been checked side by side.

---

## Launchers

Two small Windows launchers sit in the package root. **`Larp-Navi Seletor.exe` is the entry point**; both can be added to Steam as non-Steam games. `series-s.cmd` (with your own `user.env`) is the advanced/manual path. The old `Jogar - *.cmd` launchers, `Medir GPU - *.cmd` and their `perfis\` folder were removed from the package. Source in [`launcher/`](launcher/) (C#, built with the .NET Framework 4 `csc.exe` that ships with Windows).

- **`Larp-Navi Seletor.exe`** — launcher WPF moderno e bilingue (PT-BR / EN) com escolha de preset (e comparação transparente), resolução (`720p`/`936p`/`1080p`/`1440p`), upscaler (XeSS, FSR 3.1 em todas as escalas, TAAU), Frame Gen (incluindo `MVFG 2x`), controle/teclado, **editor integrado de Keymapping contextual (`controls.ini`)**, editor de `user.ps1`, logs e botão **Atualizar** direto do GitHub. Navegável por mouse, teclado ou controle XInput (`A`/`Start` = jogar, `B`/`Esc` = sair). Salva escolhas em `Larp-Navi Seletor.ini`. Log: `logs\larp-navi-seletor.log`.
- **`Larp-Navi.exe`** — one click, no console window. Applies the Seletor's choices `2 / 8 / 1`: Xbox Series S native + AMD FSR 3.1 Native AA + Intel XeSS-FG 2x + XeLL. It rewrites `user.env`, switches `data\7952987A\settings.ini` to the stock preset (keeping the RDNA 1 ini in `settings.rdna1.ini`), runs `bin\launch.ps1 -SeriesS`, waits for the game to close, and returns its exit code. Log: `logs\larp-navi-launcher.log`.
- **First run:** if `game-dir.txt` is missing or does not point to a folder with `game_scarlett_master.exe`, both launchers open the Windows folder picker and save the chosen folder to `game-dir.txt` the same way `configure.cmd` does, then continue. With a valid `game-dir.txt` nothing changes.
- **`--sem-mouse`** (either launcher, e.g. in Steam launch options): turns mouse and keyboard off in the game by appending `LARP_KBM=0` to `user.env`. The Seletor opens with "Desligado" preselected.
- Both launchers rewrite `user.env` and `settings.ini` on every launch, so custom lines and F10 changes saved there are lost; use `series-s.cmd` for custom/A-B setups.
- Steam: *Add a Game → Add a Non-Steam Game → Browse…*, pick the exe, and make sure *Start In* is the package folder. To navigate the Seletor with a DualSense, keep Steam Input on (it is presented as XInput); if the game then shows doubled buttons, disable Steam Input for that shortcut. The Steam overlay may not appear because the game runs as a child process.
- Generated `user.env`/`settings.ini` output was checked against the original text-mode selector `.cmd` (189 of 189 combinations identical). That `.cmd` is kept only as a test oracle in [`launcher/test-oracle/`](launcher/test-oracle/) (not shipped in the zip). Controller navigation and Steam overlay/Steam Input behavior were not verified by us.

---

## Highlights & RDNA 1 Optimizations (`v1` -> `v14.3`)

### Software Mesh Shader Emulation & FastMesh (98%+ Coverage)
- **`larp-nomesh-patch` (`mesh_emu`)**: Compute + Unpack VS software emulation for GPUs lacking hardware Mesh Shaders, tuned with ring sizing (`LARP_MESH_EMU_RING=32`), PS UAV batching, root delta (`LARP_MESH_ROOT_DELTA=1`), and `SV_Position` reuse in `unpack_vs`.
- **FastMesh on AMD (`LARP_MESH_FAST=1`, `LARP_MESH_FAST_AMD=1`)**: Lowers eligible mesh programs directly to vertex shaders with 3-phase batched draws, uniform SOP mask tracking, EXEC-narrowed & lane-copied support, and batched single-wave `PREP_FAST` (Wave32) — unlocking **98.1%** of mesh shaders on RDNA 1.
- **Stage-Scoped Enhanced Barriers (`LARP_MESH_EMU_SYNC=precise`)**: Replaces draining legacy barriers and null UAV barriers in `flush_batch` with stage-scoped Enhanced Barriers, paired with global barrier deduplication/merging (`LARP_BARRIER_MERGE=1`).

### True Hardware Async Compute & Pipeline Scheduling
- **True Async Compute on RDNA 1 (`LARP_ASYNC_COMPUTE=1`, `LARP_SUBRENDER_WORKERS=5`)**: Enables hardware compute queue overlap with COMPUTE-list Enhanced Barrier layout/sync/access sanitization and graphics-only state guards.
- **Stutter & Hitch Elimination**: `LARP_PIPELINE_NO_HOLD=1`, bounded live wait (`LARP_LASTING_LIVE_WAIT_MS`), cull-first pipeline priority (`LARP_CULL_FIRST=1`), pager backoff (`LARP_PAGER_BACKOFF=1`), and EcoQoS disabled.

### Intel XeSS 3.0 SR + HDR Sanitizer + XeSS-FG / XeLL
- **Intel XeSS Super Resolution (DP4a)**: Full `libxess.dll` integration (`LARP_UPSCALER=xess`) alongside AMD FSR 3.1 (`LARP_UPSCALER=fsr`), DLSS, and DittoSR.
- **1-Pass HDR NaN/Inf Color Sanitizer (`LARP_XESS_SANITIZE=1`, v14.3)**: Repairs NaN, Inf, negative, and FP16-overflow texels via a clean 3x3 neighbor average right before `xessD3D12Execute` without altering valid pixels — eliminating neon cyan/blue/purple/white bloom blowups on Intel XeSS DP4a.
- **Frame Generation**: Supports **Intel XeSS-FG + XeLL** (`LARP_FRAME_GENERATOR=xess`, `LARP_XESS_FG=2..4`), **AMD FSR 3.1 FG**, and **MVFG** (`2x`–`6x`).

### Shader Compiler & RDNA Native Float Fast-Paths
- **DXIL Optimizer Passes**: `INT_RANGE`, `IDIOMS`, `GUARDS`, `WIDE`, `DOM_LOADS`, `amd_branches` Radeon driver workarounds, and `LARP_KILLS_GO_ON`.
- **Native RDNA Float & F16 (`LARP_RDNA_FLOAT=1`, `LARP_F16_HW_CVT=1`)**: Hardware `MAX_MIN`, `MED3`, `Saturate`, `FRACT`, bounded `LEGACY`, and bit-exact `f16native` / HW F16 conversions.
- **Smart L0 Cache Recovery (`LARP_COHERENT_VIEWS=smart`)**: Preserves visual stability without full L0 cache thrashing.

### 8 GB VRAM Management & Anti-Spill
- **Texture Heap Compaction (`LARP_COMPACT_TEXTURES=1`)** with near-band protection, `LARP_SHADOW_SLABS=1`, staging sweeper cap, heap OOM retry / emergency release, and DXIL memory shedding (`LARP_SHED_DXIL=1`).
- **Native Total Pool + Large-Category Scaling (`LARP_STREAM_NATIVE_POOL=1`)**: Preserves the native total streaming pool while scaling large categories (>32 MiB) to fix streaming starvation, texture pop-in, and `+0x2279daa` deadlocks on 8 GB cards.

### Lighting, Non-RT Cleanup & Dynamic Scaling
- **Clean Non-RT GI / ScreenProbes**: `LARP_EMPTY_WALKS=1`, `LARP_AMBIENT_CHROMA_SCRUB=1`, indirect `CS_RayMiss` skip, and safe ambient cardzones without fireflies or speckles.
- **Aura Dynamic LOD & Density Hooks**: Median/floor `LARP_DYN_LOD`, `LARP_MIP_BIAS=auto-soft`, `LARP_CROWD_DENSITY`, and `LARP_TRAFFIC_DENSITY`.
- **Release Build Optimization**: Fat LTO + `target-cpu=x86-64-v3`.

---

## Instalação (RDNA 1)

Requisitos: Windows 10/11 x64, CPU x86-64-v3, GPU AMD RDNA 1, Visual C++ Redistributable 2015–2022 x64 e uma cópia legal do jogo.

1. Baixe o ZIP da [**v17.7**](https://github.com/kazin1898/Larp-Navi/releases/tag/v17.7) (ou clique em **`↻ Atualizar`** se já estiver na v17.0+). Compare `Get-FileHash .\Larp-Navi-v17.7-RDNA1.zip -Algorithm SHA256` com `SHA256SUMS.txt`. Desbloqueie o ZIP em *Propriedades* se necessário e extraia em uma pasta nova com permissão de escrita.
2. Abra **Larp-Navi Seletor.exe** e indique a pasta com `game_scarlett_master.exe`. Escolha o perfil, resolução, upscaler, Frame Gen (e, se quiser, ajuste seus atalhos na aba de **Keymapping**) e pressione **JOGAR**. Depois de configurado, **Larp-Navi.exe** inicia em um clique respeitando sua última escolha salva.
3. Nas próximas versões, você pode atualizar direto pelo botão **`↻ Atualizar`** no topo do `Larp-Navi Seletor.exe` (preserva `saves`, `game-dir.txt`, `user.ps1`, `controls.ini` e `cache\`).

**Atualização:** mantenha a pasta antiga e um backup separado de `data\`. Não sobreponha instalações nem reutilize caches antigos. Os launchers reescrevem `user.env`; um `user.ps1` local é lido depois e pode anular o novo perfil. Para uso manual com `series-s.cmd`, adapte o [exemplo de configuração](tools/rdna1/user.rdna1.example.env). As versões [v16.9](https://github.com/kazin1898/Larp-Navi/releases/tag/v16.9) e [v16.7](https://github.com/kazin1898/Larp-Navi/releases/tag/v16.7) continuam disponíveis.

### Exemplo manual de `user.env` (8 GB RDNA 1)

```ini
LARP_PIPELINE_NO_HOLD=1
LARP_PIPELINE_WAIT_MS=4
LARP_PRELOAD_THREADS=6
LARP_LASTING_LIVE_WAIT_MS=16
LARP_CULL_FIRST=1
LARP_MESH_FAST=1
LARP_MESH_FAST_AMD=1
LARP_MESH_EMU_SYNC=precise
LARP_MESH_EMU_MB=4
LARP_MESH_COMPACT_MB=4
LARP_MESH_EMU_RING=40
LARP_MESH_ROOT_DELTA=1
LARP_OPT_SKIP_UNTOUCHED_LISTS=0
LARP_EMPTY_WALKS=1
LARP_AMBIENT_HYBRID=0
LARP_AMBIENT_SHADE=0
LARP_AMBIENT_CHROMA_SCRUB=1
LARP_PAGER_BACKOFF=1
LARP_SUBRENDER_WORKERS=5
LARP_ASYNC_COMPUTE=1
LARP_BARRIER_MERGE=1
LARP_SHADOW_SLABS=1
LARP_COMPACT_TEXTURES=1
LARP_SHED_DXIL=1
LARP_STREAM_NATIVE_POOL=1
LARP_RDNA_FLOAT=1
LARP_F16_HW_CVT=1
LARP_COHERENT_VIEWS=smart
LARP_XESS_SANITIZE=1
LARP_RESOLUTION=1920x1080
LARP_UPSCALER=xess
LARP_UPSCALER_SCALE=performance
```

Full documentation on setup, troubleshooting, controls, and environment variables is preserved in `docs/`:
- [Setup, Quick Start & Save Migration](docs/setup-and-quickstart.md)
- [Troubleshooting, Exit Codes & Crash Offsets](docs/troubleshooting-and-crashes.md)
- [Controls, Mouse & Keyboard, DualSense & Mods](docs/controls-and-input.md)
- [Frame Generation](docs/frame-generation.md)
- [CLI & Environment Variables Reference](docs/environment-variables.md)
- [Community FAQ](docs/faq.md)

---

## Compilação

Veja [BUILD.md](BUILD.md) para os requisitos, o build do runtime e os testes offline dos launchers.

---

## Credits & Upstream Projects

Larp-Navi is only possible thanks to the extraordinary work of the upstream projects and community forks it builds upon. See **[CREDITS.md](CREDITS.md)** for the complete per-project attribution table.

### Core Foundations & Direct Base Projects
- **[LarpCity (`larpcity/larp`)](https://github.com/larpcity/larp)** (`GPL-3.0-or-later`) — direct upstream base (`v1.3.1-amd-rc.4`, commit `2554c234`), core engine, AMD RC4 pipeline, UI/localisation, `LARP_KILLS_GO_ON` (`#3535`), compaction / native total pool (`#5691`), population density hooks (`@ZerefDragnee1l`), and all LarpCity maintainers & contributors.
- **[larp-nomesh-patch (`cgz12345/larp-nomesh-patch`)](https://github.com/cgz12345/larp-nomesh-patch)** (`GPL-3.0-or-later`) — software mesh-shader emulation (`mesh_emu` compute + unpack VS and FastMesh foundations) enabling pre-RDNA 2 GPUs to run the title.
- **[VIctory (`Marvisak/VIctory`)](https://github.com/Marvisak/VIctory)** (`GPL-3.0-or-later`) and **CNF (`larp` `1c2a608`, `GPL-3.0-or-later`)** — original upstream compatibility layer foundations.

### Community Forks & Ported Optimizations
- **[PengVIn-for-RDNA1 (`bit-twins/PengVIn-for-RDNA1`)](https://github.com/bit-twins/PengVIn-for-RDNA1)** (`GPL-3.0-or-later`) — v16.9.1/v17.0 Windows ports: `XMemFreeDefault` defensive guard (`42967ae`), `LARP_MESH_COMPACT_STREAMS`, `LARP_BVH_BOX_KEYS`, `mimalloc` low-RAM tuning (`purge_delay=200ms`, `page_commit_on_demand=1`), DirectStorage decoded `zlib` `inflate_cache`, async audio DSP workers (`LARP_DSP_ASYNC`), and `codegen-units=1`.
- **[LumeGX-RDNA1 (`gabztoo/LumeGX-RDNA1`)](https://github.com/gabztoo/LumeGX-RDNA1)** by gabztoo and contributors (`GPL-3.0-or-later`) — `LARP_MESH_EMU_SYNC=precise` (adapted from `LARP_MESH_RECORDS_SYNC`), `LARP_EMPTY_WALKS=1`, and RDNA 1 population hook integration. v16.5–v16.7 ports (`d9b9e5e`): `LARP_FED_MAPPED` (itself from ka1qux/clancy-larp `25f21397`), `LARP_TWIN_KEEP`, `LARP_SAMPLE`, `LARP_RECORD_TIMES`, and the 8 shader replacements behind `LARP_LUMEGX_REPLACE` (SonicRaT's work, LumeGX-RDNA1 #45).
- **[larp-more-better (`larp-more-better/larp-more-better`)](https://github.com/larp-more-better/larp-more-better)** and its contributors (`GPL-3.0-or-later`, derived from larp-frontier) — v16.6/v16.7 ports: the BCPack AVX2 decoder and BMI2 BC7 path (`LARP_BCPACK_AVX2`, `309fb14`), mip texture pre-creation on the detiling thread (`LARP_MIPS_PRECREATE`, `309fb14`), the per-frame phase timeline and hitch flight recorder (`LARP_PHASE_LOG`, `LARP_FLIGHT_RECORDER`, `5c6340c`).
- **[victory-rx580 / Old Wolf (`bymsec/victory-rx580`)](https://github.com/bymsec/victory-rx580)** (`GPL-3.0-or-later`) — FastMesh vertex-shader lowering on AMD (`LARP_MESH_FAST_AMD`), `@lasting_wait` (`LARP_LASTING_LIVE_WAIT_MS`), and cull-first pipeline reference.
- **[Aura / aura-rx580 (`nogueiraaaabb/aura`)](https://github.com/nogueiraaaabb/aura)** (`GPL-3.0-or-later`) — `DYN_LOD` median/floor tuning, native AMD RDNA hardware float fast-paths (`LARP_RDNA_FLOAT`), and verified non-RT ScreenProbes skips.
- **[Vodka (`skuza-oss/vodka`)](https://github.com/skuza-oss/vodka)** & **`VGLALALA/vodka-rdna`** (`GPL-3.0-or-later`) — DXIL optimizer passes (`INT_RANGE`, `IDIOMS`, `GUARDS`, `WIDE`, `DOM_LOADS`), Radeon `amd_branches` workarounds (with `iceboerg00/larp-amd`, `LeagueRaINi` `larp-amd#1026`, `hodenbaer` `vodka#1489`), texture heap compaction (`#947`/`#1008`), native total pool, and `FAST_FP` / `f16native`.
- **[Larp-Fall (`Fall3D2/Larp-Fall`)](https://github.com/Fall3D2/Larp-Fall)**, **[MrEikka/jaxe](https://github.com/MrEikka/jaxe)**, and **[clancy-larp (`ka1qux/clancy-larp`)](https://github.com/ka1qux/clancy-larp)** (`GPL-3.0-or-later`) — Intel XeSS-SR 3.0 & Intel XeSS-FG / XeLL swapchain frame generation (`xess.rs`, `xefg.rs`), MultiQueue / batching inspiration.
- **[`cicicitroen/pascal-gtx10`](https://github.com/cicicitroen/pascal-gtx10)** (`GPL-3.0-or-later`) — non-RT ray clean-miss lowering and shader optimizations.
- **[Darner (`tyr0nsur/Darner`)](https://github.com/tyr0nsur/Darner)**, **[XCL (`ivall/xcl`)](https://github.com/ivall/xcl)**, **ReVIctory** (`staticman256`), **VIctory-Hydra** (`ToLIManl`), **VIctory-Belobug-AMD** (`beloooo`), **VIctory-7900XTX** (`avatarmanz`), **DILIH** (`cullfirst`), **GIMZZY larp V4** (`recguard.rs`), and **MiniXS**.
- **Third-Party SDKs**: [AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) (MIT), Intel XeSS / XeSS-FG / XeLL SDK, and Microsoft DirectX 12 Agility SDK.

---

## Apoie o projeto

O **Larp-Navi** é feito apenas por diversão, sem nenhuma obrigação ou compromisso — começou como uma build privada para a minha própria placa de vídeo e acabou crescendo muito além do esperado. Se o projeto ajudou você na sua GPU AMD RDNA 1 e você quiser apoiar de forma totalmente opcional, muito obrigado pelo apoio de todo mundo:

[![Apoie no Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/kazin1898)

---

## License

Licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE).
