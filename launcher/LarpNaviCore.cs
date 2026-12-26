// LarpNaviCore.cs - codigo comum do Larp-Navi.exe (um clique) e do Larp-Navi Seletor.exe (v17).
// Gera user.env, aplica settings.ini/settings.mode (sem nunca tocar em saves) e inicia bin\launch.ps1.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

// Configuracao completa da v17:
//   Preset: 1 = RDNA 1 Otimizado, 2 = Series S Nativo, 3 = Series X Nativo
//   Resolution: "1280x720", "1664x936", "1920x1080", "2560x1440"
//   UpscalerEngine: "xess", "fsr", "off" (TAAU nativo)
//   UpscalerScale: "ultra performance", "performance", "balanced", "quality", "ultra quality", "native", "default"
//   Fg: 0 = Off, 1 = XeSS 2x, 2 = XeSS 3x, 3 = XeSS 4x, 4 = MVFG 3x, 5 = MVFG 4x, 6 = MVFG 6x, 7 = FSR 2x, 8 = MVFG 2x
//   SemMouse: desliga mouse e teclado no jogo (LARP_KBM=0)
//   SkipUntouchedLists: LARP_OPT_SKIP_UNTOUCHED_LISTS=1 (padrao v17 ON)
//   OneQueue: LARP_ONE_QUEUE=1 (avancado, padrao OFF)
//   CardTimes: LARP_CARD_TIMES=1 (perfilador GPU, padrao OFF)
sealed class Escolha
{
    public static readonly string[] ResolucoesValidas = { "1280x720", "1664x936", "1920x1080", "2560x1440" };
    public static readonly string[] EscalasValidas = { "ultra performance", "performance", "balanced", "quality", "ultra quality", "native" };

    public readonly int Preset, Fg;
    public readonly string Resolution;
    public readonly string UpscalerEngine, UpscalerScale;
    public readonly bool SemMouse, SkipUntouchedLists, OneQueue, CardTimes;

    // Campos derivados para user.env / settings.ini / dry-run
    public readonly string PresetMode, PresetLabel, ConsoleArg;
    public readonly string UpscalerLabel;
    public readonly string FgGen = "off", FgMult = "off", XessFgNum = "", FgLabel = "Desligado - FPS nativo";

    // Construtor principal v17 (suporta todas as combinacoes de motor + escala + resolucao + MVFG 2x).
    public Escolha(
        int preset,
        string upscalerEngine,
        string upscalerScale,
        int fg,
        string resolution = "1920x1080",
        bool semMouse = false,
        bool skipUntouchedLists = true,
        bool oneQueue = false,
        bool cardTimes = false)
    {
        if (preset < 1 || preset > 3) throw new ArgumentException("preset vai de 1 a 3, nao " + preset);
        if (fg < 0 || fg > 8) throw new ArgumentException("frame gen vai de 0 a 8, nao " + fg);

        Preset = preset;
        Fg = fg;
        Resolution = NormalizarResolucao(resolution);
        SemMouse = semMouse;
        SkipUntouchedLists = skipUntouchedLists;
        OneQueue = oneQueue;
        CardTimes = cardTimes;

        string eng = (upscalerEngine ?? "xess").Trim().ToLowerInvariant();
        if (eng != "xess" && eng != "fsr" && eng != "off") eng = "xess";
        UpscalerEngine = eng;

        if (eng == "off")
        {
            UpscalerScale = "default";
        }
        else
        {
            string sc = (upscalerScale ?? "quality").Trim().ToLowerInvariant();
            if (Array.IndexOf(EscalasValidas, sc) < 0) sc = "quality";
            UpscalerScale = sc;
        }

        switch (preset)
        {
            case 1: PresetMode = "rdna1"; PresetLabel = "RDNA1 Otimizado - Series S"; ConsoleArg = "-SeriesS"; break;
            case 2: PresetMode = "stock_s"; PresetLabel = "Xbox Series S NATIVO - Sem cortes"; ConsoleArg = "-SeriesS"; break;
            default: PresetMode = "stock_x"; PresetLabel = "Xbox Series X NATIVO - Sem cortes"; ConsoleArg = ""; break;
        }

        if (UpscalerEngine == "off")
        {
            UpscalerLabel = "TAAU Nativo do Console - sem FG";
        }
        else
        {
            string engineName = UpscalerEngine == "fsr" ? "AMD FSR 3.1" : "XeSS";
            UpscalerLabel = engineName + " " + LabelEscala(UpscalerScale);
        }

        if (!TemFg) return;
        switch (fg)
        {
            case 1: FgGen = "xess"; FgMult = "2x"; XessFgNum = "2"; FgLabel = "Intel XeSS-FG 2x + XeLL"; break;
            case 2: FgGen = "xess"; FgMult = "3x"; XessFgNum = "3"; FgLabel = "Intel XeSS-FG 3x + XeLL"; break;
            case 3: FgGen = "xess"; FgMult = "4x"; XessFgNum = "4"; FgLabel = "Intel XeSS-FG 4x + XeLL"; break;
            case 4: FgGen = "mvfg"; FgMult = "3x"; FgLabel = "MVFG 3x real"; break;
            case 5: FgGen = "mvfg"; FgMult = "4x"; FgLabel = "MVFG 4x real"; break;
            case 6: FgGen = "mvfg"; FgMult = "6x"; FgLabel = "MVFG 6x real"; break;
            case 7: FgGen = "fsr"; FgMult = "2x"; FgLabel = "AMD FSR 3.1 FG 2x"; break;
            case 8: FgGen = "mvfg"; FgMult = "2x"; FgLabel = "MVFG 2x real"; break;
        }
    }

    // Construtor de compatibilidade com teclas legadas (preset 1-3, upscaler 1-8, fg 0-8).
    public static Escolha FromLegacy(int preset, int upscaler, int fg, bool semMouse = false, string resolution = "1920x1080", bool skipUntouchedLists = true)
    {
        if (upscaler < 1 || upscaler > 8) throw new ArgumentException("upscaler vai de 1 a 8, nao " + upscaler);
        string eng = "xess";
        string sc = "quality";
        switch (upscaler)
        {
            case 1: sc = "ultra performance"; break;
            case 2: sc = "performance"; break;
            case 3: sc = "balanced"; break;
            case 4: sc = "quality"; break;
            case 5: sc = "ultra quality"; break;
            case 6: sc = "native"; break;
            case 7: eng = "off"; sc = "default"; break;
            default: eng = "fsr"; sc = "native"; break;
        }
        return new Escolha(preset, eng, sc, fg, resolution, semMouse, skipUntouchedLists, false, false);
    }

    public static string NormalizarResolucao(string r)
    {
        if (string.IsNullOrEmpty(r)) return "1920x1080";
        string t = r.Trim().ToLowerInvariant();
        if (t == "720p") return "1280x720";
        if (t == "936p" || t == "900p") return "1664x936";
        if (t == "1080p") return "1920x1080";
        if (t == "1440p") return "2560x1440";
        if (Array.IndexOf(ResolucoesValidas, t) >= 0) return t;
        return "1920x1080";
    }

    public static string LabelEscala(string sc)
    {
        switch (sc)
        {
            case "ultra performance": return "Ultra Performance - 33%";
            case "performance": return "Performance - 50%";
            case "balanced": return "Balanceado - 58%";
            case "quality": return "Qualidade - 67%";
            case "ultra quality": return "Ultra Qualidade - 77%";
            case "native": return "Native AA - 100%";
            default: return "Padrao";
        }
    }

    public static double PercentualEscala(string sc)
    {
        switch (sc)
        {
            case "ultra performance": return 0.3333;
            case "performance": return 0.50;
            case "balanced": return 0.58;
            case "quality": return 0.6667;
            case "ultra quality": return 0.77;
            default: return 1.0;
        }
    }

    public bool TemFg { get { return UpscalerEngine != "off"; } }

    public int LegacyUpscalerCode
    {
        get
        {
            if (UpscalerEngine == "off") return 7;
            if (UpscalerEngine == "fsr" && UpscalerScale == "native") return 8;
            switch (UpscalerScale)
            {
                case "ultra performance": return 1;
                case "performance": return 2;
                case "balanced": return 3;
                case "quality": return 4;
                case "ultra quality": return 5;
                default: return 6;
            }
        }
    }

    public string Codigo
    {
        get
        {
            return Preset + " / " + UpscalerEngine + ":" + UpscalerScale + " / " + (TemFg ? Fg.ToString() : "0") + " @ " + Resolution;
        }
    }

    public string Resumo
    {
        get
        {
            return "Preset: " + PresetLabel + " | Res: " + Resolution + " | Upscaler: " + UpscalerLabel + " | FG: " + FgLabel;
        }
    }

    // Aceita legado ("2/8/1", "1/7") ou v17 ("2/fsr:quality/8@1920x1080").
    public static Escolha Parse(string s)
    {
        string raw = s.Trim();
        string res = "1920x1080";
        int at = raw.IndexOf('@');
        if (at >= 0)
        {
            res = NormalizarResolucao(raw.Substring(at + 1));
            raw = raw.Substring(0, at).Trim();
        }
        string[] p = raw.Split(new[] { '/', ',', ' ' }, StringSplitOptions.RemoveEmptyEntries);
        if (p.Length == 1 && p[0].Length > 1)
        {
            p = new string[p[0].Length];
            for (int i = 0; i < p.Length; i++) p[i] = raw[i].ToString();
        }
        if (p.Length < 2 || p.Length > 3) throw new ArgumentException("escolhas invalidas: " + s);

        int preset = int.Parse(p[0]);
        if (p[1].Contains(":"))
        {
            string[] us = p[1].Split(new[] { ':' }, 2);
            int fg = p.Length == 3 ? int.Parse(p[2]) : 0;
            return new Escolha(preset, us[0], us[1].Replace('_', ' '), fg, res);
        }
        int u = int.Parse(p[1]);
        if (p.Length == 2 && u != 7) throw new ArgumentException("falta o frame gen (0-8): " + s);
        return FromLegacy(preset, u, p.Length == 3 ? int.Parse(p[2]) : 0, false, res);
    }
}

static class LarpCore
{
    public const string CompiledVersion = "v17.4";
    public static readonly string AppVersion = DetectAppVersion();
    public const string RepoOwner = "kazin1898";
    public const string RepoName = "Larp-Navi";
    public const string StockIniLine = "; Preset NATIVO do console - todas as opcoes graficas no padrao original";
    public const string ArquivoUltima = "Larp-Navi Seletor.ini";

    public static string ParseBuildTxtVersion(string firstLine)
    {
        if (string.IsNullOrEmpty(firstLine)) return null;
        Match m = Regex.Match(firstLine, @"Larp-Navi\s+(v\d+(?:\.\d+)+)\b", RegexOptions.IgnoreCase);
        return m.Success ? m.Groups[1].Value : null;
    }

    static string DetectAppVersion()
    {
        try
        {
            string buildTxt = Path.Combine(PastaDoExe(), "BUILD.txt");
            if (File.Exists(buildTxt))
            {
                using (var sr = new StreamReader(buildTxt, Encoding.UTF8))
                {
                    string v = ParseBuildTxtVersion(sr.ReadLine());
                    if (!string.IsNullOrEmpty(v)) return v;
                }
            }
        }
        catch { }
        return CompiledVersion;
    }

    static readonly string[] Comuns =
    {
        "LARP_PIPELINE_NO_HOLD=1",
        "LARP_PIPELINE_WAIT_MS=4",
        "LARP_PRELOAD_THREADS=6",
        "LARP_LASTING_LIVE_WAIT_MS=16",
        "LARP_CULL_FIRST=1",
        "LARP_MESH_FAST=1",
        "LARP_MESH_FAST_AMD=1",
        "LARP_MESH_EMU_SYNC=precise",
        "LARP_MESH_EMU_MB=4",
        "LARP_MESH_COMPACT_MB=4",
        "LARP_MESH_EMU_RING=40",
        "LARP_MESH_ROOT_DELTA=1",
        "LARP_EMPTY_WALKS=1",
        "LARP_SKIP_NORT_PROBES=0",
        "LARP_SKIP_PIPELINES=",
        "LARP_AMBIENT_HYBRID=0",
        "LARP_AMBIENT_SHADE=0",
        "LARP_AMBIENT_CHROMA_SCRUB=1",
        "LARP_PAGER_BACKOFF=1",
        "LARP_SUBRENDER_WORKERS=5",
        "LARP_ASYNC_COMPUTE=1",
        "LARP_BARRIER_MERGE=1",
        "LARP_SHADOW_SLABS=1",
        "LARP_COMPACT_TEXTURES=1",
        "LARP_SHED_DXIL=1",
        "LARP_STREAM_NATIVE_POOL=1",
        "LARP_RDNA_FLOAT=1",
        "LARP_F16_HW_CVT=1",
        "LARP_NATIVE_F16=1",
        "LARP_COHERENT_VIEWS=smart",
        "LARP_XESS_SANITIZE=1",
    };

    static readonly string[] SoRdna1 =
    {
        "LARP_SKIP_SHADOW_MESH=keep=3",
        "LARP_SKIP_SHADOW_VS=keep=3",
        "LARP_DYN_LOD=22,28,0.50,0.75",
        "LARP_MIP_BIAS=auto-soft",
    };

    public static Escolha EscolhaPadrao()
    {
        // Padrao seguro v17.1 para RDNA 1: Series S Nativo + 1080p + AMD FSR 3.1 Qualidade + FG Desligado.
        return new Escolha(2, "fsr", "quality", 0, "1920x1080", false, true, false, false);
    }

    public static Escolha LerUltima(string path, out bool en)
    {
        en = IdiomaPadraoIngles();
        Escolha padrao = EscolhaPadrao();
        int preset = padrao.Preset, legacyUpscaler = 0, fg = padrao.Fg;
        string engine = null, scale = null, res = padrao.Resolution;
        bool semMouse = padrao.SemMouse, skipUntouched = padrao.SkipUntouchedLists, oneQueue = padrao.OneQueue, cardTimes = padrao.CardTimes;
        try
        {
            if (File.Exists(path))
            {
                foreach (string linha in File.ReadAllLines(path))
                {
                    string t = linha.Trim();
                    if (t.Length == 0 || t.StartsWith(";") || t.StartsWith("#")) continue;
                    string[] kv = t.Split(new[] { '=' }, 2);
                    if (kv.Length != 2) continue;
                    string k = kv[0].Trim().ToLowerInvariant();
                    string s = kv[1].Trim();
                    int v;
                    switch (k)
                    {
                        case "preset": if (int.TryParse(s, out v) && v >= 1 && v <= 3) preset = v; break;
                        case "upscaler": if (int.TryParse(s, out v) && v >= 1 && v <= 8) legacyUpscaler = v; break;
                        case "engine": engine = s; break;
                        case "scale": scale = s; break;
                        case "resolution": res = Escolha.NormalizarResolucao(s); break;
                        case "fg": if (int.TryParse(s, out v) && v >= 0 && v <= 8) fg = v; break;
                        case "mouse": if (int.TryParse(s, out v) && (v == 0 || v == 1)) semMouse = v == 0; break;
                        case "skip_untouched": if (int.TryParse(s, out v)) skipUntouched = v != 0; break;
                        case "one_queue": if (int.TryParse(s, out v)) oneQueue = v != 0; break;
                        case "card_times": if (int.TryParse(s, out v)) cardTimes = v != 0; break;
                        case "lang": en = string.Equals(s, "en", StringComparison.OrdinalIgnoreCase); break;
                    }
                }
            }
        }
        catch { }

        if (!string.IsNullOrEmpty(engine))
            return new Escolha(preset, engine, scale ?? "quality", fg, res, semMouse, skipUntouched, oneQueue, cardTimes);
        if (legacyUpscaler >= 1 && legacyUpscaler <= 8)
        {
            Escolha leg = Escolha.FromLegacy(preset, legacyUpscaler, fg, semMouse, res, skipUntouched);
            return new Escolha(leg.Preset, leg.UpscalerEngine, leg.UpscalerScale, leg.Fg, leg.Resolution,
                leg.SemMouse, skipUntouched, oneQueue, cardTimes);
        }
        return new Escolha(preset, padrao.UpscalerEngine, padrao.UpscalerScale, fg, res, semMouse, skipUntouched, oneQueue, cardTimes);
    }

    public static void SalvarUltima(string path, Escolha e, bool en)
    {
        try
        {
            var sb = new StringBuilder();
            sb.AppendLine("; Ultima escolha do Larp-Navi Seletor.exe (" + AppVersion + ")");
            sb.AppendLine("lang=" + (en ? "en" : "pt"));
            sb.AppendLine("preset=" + e.Preset);
            sb.AppendLine("resolution=" + e.Resolution);
            sb.AppendLine("engine=" + e.UpscalerEngine);
            sb.AppendLine("scale=" + e.UpscalerScale);
            sb.AppendLine("upscaler=" + e.LegacyUpscalerCode);
            sb.AppendLine("fg=" + e.Fg);
            sb.AppendLine("mouse=" + (e.SemMouse ? 0 : 1));
            sb.AppendLine("skip_untouched=" + (e.SkipUntouchedLists ? 1 : 0));
            sb.AppendLine("one_queue=" + (e.OneQueue ? 1 : 0));
            sb.AppendLine("card_times=" + (e.CardTimes ? 1 : 0));
            File.WriteAllText(path, sb.ToString(), Encoding.ASCII);
        }
        catch { }
    }

    [DllImport("user32.dll")]
    static extern bool AllowSetForegroundWindow(int processId);

    public static bool IdiomaPadraoIngles()
    {
        try
        {
            string name = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName;
            return !string.Equals(name, "pt", StringComparison.OrdinalIgnoreCase);
        }
        catch { return false; }
    }

    public static string PastaDoExe()
    {
        return Path.GetDirectoryName(Path.GetFullPath(Assembly.GetEntryAssembly().Location));
    }

    public const string ExeDoJogo = "game_scarlett_master.exe";

    public static bool GarantirPastaDoJogo(string root, bool en = false)
    {
        string arquivo = Path.Combine(root, "game-dir.txt");
        string atual = LerPastaDoJogo(arquivo);
        if (atual != null && TemJogo(root, atual)) return true;

        Application.EnableVisualStyles();
        if (atual != null)
        {
            MessageBox.Show(
                en
                    ? ("The game folder saved in game-dir.txt does not contain " + ExeDoJogo + ":\n\n" + atual + "\n\nPlease pick the game folder again.")
                    : ("A pasta do jogo salva em game-dir.txt n\u00e3o tem o " + ExeDoJogo + ":\n\n" + atual + "\n\nEscolha a pasta do jogo de novo."),
                "Larp-Navi", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
        return EscolherPastaDoJogo(root, en);
    }

    public static bool EscolherPastaDoJogo(string root, bool en)
    {
        string arquivo = Path.Combine(root, "game-dir.txt");
        string atual = LerPastaDoJogo(arquivo);
        string inicial = atual != null && Directory.Exists(atual)
            ? atual
            : (Directory.GetParent(root) != null ? Directory.GetParent(root).FullName : root);
        while (true)
        {
            string titulo = en
                ? ("Larp-Navi: select the game folder (containing " + ExeDoJogo + ")")
                : ("Larp-Navi: escolha a pasta do jogo (a que tem o " + ExeDoJogo + ")");
            string okLabel = en ? "Use this folder" : "Usar esta pasta";
            string pasta = SeletorDePasta.Escolher(titulo, inicial, okLabel);
            if (pasta == null) return false;
            if (TemJogo(root, pasta))
            {
                File.WriteAllText(arquivo, Path.GetFullPath(pasta) + "\r\n", new UTF8Encoding(true));
                return true;
            }
            MessageBox.Show(
                en
                    ? ("Could not find " + ExeDoJogo + " in:\n\n" + pasta + "\n\nPlease select the folder containing this file.")
                    : ("N\u00e3o achei o " + ExeDoJogo + " em:\n\n" + pasta + "\n\nEscolha a pasta do jogo que tem esse arquivo."),
                "Larp-Navi", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            inicial = pasta;
        }
    }

    public static string LerPastaDoJogo(string arquivo)
    {
        try
        {
            if (!File.Exists(arquivo)) return null;
            using (var r = new StreamReader(arquivo, Encoding.Default, true))
            {
                string linha = r.ReadLine();
                linha = linha == null ? "" : linha.Trim();
                return linha.Length > 0 ? linha : null;
            }
        }
        catch { return null; }
    }

    public static bool TemJogo(string root, string pasta)
    {
        try { return File.Exists(Path.Combine(Path.Combine(root, pasta), ExeDoJogo)); }
        catch { return false; }
    }

    public static List<string> EnvLines(Escolha e, string cabecalho)
    {
        var l = new List<string>();
        l.Add(cabecalho);
        l.Add("# " + e.Resumo);
        l.Add("# Resolucao, upscaler, frame generation e densidades vao para settings.ini (editaveis ao vivo no F10).");
        l.AddRange(Comuns);
        l.Add("LARP_OPT_SKIP_UNTOUCHED_LISTS=" + (e.SkipUntouchedLists ? "1" : "0"));
        if (e.OneQueue) l.Add("LARP_ONE_QUEUE=1");
        l.Add("LARP_CARD_TIMES=" + (e.CardTimes ? "1" : "0"));
        if (e.PresetMode == "rdna1") l.AddRange(SoRdna1);
        l.Add("LARP_FRAME_RATE=");
        if (e.SemMouse) l.Add("LARP_KBM=0");
        return l;
    }

    public const string ArgSemMouse = "--sem-mouse";

    public static bool TirarSemMouse(ref string[] args)
    {
        var resto = new List<string>();
        bool achou = false;
        foreach (string a in args)
        {
            if (string.Equals(a, ArgSemMouse, StringComparison.OrdinalIgnoreCase)) achou = true;
            else resto.Add(a);
        }
        args = resto.ToArray();
        return achou;
    }

    public static void WriteEnv(string path, IList<string> lines)
    {
        var sb = new StringBuilder();
        foreach (string line in lines) sb.Append(line).Append("\r\n");
        File.WriteAllText(path, sb.ToString(), Encoding.ASCII);
    }

    // Troca segura de settings.ini / settings.mode com backup em settings.rdna1.ini. Saves NUNCA sao tocados.
    // Aplica tambem resolucao, upscaler, frame generation e densidades no settings.ini para ficarem editaveis ao vivo no F10.
    public static void ApplySettings(string dataDir, Escolha e)
    {
        if (!Directory.Exists(dataDir)) Directory.CreateDirectory(dataDir);
        string curIni = Path.Combine(dataDir, "settings.ini");
        string rdna1Ini = Path.Combine(dataDir, "settings.rdna1.ini");
        string modeFile = Path.Combine(dataDir, "settings.mode");

        string prevMode = "rdna1";
        if (File.Exists(modeFile))
        {
            using (var r = new StreamReader(modeFile, Encoding.Default))
            {
                string first = r.ReadLine();
                if (!string.IsNullOrEmpty(first)) prevMode = first;
            }
        }
        bool prevStock = string.Equals(prevMode, "stock", StringComparison.OrdinalIgnoreCase);

        if (e.PresetMode == "rdna1")
        {
            if (prevStock)
            {
                if (File.Exists(rdna1Ini)) File.Copy(rdna1Ini, curIni, true);
            }
            else if (File.Exists(curIni)) File.Copy(curIni, rdna1Ini, true);
            File.WriteAllText(modeFile, "rdna1\r\n", Encoding.ASCII);
        }
        else
        {
            if (!prevStock && File.Exists(curIni)) File.Copy(curIni, rdna1Ini, true);
            File.WriteAllText(curIni, StockIniLine + "\r\n", Encoding.ASCII);
            File.WriteAllText(modeFile, "stock\r\n", Encoding.ASCII);
        }

        // Atualiza as chaves de [picture] no settings.ini preservando comentarios e demais ajustes do jogador.
        var updates = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        updates["resolution"] = e.Resolution;
        updates["upscaler"] = e.UpscalerEngine;
        updates["upscaler_mode"] = e.UpscalerEngine == "off" ? "default" : e.UpscalerScale;
        updates["frame_generation"] = e.FgGen == "off" ? "off" : e.FgMult;
        updates["frame_generator"] = e.FgGen == "off" ? "default" : e.FgGen;
        if (e.PresetMode == "rdna1")
        {
            // Semente inicial para RDNA 1 Otimizado caso ainda nao exista no settings.rdna1.ini (editavel ao vivo no F10).
            UpsertPictureSettings(curIni, updates, new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                { "crowd_density", "15%" },
                { "traffic_density", "20%" }
            });
        }
        else
        {
            updates["crowd_density"] = "default";
            updates["traffic_density"] = "default";
            UpsertPictureSettings(curIni, updates, null);
        }
    }

    static void UpsertPictureSettings(string iniPath, Dictionary<string, string> alwaysSet, Dictionary<string, string> seedIfMissing)
    {
        var lines = File.Exists(iniPath) ? new List<string>(File.ReadAllLines(iniPath, Encoding.UTF8)) : new List<string>();
        var found = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        int pictureHeaderIdx = -1;
        int pictureEndIdx = -1;
        bool inPicture = false;

        for (int i = 0; i < lines.Count; i++)
        {
            string t = lines[i].Trim();
            if (t.StartsWith("[") && t.EndsWith("]"))
            {
                if (inPicture && pictureEndIdx < 0) pictureEndIdx = i;
                inPicture = string.Equals(t, "[picture]", StringComparison.OrdinalIgnoreCase);
                if (inPicture) pictureHeaderIdx = i;
                continue;
            }
            if (t.Length == 0 || t.StartsWith(";") || t.StartsWith("#")) continue;
            int eq = t.IndexOf('=');
            if (eq <= 0) continue;
            string k = t.Substring(0, eq).Trim();
            string curVal = t.Substring(eq + 1).Trim();
            if (alwaysSet.ContainsKey(k))
            {
                lines[i] = k + " = " + alwaysSet[k];
                found.Add(k);
            }
            else if (seedIfMissing != null && seedIfMissing.ContainsKey(k))
            {
                if (string.Equals(curVal, "default", StringComparison.OrdinalIgnoreCase))
                    lines[i] = k + " = " + seedIfMissing[k];
                found.Add(k);
            }
        }

        var toInsert = new List<string>();
        foreach (var kv in alwaysSet)
            if (!found.Contains(kv.Key)) toInsert.Add(kv.Key + " = " + kv.Value);
        if (seedIfMissing != null)
        {
            foreach (var kv in seedIfMissing)
                if (!found.Contains(kv.Key)) toInsert.Add(kv.Key + " = " + kv.Value);
        }

        if (toInsert.Count > 0)
        {
            if (pictureHeaderIdx < 0)
            {
                if (lines.Count > 0 && lines[lines.Count - 1].Trim().Length > 0) lines.Add("");
                lines.Add("[picture]");
                lines.AddRange(toInsert);
            }
            else
            {
                int insertAt = pictureEndIdx >= 0 ? pictureEndIdx : lines.Count;
                lines.InsertRange(insertAt, toInsert);
            }
        }

        var sb = new StringBuilder();
        foreach (string line in lines) sb.Append(line).Append("\r\n");
        File.WriteAllText(iniPath, sb.ToString(), new UTF8Encoding(false));
    }

    public static int Jogar(string root, string exeName, string logName, string envHeader, Escolha e, string[] args, bool en = false)
    {
        string logDir = Path.Combine(root, "logs");
        string logPath = Path.Combine(logDir, logName);
        var log = new StringBuilder();
        Action<string> note = delegate(string s) { lock (log) log.AppendLine(DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + "  " + s); };

        int exitCode;
        var errText = new StringBuilder();
        try
        {
            note(exeName + " (" + AppVersion + ") em " + root);
            note(e.Resumo);
            if (e.SemMouse) note("Mouse e teclado: desligados (LARP_KBM=0)");
            ApplySettings(Path.Combine(root, "data", "7952987A"), e);
            WriteEnv(Path.Combine(root, "user.env"), EnvLines(e, envHeader));
            note("user.env e settings.ini escritos");

            string launchPs1 = Path.Combine(root, "bin", "launch.ps1");
            if (!File.Exists(launchPs1)) throw new FileNotFoundException("nao achei " + launchPs1);
            string ps = Path.Combine(Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe");
            if (!File.Exists(ps)) ps = "powershell.exe";

            var argLine = new StringBuilder("-NoProfile -ExecutionPolicy Bypass -File " + Quote(launchPs1));
            if (e.ConsoleArg.Length > 0) argLine.Append(' ').Append(e.ConsoleArg);
            foreach (string a in args) argLine.Append(' ').Append(Quote(a));

            var psi = new ProcessStartInfo(ps, argLine.ToString());
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.WorkingDirectory = root;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;

            AllowSetForegroundWindow(-1);
            note("iniciando: " + ps + " " + argLine);
            using (Process p = Process.Start(psi))
            {
                p.OutputDataReceived += delegate(object s, DataReceivedEventArgs d) { if (d.Data != null) note("ps> " + d.Data); };
                p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs d)
                {
                    if (d.Data == null) return;
                    note("ps! " + d.Data);
                    lock (errText) errText.AppendLine(d.Data);
                };
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                while (!p.WaitForExit(int.MaxValue)) { }
                Thread.Sleep(500);
                exitCode = p.ExitCode;
            }
            note("launch.ps1 terminou, codigo " + exitCode);
        }
        catch (Exception ex)
        {
            exitCode = 1;
            note("ERRO: " + ex.Message);
            lock (errText) errText.AppendLine(ex.Message);
        }

        try
        {
            Directory.CreateDirectory(logDir);
            lock (log) File.WriteAllText(logPath, log.ToString(), new UTF8Encoding(false));
        }
        catch { }

        string err;
        lock (errText) err = errText.ToString().Trim();
        if (exitCode != 0 && err.Length > 0)
        {
            if (err.Length > 1500) err = err.Substring(0, 1500) + "...";
            MessageBox.Show(
                (en ? "Failed to launch the game (exit code " : "O jogo n\u00e3o abriu (c\u00f3digo ") + exitCode + "):\n\n" + err +
                (en ? "\n\nDetails: " : "\n\nDetalhes: ") + logPath,
                "Larp-Navi", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        return exitCode;
    }

    public static string Quote(string a)
    {
        if (a.Length > 0 && a.IndexOfAny(new[] { ' ', '\t', '"' }) < 0) return a;
        return "\"" + a.Replace("\"", "\\\"") + "\"";
    }
}

// Seletor de pastas do Windows (IFileOpenDialog com FOS_PICKFOLDERS).
static class SeletorDePasta
{
    [ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")]
    class FileOpenDialogCo { }

    [ComImport, Guid("42f85136-db7e-439c-85f1-e4075d135fc8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IFileDialog
    {
        [PreserveSig] int Show(IntPtr parent);
        void SetFileTypes(uint count, IntPtr specs);
        void SetFileTypeIndex(uint index);
        void GetFileTypeIndex(out uint index);
        void Advise(IntPtr sink, out uint cookie);
        void Unadvise(uint cookie);
        void SetOptions(uint options);
        void GetOptions(out uint options);
        void SetDefaultFolder(IShellItem item);
        void SetFolder(IShellItem item);
        void GetFolder(out IShellItem item);
        void GetCurrentSelection(out IShellItem item);
        void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name);
        void GetFileName([MarshalAs(UnmanagedType.LPWStr)] out string name);
        void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
        void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
        void SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string label);
        void GetResult(out IShellItem item);
    }

    [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IShellItem
    {
        void BindToHandler(IntPtr pbc, ref Guid bhid, ref Guid riid, out IntPtr ppv);
        void GetParent(out IShellItem parent);
        void GetDisplayName(uint sigdn, [MarshalAs(UnmanagedType.LPWStr)] out string name);
    }

    [DllImport("shell32.dll", CharSet = CharSet.Unicode, PreserveSig = false)]
    static extern void SHCreateItemFromParsingName(string path, IntPtr pbc, ref Guid riid, out IShellItem item);

    const uint FosNoChangeDir = 0x8, FosPickFolders = 0x20, FosForceFileSystem = 0x40, FosPathMustExist = 0x800;
    const uint SigdnFileSysPath = 0x80058000;

    public static string Escolher(string titulo, string inicial, string okLabel = "Usar esta pasta")
    {
        var dlg = (IFileDialog)new FileOpenDialogCo();
        try
        {
            dlg.SetOptions(FosPickFolders | FosForceFileSystem | FosPathMustExist | FosNoChangeDir);
            dlg.SetTitle(titulo);
            dlg.SetOkButtonLabel(okLabel);
            if (Directory.Exists(inicial))
            {
                try
                {
                    Guid iid = typeof(IShellItem).GUID;
                    IShellItem pasta;
                    SHCreateItemFromParsingName(inicial, IntPtr.Zero, ref iid, out pasta);
                    dlg.SetFolder(pasta);
                }
                catch { }
            }
            if (dlg.Show(IntPtr.Zero) != 0) return null;
            IShellItem item;
            dlg.GetResult(out item);
            string caminho;
            item.GetDisplayName(SigdnFileSysPath, out caminho);
            return caminho;
        }
        finally { Marshal.ReleaseComObject(dlg); }
    }
}
