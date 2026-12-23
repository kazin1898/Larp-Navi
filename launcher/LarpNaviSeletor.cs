// Larp-Navi Seletor.exe (v17) - launcher compacto, limpo e bilingue (PT-BR / EN) para RDNA 1.
// Suporta resolucao de saida, todos os modos de XeSS/FSR 3.1/TAAU, MVFG 2x/3x/4x/6x,
// transparencia dos presets (sem promessa de FPS), editor de user.ps1, logs e atualizacao direta via GitHub.
// Navegacao completa por mouse, teclado (setas/Enter/Esc) e controle Xbox (XInput).
// Compilar: launcher\build.cmd.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Larp-Navi Seletor")]
[assembly: AssemblyProduct("Larp-Navi")]
[assembly: AssemblyDescription("GTA VI Larp-Navi v17: launcher RDNA 1 bilingue com update via GitHub")]
[assembly: AssemblyVersion("17.0.0.0")]
[assembly: AssemblyFileVersion("17.0.0.0")]

static class Seletor
{
    const string ExeName = "Larp-Navi Seletor.exe";
    const string LogName = "larp-navi-seletor.log";
    const string ArquivoUltima = "Larp-Navi Seletor.ini";

    [DllImport("user32.dll")]
    static extern bool SetProcessDPIAware();

    static string Cabecalho(Escolha e)
    {
        return "# Gerado automaticamente pelo Larp-Navi Seletor.exe (Larp-Navi RDNA1 v17: " + e.Codigo + ")";
    }

    [STAThread]
    static int Main(string[] args)
    {
        if (args.Length >= 1 && args[0] == "--dry-run") return DryRun(args);
        if (args.Length >= 1 && args[0] == "--test-updater") return TestUpdater();

        bool semMouseArg = LarpCore.TirarSemMouse(ref args);
        string root = LarpCore.PastaDoExe();
        string ultimaPath = Path.Combine(root, ArquivoUltima);
        try { SetProcessDPIAware(); } catch { }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);

        bool en;
        Escolha inicial = LerUltima(ultimaPath, out en);
        if (!LarpCore.GarantirPastaDoJogo(root, en)) return 0;

        if (semMouseArg)
        {
            inicial = new Escolha(
                inicial.Preset, inicial.UpscalerEngine, inicial.UpscalerScale,
                inicial.Fg, inicial.Resolution, true,
                inicial.SkipUntouchedLists, inicial.OneQueue, inicial.CardTimes);
        }

        Escolha escolha;
        bool idiomaFinal = en;
        using (var form = new SeletorForm(root, inicial, en))
        {
            Application.Run(form);
            escolha = form.Resultado;
            idiomaFinal = form.Ingles;
            if (form.Atualizando)
            {
                SalvarUltima(ultimaPath, form.EscolhaAtual(), idiomaFinal);
                return 0;
            }
        }
        if (escolha == null) return 0;

        SalvarUltima(ultimaPath, escolha, idiomaFinal);
        return LarpCore.Jogar(root, ExeName, LogName, Cabecalho(escolha), escolha, args, idiomaFinal);
    }

    static int TestUpdater()
    {
        try
        {
            if (GitHubUpdater.CompareVersions("v17.1", "v17.0") <= 0) throw new Exception("v17.1 > v17.0 failed");
            if (GitHubUpdater.CompareVersions("v17.0.1", "v17.0") <= 0) throw new Exception("v17.0.1 > v17.0 failed");
            if (GitHubUpdater.CompareVersions("v17.0", "v17.0.0") != 0) throw new Exception("v17.0 == v17.0.0 failed");
            if (GitHubUpdater.CompareVersions("v16.9.1", "v17.0") >= 0) throw new Exception("v16.9.1 < v17.0 failed");

            string sample = "{\"tag_name\":\"v17.2\",\"html_url\":\"https://github.com/kazin1898/Larp-Navi/releases/tag/v17.2\"," +
                "\"body\":\"SHA-256: `0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef`\"," +
                "\"assets\":[{\"browser_download_url\":\"https://github.com/kazin1898/Larp-Navi/releases/download/v17.2/Larp-Navi-v17.2-RDNA1.zip\"}]}";
            ReleaseInfo info = GitHubUpdater.ParseReleaseJson(sample, "v17.0");
            if (!info.IsNewer) throw new Exception("expected IsNewer");
            if (info.Tag != "v17.2") throw new Exception("tag mismatch: " + info.Tag);
            if (info.AssetName != "Larp-Navi-v17.2-RDNA1.zip") throw new Exception("asset mismatch: " + info.AssetName);
            if (info.ExpectedSha256 != "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef") throw new Exception("sha mismatch");
            Console.WriteLine("[test-updater] OK");
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("[test-updater] FAIL: " + ex.Message);
            return 1;
        }
    }

    static int DryRun(string[] args)
    {
        try
        {
            string env = null, data = null, choices = null;
            bool semMouse = false;
            for (int i = 1; i < args.Length; i++)
            {
                if (args[i] == "--choices" && i + 1 < args.Length) choices = args[++i];
                else if (args[i] == LarpCore.ArgSemMouse) semMouse = true;
                else if (env == null) env = args[i];
                else if (data == null) data = args[i];
                else throw new ArgumentException("argumento a mais: " + args[i]);
            }
            if (env == null || choices == null)
                throw new ArgumentException("uso: --dry-run <arquivo.env> [<pasta data\\7952987A>] --choices 2/8/1");
            Escolha e = Escolha.Parse(choices);
            if (semMouse)
            {
                e = new Escolha(e.Preset, e.UpscalerEngine, e.UpscalerScale, e.Fg, e.Resolution, true,
                    e.SkipUntouchedLists, e.OneQueue, e.CardTimes);
            }
            if (data != null) LarpCore.ApplySettings(Path.GetFullPath(data), e.PresetMode);
            LarpCore.WriteEnv(Path.GetFullPath(env), LarpCore.EnvLines(e, Cabecalho(e)));
            Console.WriteLine("[dry-run] Preset=" + e.PresetMode + " ConsoleArg=" + e.ConsoleArg +
                " Res=" + e.Resolution + " Upscaler=" + e.UpscalerLabel + " FG=" + e.FgLabel +
                (e.SemMouse ? " MouseTeclado=Desligado" : ""));
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("dry-run: " + ex.Message);
            return 2;
        }
    }

    static Escolha LerUltima(string path, out bool en)
    {
        en = LarpCore.IdiomaPadraoIngles();
        int preset = 2, legacyUpscaler = 4, fg = 1;
        string engine = null, scale = null, res = "1920x1080";
        bool semMouse = false, skipUntouched = true, oneQueue = false, cardTimes = false;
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
        {
            return new Escolha(preset, engine, scale ?? "quality", fg, res, semMouse, skipUntouched, oneQueue, cardTimes);
        }
        Escolha leg = Escolha.FromLegacy(preset, legacyUpscaler, fg, semMouse, res, skipUntouched);
        return new Escolha(leg.Preset, leg.UpscalerEngine, leg.UpscalerScale, leg.Fg, leg.Resolution,
            leg.SemMouse, skipUntouched, oneQueue, cardTimes);
    }

    static void SalvarUltima(string path, Escolha e, bool en)
    {
        try
        {
            var sb = new StringBuilder();
            sb.AppendLine("; Ultima escolha do Larp-Navi Seletor.exe (v17)");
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
}

sealed class Tema
{
    public static readonly Color Fundo = Color.FromArgb(16, 18, 24);
    public static readonly Color Card = Color.FromArgb(24, 27, 36);
    public static readonly Color Campo = Color.FromArgb(18, 20, 27);
    public static readonly Color CampoHover = Color.FromArgb(32, 36, 48);
    public static readonly Color Borda = Color.FromArgb(46, 52, 66);
    public static readonly Color Destaque = Color.FromArgb(236, 64, 122);
    public static readonly Color DestaqueHover = Color.FromArgb(245, 86, 140);
    public static readonly Color DestaqueFundo = Color.FromArgb(62, 27, 44);
    public static readonly Color DestaqueBorda = Color.FromArgb(196, 58, 108);
    public static readonly Color Verde = Color.FromArgb(52, 211, 153);
    public static readonly Color VerdeFundo = Color.FromArgb(20, 56, 44);
    public static readonly Color Texto = Color.FromArgb(242, 244, 248);
    public static readonly Color TextoFraco = Color.FromArgb(152, 160, 176);
    public static readonly Color TextoApagado = Color.FromArgb(100, 108, 124);

    public readonly float Escala;
    public readonly Font Titulo, Subtitulo, Secao, Pill, PillSub, InfoTitulo, InfoCorpo, Combo, Mono, Botao, BotaoPeq;

    public Tema(float escala)
    {
        Escala = escala;
        Titulo = Px("Segoe UI Semibold", 20);
        Subtitulo = Px("Segoe UI", 12.5f);
        Secao = Px("Segoe UI Semibold", 11);
        Pill = Px("Segoe UI Semibold", 13);
        PillSub = Px("Segoe UI Semibold", 10.5f);
        InfoTitulo = Px("Segoe UI Semibold", 12);
        InfoCorpo = Px("Segoe UI", 11.8f);
        Combo = Px("Segoe UI", 13);
        Mono = Px("Consolas", 11.5f);
        Botao = Px("Segoe UI Semibold", 14.5f);
        BotaoPeq = Px("Segoe UI Semibold", 11.5f);
    }

    Font Px(string nome, float px) { return new Font(nome, px * Escala, GraphicsUnit.Pixel); }
    public int S(float v) { return (int)Math.Round(v * Escala); }

    public static GraphicsPath Arredondado(Rectangle r, int raio)
    {
        var g = new GraphicsPath();
        int d = Math.Max(1, Math.Min(raio * 2, Math.Min(r.Width, r.Height)));
        g.AddArc(r.X, r.Y, d, d, 180, 90);
        g.AddArc(r.Right - d, r.Y, d, d, 270, 90);
        g.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
        g.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
        g.CloseFigure();
        return g;
    }
}

sealed class PillItem
{
    public string Titulo;
    public string Sub;
    public bool Recomendado;
    public PillItem(string titulo, string sub = null, bool recomendado = false)
    {
        Titulo = titulo; Sub = sub; Recomendado = recomendado;
    }
}

// Grupo horizontal de botoes pill modernos (suporta foco de teclado/controle + hover + subtitulo).
sealed class PillGroup : Control
{
    readonly Tema tema;
    PillItem[] itens;
    int selecionado;
    int hover = -1;
    bool ativo = true;

    public event EventHandler Mudou;

    public PillGroup(Tema tema, PillItem[] itens, int selecionado)
    {
        this.tema = tema;
        this.itens = itens;
        this.selecionado = Math.Max(0, Math.Min(itens.Length - 1, selecionado));
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                 ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
        TabStop = true;
        Cursor = Cursors.Hand;
        BackColor = Tema.Card;
    }

    public int Selecionado
    {
        get { return selecionado; }
        set
        {
            int v = Math.Max(0, Math.Min(itens.Length - 1, value));
            if (v == selecionado) return;
            selecionado = v;
            Invalidate();
            if (Mudou != null) Mudou(this, EventArgs.Empty);
        }
    }

    public bool Ativo
    {
        get { return ativo; }
        set { ativo = value; Cursor = value ? Cursors.Hand : Cursors.Default; Invalidate(); }
    }

    public void AtualizarItens(PillItem[] novos)
    {
        itens = novos;
        if (selecionado >= itens.Length) selecionado = 0;
        Invalidate();
    }

    public void Mover(int delta)
    {
        if (!ativo || itens.Length == 0) return;
        Selecionado = (selecionado + delta + itens.Length) % itens.Length;
    }

    Rectangle RetanguloItem(int i)
    {
        int gap = tema.S(8);
        int n = Math.Max(1, itens.Length);
        int w = (Width - gap * (n - 1)) / n;
        int x = i * (w + gap);
        int rw = i == n - 1 ? (Width - x - 1) : w;
        return new Rectangle(x, 0, Math.Max(1, rw), Math.Max(1, Height - 1));
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        if (!ativo) return;
        int h = -1;
        for (int i = 0; i < itens.Length; i++)
            if (RetanguloItem(i).Contains(e.Location)) { h = i; break; }
        if (h != hover) { hover = h; Invalidate(); }
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        base.OnMouseLeave(e);
        if (hover != -1) { hover = -1; Invalidate(); }
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        base.OnMouseDown(e);
        if (!ativo) return;
        Focus();
        for (int i = 0; i < itens.Length; i++)
            if (RetanguloItem(i).Contains(e.Location)) { Selecionado = i; break; }
    }

    protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }
    protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); Invalidate(); }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(BackColor);
        const TextFormatFlags center = TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis;

        for (int i = 0; i < itens.Length; i++)
        {
            Rectangle r = RetanguloItem(i);
            bool sel = i == selecionado;
            bool hov = i == hover && ativo;
            Color bg = !ativo ? Tema.Campo : (sel ? Tema.DestaqueFundo : (hov ? Tema.CampoHover : Tema.Campo));
            Color bd = !ativo ? Tema.Borda : (sel ? (Focused ? Tema.DestaqueHover : Tema.DestaqueBorda) : (hov ? Color.FromArgb(72, 80, 100) : Tema.Borda));
            int penW = (sel && Focused) ? Math.Max(1, tema.S(2)) : 1;

            using (GraphicsPath p = Tema.Arredondado(r, tema.S(9)))
            {
                using (var b = new SolidBrush(bg)) g.FillPath(b, p);
                using (var pen = new Pen(bd, penW)) g.DrawPath(pen, p);
            }

            PillItem item = itens[i];
            Color corTit = !ativo ? Tema.TextoApagado : (sel ? Tema.Texto : Tema.TextoFraco);
            if (string.IsNullOrEmpty(item.Sub))
            {
                TextRenderer.DrawText(g, item.Titulo, tema.Pill, r, corTit, center);
            }
            else
            {
                var rTop = new Rectangle(r.X + tema.S(4), r.Y + tema.S(5), r.Width - tema.S(8), (r.Height / 2));
                var rBot = new Rectangle(r.X + tema.S(4), r.Y + r.Height / 2, r.Width - tema.S(8), r.Height / 2 - tema.S(4));
                TextRenderer.DrawText(g, item.Titulo, tema.Pill, rTop, corTit, center);
                Color corSub = !ativo ? Tema.TextoApagado : (item.Recomendado ? Tema.Destaque : Tema.TextoApagado);
                TextRenderer.DrawText(g, item.Sub, tema.PillSub, rBot, corSub, center);
            }
        }
    }
}

// Botao arredondado moderno (usado em Jogar, Avancado, Update, PT/EN).
sealed class DarkButton : Control
{
    readonly Tema tema;
    public bool Primary;
    public bool HighlightGreen;
    bool hover;

    public DarkButton(Tema tema, string text, bool primary = false)
    {
        this.tema = tema;
        Text = text;
        Primary = primary;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                 ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
        Cursor = Cursors.Hand;
        BackColor = Tema.Card;
    }

    protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); hover = true; Invalidate(); }
    protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); hover = false; Invalidate(); }
    protected override void OnTextChanged(EventArgs e) { base.OnTextChanged(e); Invalidate(); }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(BackColor);
        var r = new Rectangle(0, 0, Width - 1, Height - 1);
        using (GraphicsPath p = Tema.Arredondado(r, tema.S(Primary ? 10 : 8)))
        {
            if (Primary)
            {
                Color c1 = hover ? Tema.DestaqueHover : Tema.Destaque;
                Color c2 = hover ? Color.FromArgb(224, 42, 108) : Color.FromArgb(204, 26, 92);
                using (var br = new LinearGradientBrush(r, c1, c2, 15f)) g.FillPath(br, p);
            }
            else if (HighlightGreen)
            {
                using (var br = new SolidBrush(hover ? Color.FromArgb(28, 72, 56) : Tema.VerdeFundo)) g.FillPath(br, p);
                using (var pen = new Pen(Tema.Verde, 1)) g.DrawPath(pen, p);
            }
            else
            {
                using (var br = new SolidBrush(hover ? Tema.CampoHover : Tema.Campo)) g.FillPath(br, p);
                using (var pen = new Pen(hover ? Color.FromArgb(72, 80, 100) : Tema.Borda, 1)) g.DrawPath(pen, p);
            }
        }
        Color fg = Primary ? Color.White : (HighlightGreen ? Tema.Verde : Tema.Texto);
        Font f = Primary ? tema.Botao : tema.BotaoPeq;
        TextRenderer.DrawText(g, Text, f, r, fg,
            TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
    }
}

// Dropdown escuro com desenho proprio (sem visual cinza padrao do WinForms).
sealed class DarkCombo : ComboBox
{
    readonly Tema tema;
    public DarkCombo(Tema tema)
    {
        this.tema = tema;
        DropDownStyle = ComboBoxStyle.DropDownList;
        DrawMode = DrawMode.OwnerDrawFixed;
        FlatStyle = FlatStyle.Flat;
        BackColor = Tema.Campo;
        ForeColor = Tema.Texto;
        Font = tema.Combo;
        ItemHeight = tema.S(26);
    }

    protected override void OnDrawItem(DrawItemEventArgs e)
    {
        Graphics g = e.Graphics;
        bool sel = (e.State & DrawItemState.Selected) != 0;
        bool dis = !Enabled;
        Color bg = dis ? Color.FromArgb(20, 22, 29) : (sel ? Tema.DestaqueFundo : Tema.Campo);
        using (var b = new SolidBrush(bg)) g.FillRectangle(b, e.Bounds);
        if (e.Index >= 0 && e.Index < Items.Count)
        {
            string txt = Items[e.Index].ToString();
            Color fg = dis ? Tema.TextoApagado : (sel ? Tema.Texto : Color.FromArgb(220, 224, 232));
            var r = new Rectangle(e.Bounds.X + tema.S(8), e.Bounds.Y, e.Bounds.Width - tema.S(12), e.Bounds.Height);
            TextRenderer.DrawText(g, txt, Font, r, fg,
                TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
        }
    }
}

// Controle XInput (xinput1_4.dll).
sealed class ControleXInput
{
    public const int Cima = 0x1, Baixo = 0x2, Esquerda = 0x4, Direita = 0x8, Start = 0x10, Back = 0x20, A = 0x1000, B = 0x2000;
    const int Direcoes = Cima | Baixo | Esquerda | Direita;
    const int ZonaMorta = 16000;

    [StructLayout(LayoutKind.Sequential)]
    struct Estado
    {
        public uint Pacote;
        public ushort Botoes;
        public byte GatilhoE, GatilhoD;
        public short LX, LY, RX, RY;
    }

    [DllImport("xinput1_4.dll")]
    static extern int XInputGetState(int indice, out Estado estado);

    bool disponivel = true, primeira = true;
    readonly bool[] conectado = new bool[4];
    int ultimaBusca = int.MinValue / 2, anterior, repetirEm;

    public bool Disponivel { get { return disponivel; } }

    public int Ler()
    {
        int agora = Environment.TickCount;
        int atual = 0;
        if (disponivel)
        {
            bool buscar = agora - ultimaBusca >= 1500;
            if (buscar) ultimaBusca = agora;
            for (int i = 0; i < 4; i++)
            {
                if (!conectado[i] && !buscar) continue;
                Estado s;
                int r;
                try { r = XInputGetState(i, out s); }
                catch (Exception) { disponivel = false; return 0; }
                conectado[i] = r == 0;
                if (r == 0) atual |= Botoes(s);
            }
        }
        if (primeira) { primeira = false; anterior = atual; return 0; }
        int novos = atual & ~anterior;
        int dir = atual & Direcoes;
        if ((novos & Direcoes) != 0) repetirEm = agora + 420;
        else if (dir != 0 && dir == (anterior & Direcoes) && agora - repetirEm >= 0)
        {
            novos |= dir;
            repetirEm = agora + 140;
        }
        anterior = atual;
        return novos;
    }

    static int Botoes(Estado s)
    {
        int b = s.Botoes & (Direcoes | Start | Back | A | B);
        int ax = Math.Abs((int)s.LX), ay = Math.Abs((int)s.LY);
        if (ay >= ax && ay > ZonaMorta) b |= s.LY > 0 ? Cima : Baixo;
        else if (ax > ZonaMorta) b |= s.LX > 0 ? Direita : Esquerda;
        return b;
    }
}

sealed class SeletorForm : Form
{
    const int Largura = 800, Altura = 636;

    // Ordem amigavel no dropdown de Frame Generation (inclui MVFG 2x!).
    static readonly int[] FgIds = { 0, 1, 7, 8, 4, 5, 6, 2, 3 };

    [DllImport("dwmapi.dll")]
    static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

    readonly string root;
    readonly Tema tema;
    readonly ControleXInput controle = new ControleXInput();
    readonly Timer timer = new Timer();

    bool en;
    bool skipUntouched, oneQueue, cardTimes;
    ReleaseInfo latestRelease;

    // Controles principais
    readonly Label lblSub, lblPresetSec, lblPresetInfoTitle, lblPresetInfoTag, lblPresetInfoBody;
    readonly Label lblResSec, lblResReadout, lblUpSec, lblScaleSec, lblInternalRes, lblFgSec, lblInputSec;
    readonly Label lblResumo, lblDica;
    readonly LinkLabel lnkCompare, lnkLogs;
    readonly PillGroup pgPreset, pgRes, pgUpscaler, pgInput;
    readonly DarkCombo cbScale, cbFg;
    readonly DarkButton btnLang, btnUpdate, btnAdv, btnPlay;
    readonly Panel infoBox;

    // Navegacao de foco vertical (0=Preset, 1=Res, 2=Upscaler, 3=Scale, 4=FG, 5=Input)
    readonly Control[] linhasFoco;
    int linhaAtiva;

    public Escolha Resultado { get; private set; }
    public bool Ingles { get { return en; } }
    public bool Atualizando { get; private set; }

    public SeletorForm(string root, Escolha inicial, bool ingles)
    {
        this.root = root;
        this.en = ingles;
        this.skipUntouched = inicial.SkipUntouchedLists;
        this.oneQueue = inicial.OneQueue;
        this.cardTimes = inicial.CardTimes;

        float escala;
        using (Graphics g = CreateGraphics()) escala = g.DpiX / 96f;
        Rectangle area = Screen.PrimaryScreen.WorkingArea;
        escala = Math.Min(escala, Math.Min(area.Width * 0.94f / Largura, (area.Height - 40) * 0.94f / Altura));
        tema = new Tema(escala);

        Text = "Larp-Navi";
        AutoScaleMode = AutoScaleMode.None;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Tema.Card;
        ForeColor = Tema.Texto;
        Font = tema.InfoCorpo;
        ClientSize = new Size(tema.S(Largura), tema.S(Altura));
        KeyPreview = true;
        try
        {
            using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("larp-navi.ico"))
                if (s != null) Icon = new Icon(s);
        }
        catch { }

        int pad = 26;
        int fullW = Largura - pad * 2;
        int halfW = (fullW - 18) / 2;
        int rightX = pad + halfW + 18;

        // ===== HEADER (y=16..76) =====
        var lblTitle = MakeLabel("Larp-Navi", tema.Titulo, Tema.Texto, pad + 44, 16, 130, 30);
        Controls.Add(lblTitle);

        var badgeVer = new Label();
        badgeVer.Text = LarpCore.AppVersion + " \u00b7 RDNA 1";
        badgeVer.Font = tema.PillSub;
        badgeVer.ForeColor = Tema.Destaque;
        badgeVer.BackColor = Tema.DestaqueFundo;
        badgeVer.TextAlign = ContentAlignment.MiddleCenter;
        badgeVer.SetBounds(tema.S(pad + 150), tema.S(21), tema.S(102), tema.S(22));
        Controls.Add(badgeVer);

        lblSub = MakeLabel("", tema.Subtitulo, Tema.TextoFraco, pad + 44, 46, 360, 20);
        Controls.Add(lblSub);

        btnLang = new DarkButton(tema, en ? "EN / PT" : "PT / EN");
        btnLang.SetBounds(tema.S(Largura - pad - 278), tema.S(24), tema.S(76), tema.S(32));
        btnLang.Click += delegate { en = !en; AplicarIdioma(); };
        Controls.Add(btnLang);

        btnUpdate = new DarkButton(tema, "\u21bb Update");
        btnUpdate.SetBounds(tema.S(Largura - pad - 194), tema.S(24), tema.S(92), tema.S(32));
        btnUpdate.Click += delegate { ClicarUpdate(); };
        Controls.Add(btnUpdate);

        btnAdv = new DarkButton(tema, "");
        btnAdv.SetBounds(tema.S(Largura - pad - 94), tema.S(24), tema.S(94), tema.S(32));
        btnAdv.Click += delegate { AbrirAvancado(); };
        Controls.Add(btnAdv);

        // ===== ROW 1: PRESET + TRANSPARENCY CARD (y=94..250) =====
        lblPresetSec = MakeLabel("", tema.Secao, Tema.TextoFraco, pad, 94, 280, 18);
        Controls.Add(lblPresetSec);

        lnkCompare = new LinkLabel();
        lnkCompare.Font = tema.Subtitulo;
        lnkCompare.LinkColor = Tema.TextoFraco;
        lnkCompare.ActiveLinkColor = Tema.Destaque;
        lnkCompare.VisitedLinkColor = Tema.TextoFraco;
        lnkCompare.BackColor = Tema.Card;
        lnkCompare.TextAlign = ContentAlignment.MiddleRight;
        lnkCompare.SetBounds(tema.S(Largura - pad - 210), tema.S(92), tema.S(210), tema.S(20));
        lnkCompare.Click += delegate { AbrirComparador(); };
        Controls.Add(lnkCompare);

        pgPreset = new PillGroup(tema, new[] { new PillItem("1"), new PillItem("2"), new PillItem("3") }, inicial.Preset - 1);
        pgPreset.SetBounds(tema.S(pad), tema.S(118), tema.S(fullW), tema.S(52));
        pgPreset.Mudou += delegate { AtualizarEstadoUI(); };
        Controls.Add(pgPreset);

        infoBox = new Panel();
        infoBox.BackColor = Tema.Campo;
        infoBox.SetBounds(tema.S(pad), tema.S(178), tema.S(fullW), tema.S(78));
        infoBox.Paint += delegate(object s, PaintEventArgs pe)
        {
            pe.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
            var r = new Rectangle(0, 0, infoBox.Width - 1, infoBox.Height - 1);
            using (var pen = new Pen(Tema.Borda, 1)) pe.Graphics.DrawRectangle(pen, r);
        };
        lblPresetInfoTitle = MakeLabel("", tema.InfoTitulo, Tema.Texto, 12, 8, fullW - 220, 18);
        lblPresetInfoTitle.BackColor = Tema.Campo;
        infoBox.Controls.Add(lblPresetInfoTitle);

        lblPresetInfoTag = MakeLabel("", tema.PillSub, Tema.Destaque, fullW - 204, 8, 192, 18);
        lblPresetInfoTag.BackColor = Tema.Campo;
        lblPresetInfoTag.TextAlign = ContentAlignment.MiddleRight;
        infoBox.Controls.Add(lblPresetInfoTag);

        lblPresetInfoBody = MakeLabel("", tema.InfoCorpo, Tema.TextoFraco, 12, 28, fullW - 24, 44);
        lblPresetInfoBody.BackColor = Tema.Campo;
        infoBox.Controls.Add(lblPresetInfoBody);
        Controls.Add(infoBox);

        // ===== ROW 2: RESOLUTION (y=272..334) =====
        lblResSec = MakeLabel("", tema.Secao, Tema.TextoFraco, pad, 272, 260, 18);
        Controls.Add(lblResSec);

        lblResReadout = MakeLabel("1920 \u00d7 1080", tema.Mono, Tema.TextoFraco, Largura - pad - 150, 272, 150, 18);
        lblResReadout.TextAlign = ContentAlignment.MiddleRight;
        Controls.Add(lblResReadout);

        int resIdx = Math.Max(0, Array.IndexOf(Escolha.ResolucoesValidas, inicial.Resolution));
        pgRes = new PillGroup(tema, new[]
        {
            new PillItem("720p"), new PillItem("936p"), new PillItem("1080p"), new PillItem("1440p")
        }, resIdx);
        pgRes.SetBounds(tema.S(pad), tema.S(296), tema.S(fullW), tema.S(38));
        pgRes.Mudou += delegate { AtualizarEstadoUI(); };
        Controls.Add(pgRes);

        // ===== ROW 3: UPSCALER + QUALITY (y=352..414) =====
        lblUpSec = MakeLabel("", tema.Secao, Tema.TextoFraco, pad, 352, halfW, 18);
        Controls.Add(lblUpSec);

        int upIdx = inicial.UpscalerEngine == "fsr" ? 1 : (inicial.UpscalerEngine == "off" ? 2 : 0);
        pgUpscaler = new PillGroup(tema, new[] { new PillItem("XeSS"), new PillItem("FSR"), new PillItem("TAAU") }, upIdx);
        pgUpscaler.SetBounds(tema.S(pad), tema.S(376), tema.S(halfW), tema.S(38));
        pgUpscaler.Mudou += delegate { AtualizarEstadoUI(); };
        Controls.Add(pgUpscaler);

        lblScaleSec = MakeLabel("", tema.Secao, Tema.TextoFraco, rightX, 352, 180, 18);
        Controls.Add(lblScaleSec);

        lblInternalRes = MakeLabel("", tema.Mono, Tema.TextoFraco, rightX + halfW - 170, 352, 170, 18);
        lblInternalRes.TextAlign = ContentAlignment.MiddleRight;
        Controls.Add(lblInternalRes);

        cbScale = new DarkCombo(tema);
        cbScale.SetBounds(tema.S(rightX), tema.S(378), tema.S(halfW), tema.S(36));
        cbScale.SelectedIndexChanged += delegate { AtualizarEstadoUI(); };
        Controls.Add(cbScale);

        // ===== ROW 4: FRAME GEN + CONTROLS (y=434..496) =====
        lblFgSec = MakeLabel("", tema.Secao, Tema.TextoFraco, pad, 434, halfW, 18);
        Controls.Add(lblFgSec);

        cbFg = new DarkCombo(tema);
        cbFg.SetBounds(tema.S(pad), tema.S(460), tema.S(halfW), tema.S(36));
        cbFg.SelectedIndexChanged += delegate { AtualizarEstadoUI(); };
        Controls.Add(cbFg);

        lblInputSec = MakeLabel("", tema.Secao, Tema.TextoFraco, rightX, 434, halfW, 18);
        Controls.Add(lblInputSec);

        pgInput = new PillGroup(tema, new[] { new PillItem("Pad+KB"), new PillItem("Pad") }, inicial.SemMouse ? 1 : 0);
        pgInput.SetBounds(tema.S(rightX), tema.S(458), tema.S(halfW), tema.S(38));
        pgInput.Mudou += delegate { AtualizarEstadoUI(); };
        Controls.Add(pgInput);

        // ===== FOOTER (y=524..636) =====
        var footer = new Panel();
        footer.BackColor = Tema.Fundo;
        footer.SetBounds(0, tema.S(526), tema.S(Largura), tema.S(Altura - 526));
        footer.Paint += delegate(object s, PaintEventArgs pe)
        {
            using (var pen = new Pen(Tema.Borda, 1)) pe.Graphics.DrawLine(pen, 0, 0, footer.Width, 0);
        };
        Controls.Add(footer);

        lblResumo = MakeLabel("", tema.Pill, Tema.Texto, pad, 20, fullW - 196, 24);
        lblResumo.BackColor = Tema.Fundo;
        footer.Controls.Add(lblResumo);

        lblDica = MakeLabel("", tema.Subtitulo, Tema.TextoFraco, pad, 48, 300, 20);
        lblDica.BackColor = Tema.Fundo;
        footer.Controls.Add(lblDica);

        lnkLogs = new LinkLabel();
        lnkLogs.Font = tema.Subtitulo;
        lnkLogs.LinkColor = Tema.TextoFraco;
        lnkLogs.ActiveLinkColor = Tema.Destaque;
        lnkLogs.VisitedLinkColor = Tema.TextoFraco;
        lnkLogs.BackColor = Tema.Fundo;
        lnkLogs.SetBounds(tema.S(pad + 290), tema.S(48), tema.S(160), tema.S(20));
        lnkLogs.Click += delegate { AbrirAvancado(); };
        footer.Controls.Add(lnkLogs);

        btnPlay = new DarkButton(tema, "", true);
        btnPlay.BackColor = Tema.Fundo;
        btnPlay.SetBounds(tema.S(Largura - pad - 172), tema.S(22), tema.S(172), tema.S(46));
        btnPlay.Click += delegate { Confirmar(); };
        footer.Controls.Add(btnPlay);

        linhasFoco = new Control[] { pgPreset, pgRes, pgUpscaler, cbScale, cbFg, pgInput };

        // Popula combos com selecao inicial
        PopularCombos(
            Math.Max(0, Array.IndexOf(Escolha.EscalasValidas, inicial.UpscalerEngine == "off" ? "quality" : inicial.UpscalerScale)),
            Math.Max(0, Array.IndexOf(FgIds, inicial.Fg)));
        AplicarIdioma();
        pgPreset.Focus();

        timer.Interval = 33;
        timer.Tick += delegate { LerControle(); };
        timer.Start();

        // Verificacao silenciosa de atualizacao no GitHub em segundo plano.
        GitHubUpdater.CheckAsync(delegate(ReleaseInfo info, string err)
        {
            if (info == null || !info.IsNewer || IsDisposed || !IsHandleCreated) return;
            try
            {
                BeginInvoke((Action)delegate
                {
                    latestRelease = info;
                    btnUpdate.HighlightGreen = true;
                    btnUpdate.Text = "\u2191 " + info.Tag;
                });
            }
            catch { }
        });
    }

    Label MakeLabel(string text, Font font, Color color, int x, int y, int w, int h)
    {
        var l = new Label();
        l.Text = text;
        l.Font = font;
        l.ForeColor = color;
        l.BackColor = Tema.Card;
        l.SetBounds(tema.S(x), tema.S(y), tema.S(w), tema.S(h));
        return l;
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        int on = 1;
        try { if (DwmSetWindowAttribute(Handle, 20, ref on, 4) != 0) DwmSetWindowAttribute(Handle, 19, ref on, 4); } catch { }
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;

        // Faixa gradiente Vice no topo (4px)
        var topBar = new Rectangle(0, 0, ClientSize.Width, tema.S(4));
        using (var br = new LinearGradientBrush(topBar, Tema.Destaque, Color.FromArgb(63, 81, 181), 0f))
            g.FillRectangle(br, topBar);

        // Badge LN arredondado no cabecalho
        var badge = new Rectangle(tema.S(26), tema.S(18), tema.S(36), tema.S(36));
        using (GraphicsPath p = Tema.Arredondado(badge, tema.S(9)))
        using (var br = new LinearGradientBrush(badge, Tema.Destaque, Color.FromArgb(173, 20, 87), 45f))
            g.FillPath(br, p);
        TextRenderer.DrawText(g, "LN", tema.Pill, badge, Color.White,
            TextFormatFlags.NoPrefix | TextFormatFlags.SingleLine | TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);

        // Divisoria sutil do header
        using (var pen = new Pen(Tema.Borda, 1))
            g.DrawLine(pen, 0, tema.S(76), ClientSize.Width, tema.S(76));
    }

    void PopularCombos(int scaleIdx, int fgIdx)
    {
        cbScale.BeginUpdate();
        cbScale.Items.Clear();
        cbScale.Items.AddRange(en
            ? new object[] {
                "Ultra Performance (33%)", "Performance (50%)", "Balanced (58%)",
                "Quality (67%)", "Ultra Quality (77%)", "Native AA (100%)"
            }
            : new object[] {
                "Ultra Performance (33%)", "Performance (50%)", "Balanceado (58%)",
                "Qualidade (67%)", "Ultra Qualidade (77%)", "Nativo AA (100%)"
            });
        cbScale.SelectedIndex = Math.Max(0, Math.Min(cbScale.Items.Count - 1, scaleIdx));
        cbScale.EndUpdate();

        cbFg.BeginUpdate();
        cbFg.Items.Clear();
        cbFg.Items.AddRange(en
            ? new object[] {
                "Off (native FPS)",
                "Intel XeSS-FG 2x + XeLL (recommended)",
                "AMD FSR 3.1 FG 2x",
                "MVFG 2x (layer native)",
                "MVFG 3x",
                "MVFG 4x",
                "MVFG 6x",
                "Intel XeSS-FG 3x + XeLL",
                "Intel XeSS-FG 4x + XeLL"
            }
            : new object[] {
                "Desligado (FPS nativo)",
                "Intel XeSS-FG 2x + XeLL (recomendado)",
                "AMD FSR 3.1 FG 2x",
                "MVFG 2x (nativo da camada)",
                "MVFG 3x",
                "MVFG 4x",
                "MVFG 6x",
                "Intel XeSS-FG 3x + XeLL",
                "Intel XeSS-FG 4x + XeLL"
            });
        cbFg.SelectedIndex = Math.Max(0, Math.Min(cbFg.Items.Count - 1, fgIdx));
        cbFg.EndUpdate();
    }

    void AplicarIdioma()
    {
        int sIdx = cbScale.SelectedIndex >= 0 ? cbScale.SelectedIndex : 3;
        int fIdx = cbFg.SelectedIndex >= 0 ? cbFg.SelectedIndex : 1;

        btnLang.Text = en ? "EN / PT" : "PT / EN";
        btnAdv.Text = en ? "\u2699 Advanced" : "\u2699 Avan\u00e7ado";
        if (latestRelease == null || !latestRelease.IsNewer)
            btnUpdate.Text = en ? "\u21bb Update" : "\u21bb Atualizar";

        lblSub.Text = en
            ? "GTA VI Recomp \u00b7 Clean, transparent and ready to play"
            : "GTA VI Recomp \u00b7 Simples, transparente e pronto para jogar";
        lblPresetSec.Text = en ? "CONSOLE / PRESET" : "CONSOLE / PRESET";
        lnkCompare.Text = en ? "Compare all 3 presets" : "Comparar os 3 presets";
        lblResSec.Text = en ? "OUTPUT RESOLUTION" : "RESOLU\u00c7\u00c3O DE SA\u00cdDA";
        lblUpSec.Text = "UPSCALER";
        lblScaleSec.Text = en ? "RENDER QUALITY" : "QUALIDADE INTERNA";
        lblFgSec.Text = "FRAME GENERATION";
        lblInputSec.Text = en ? "CONTROLS" : "CONTROLES";
        lblDica.Text = en ? "Enter / A: Play  \u00b7  Esc: Quit" : "Enter / A: Jogar  \u00b7  Esc: Sair";
        lnkLogs.Text = "Logs & user.ps1";
        btnPlay.Text = en ? "\u25b6  PLAY" : "\u25b6  JOGAR";

        string rec = en ? "\u2605 Recommended" : "\u2605 Recomendado";
        pgPreset.AtualizarItens(en
            ? new[] {
                new PillItem("RDNA 1 Tuned", rec, true),
                new PillItem("Series S Native", rec, true),
                new PillItem("Series X Native", "Max fidelity", false)
            }
            : new[] {
                new PillItem("RDNA 1 Otimizado", rec, true),
                new PillItem("Series S Nativo", rec, true),
                new PillItem("Series X Nativo", "Fidelidade m\u00e1xima", false)
            });

        pgUpscaler.AtualizarItens(en
            ? new[] { new PillItem("Intel XeSS"), new PillItem("AMD FSR 3.1"), new PillItem("Native TAAU") }
            : new[] { new PillItem("Intel XeSS"), new PillItem("AMD FSR 3.1"), new PillItem("TAAU Nativo") });

        pgInput.AtualizarItens(en
            ? new[] { new PillItem("Pad + Keyboard"), new PillItem("Controller Only") }
            : new[] { new PillItem("Controle + Teclado"), new PillItem("S\u00f3 Controle") });

        PopularCombos(sIdx, fIdx);
        AtualizarEstadoUI();
    }

    public Escolha EscolhaAtual()
    {
        int preset = pgPreset.Selecionado + 1;
        string res = Escolha.ResolucoesValidas[pgRes.Selecionado];
        string engine = pgUpscaler.Selecionado == 1 ? "fsr" : (pgUpscaler.Selecionado == 2 ? "off" : "xess");
        string scale = engine == "off" ? "default" : Escolha.EscalasValidas[Math.Max(0, cbScale.SelectedIndex)];
        int fg = engine == "off" ? 0 : FgIds[Math.Max(0, cbFg.SelectedIndex)];
        bool semMouse = pgInput.Selecionado == 1;
        return new Escolha(preset, engine, scale, fg, res, semMouse, skipUntouched, oneQueue, cardTimes);
    }

    void AtualizarEstadoUI()
    {
        bool taau = pgUpscaler.Selecionado == 2;
        cbScale.Enabled = !taau;
        cbFg.Enabled = !taau;
        cbScale.Invalidate();
        cbFg.Invalidate();

        // Transparencia honesta do preset selecionado (ZERO promessas de FPS!).
        int p = pgPreset.Selecionado;
        if (p == 0)
        {
            lblPresetInfoTitle.Text = en ? "What RDNA 1 Tuned cuts (Series S base):" : "O que o RDNA 1 Otimizado reduz (base Series S):";
            lblPresetInfoTag.Text = en ? "Lighter \u00b7 With cuts" : "Mais leve \u00b7 Com cortes";
            lblPresetInfoBody.Text = en
                ? "Keeps 3 near shadow cascades (skips distant & dynamic RT shadows); lowers GI, reflections, water (no SSR), volumetrics, grass (25%), and NPC/vehicle textures to Low; disables motion blur/lens flares; trims crowds (15%), traffic (20%), and uses dynamic LOD."
                : "Mant\u00e9m 3 cascatas de sombra pr\u00f3ximas (corta distantes e RT din\u00e2micas); reduz GI, reflexos, \u00e1gua (sem SSR), volum\u00e9tricos, grama (25%) e texturas de NPCs/ve\u00edculos para Low; desativa motion blur/lens flares; reduz pedestres (15%), tr\u00e1fego (20%) e ativa LOD din\u00e2mico.";
        }
        else if (p == 1)
        {
            lblPresetInfoTitle.Text = en ? "What Xbox Series S Native includes (ZERO cuts):" : "O que tem no Xbox Series S Nativo (ZERO cortes):";
            lblPresetInfoTag.Text = en ? "Original look \u00b7 8 GB VRAM" : "Visual original \u00b7 8 GB VRAM";
            lblPresetInfoBody.Text = en
                ? "100% stock Series S look: GI, lighting, shadows, water, particles, grass, crowds (100%), and traffic (100%) untouched. Uses the stock Series S streaming budget (~1.3 GB pool) \u2014 ideal for 8 GB VRAM cards with zero quality loss."
                : "100% fiel ao console Series S: GI, ilumina\u00e7\u00e3o, sombras, \u00e1gua, part\u00edculas, grama, multid\u00e3o (100%) e tr\u00e1fego (100%) intactos. Usa o or\u00e7amento nativo do Series S (pool ~1,3 GB) \u2014 ideal para placas de 8 GB sem perda visual.";
        }
        else
        {
            lblPresetInfoTitle.Text = en ? "What Xbox Series X Native includes (ZERO cuts):" : "O que tem no Xbox Series X Nativo (ZERO cortes):";
            lblPresetInfoTag.Text = en ? "Max fidelity \u00b7 Heavier" : "Fidelidade m\u00e1xima \u00b7 Mais pesado";
            lblPresetInfoBody.Text = en
                ? "100% stock Series X look: higher LOD draw distances, textures, reflections, shadows, and larger streaming pool (~2.2 GB). Significantly heavier on GPU, 8 GB VRAM, and 16 GB system RAM."
                : "100% fiel ao console Series X: maior dist\u00e2ncia de detalhes (LOD), texturas, reflexos, sombras e pool de streaming (~2,2 GB). Exige bem mais GPU, VRAM (8 GB) e RAM (16 GB).";
        }

        // Resolucao de saida e interna
        string res = Escolha.ResolucoesValidas[pgRes.Selecionado];
        string[] wh = res.Split('x');
        int w = int.Parse(wh[0]), h = int.Parse(wh[1]);
        lblResReadout.Text = w + " \u00d7 " + h;

        if (taau)
        {
            lblInternalRes.Text = "TAAU";
        }
        else
        {
            string sc = Escolha.EscalasValidas[Math.Max(0, cbScale.SelectedIndex)];
            double pct = Escolha.PercentualEscala(sc);
            int iw = (int)Math.Round((w * pct) / 16.0) * 16;
            int ih = (int)Math.Round((h * pct) / 16.0) * 16;
            lblInternalRes.Text = iw + "\u00d7" + ih + " (" + Math.Round(pct * 100) + "%)";
        }

        // Resumo de 1 linha no rodape
        string pName = p == 0 ? (en ? "RDNA 1 Tuned" : "RDNA 1 Otimizado") : (p == 1 ? (en ? "Series S Native" : "Series S Nativo") : (en ? "Series X Native" : "Series X Nativo"));
        string rShort = pgRes.Selecionado == 0 ? "720p" : (pgRes.Selecionado == 1 ? "936p" : (pgRes.Selecionado == 2 ? "1080p" : "1440p"));
        string upShort = pgUpscaler.Selecionado == 0 ? "XeSS" : (pgUpscaler.Selecionado == 1 ? "FSR 3.1" : "TAAU");
        string scShort = cbScale.SelectedItem != null ? cbScale.SelectedItem.ToString().Split('(')[0].Trim() : "";
        string fgShort = taau ? "FG Off" : (cbFg.SelectedItem != null ? cbFg.SelectedItem.ToString().Split('(')[0].Trim() : "Off");
        lblResumo.Text = taau
            ? (pName + " \u00b7 " + rShort + " \u00b7 " + upShort)
            : (pName + " \u00b7 " + rShort + " \u00b7 " + upShort + " " + scShort + " \u00b7 " + fgShort);
    }

    void ClicarUpdate()
    {
        btnUpdate.Text = en ? "Checking..." : "Verificando...";
        btnUpdate.Enabled = false;
        GitHubUpdater.CheckAsync(delegate(ReleaseInfo info, string err)
        {
            if (IsDisposed || !IsHandleCreated) return;
            try
            {
                BeginInvoke((Action)delegate
                {
                    btnUpdate.Enabled = true;
                    if (err != null || info == null)
                    {
                        btnUpdate.Text = en ? "\u21bb Update" : "\u21bb Atualizar";
                        var r = MessageBox.Show(this,
                            (en ? "Could not check GitHub right now:\n" : "N\u00e3o foi poss\u00edvel consultar o GitHub agora:\n") +
                            (err ?? "") +
                            (en ? "\n\nOpen the GitHub Releases page in your browser?" : "\n\nDeseja abrir a p\u00e1gina de Releases no navegador?"),
                            "Larp-Navi", MessageBoxButtons.YesNo, MessageBoxIcon.Information);
                        if (r == DialogResult.Yes)
                        {
                            try { Process.Start("https://github.com/" + LarpCore.RepoOwner + "/" + LarpCore.RepoName + "/releases/latest"); } catch { }
                        }
                        return;
                    }

                    latestRelease = info;
                    if (!info.IsNewer)
                    {
                        btnUpdate.HighlightGreen = false;
                        btnUpdate.Text = en ? "\u21bb Update" : "\u21bb Atualizar";
                        MessageBox.Show(this,
                            en
                                ? ("You are up to date! (" + LarpCore.AppVersion + ", latest on GitHub: " + info.Tag + ")")
                                : ("Voc\u00ea j\u00e1 est\u00e1 na vers\u00e3o mais recente! (" + LarpCore.AppVersion + ", \u00faltima no GitHub: " + info.Tag + ")"),
                            "Larp-Navi", MessageBoxButtons.OK, MessageBoxIcon.Information);
                        return;
                    }

                    btnUpdate.HighlightGreen = true;
                    btnUpdate.Text = "\u2191 " + info.Tag;
                    string msg = en
                        ? ("New version " + info.Tag + " is available (current: " + LarpCore.AppVersion + ").\n\n" +
                           "Your saves, game-dir.txt, user.ps1, settings and shader cache will be preserved.\n\nDownload and install now?")
                        : ("Nova vers\u00e3o " + info.Tag + " dispon\u00edvel (atual: " + LarpCore.AppVersion + ").\n\n" +
                           "Seus saves, game-dir.txt, user.ps1, configura\u00e7\u00f5es e cache de shaders ser\u00e3o preservados.\n\nBaixar e atualizar agora?");
                    if (MessageBox.Show(this, msg, "Larp-Navi Update", MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes)
                    {
                        if (GitHubUpdater.DownloadAndApply(this, root, info, en))
                        {
                            Atualizando = true;
                            Close();
                        }
                    }
                });
            }
            catch { }
        });
    }

    void AbrirComparador()
    {
        using (var dlg = new ComparePresetsForm(tema, en))
            dlg.ShowDialog(this);
    }

    void AbrirAvancado()
    {
        using (var dlg = new AdvancedForm(tema, root, en, skipUntouched, oneQueue, cardTimes))
        {
            if (dlg.ShowDialog(this) == DialogResult.OK)
            {
                skipUntouched = dlg.SkipUntouched;
                oneQueue = dlg.OneQueue;
                cardTimes = dlg.CardTimes;
                if (dlg.ResetDefaults)
                {
                    pgPreset.Selecionado = 1; // Series S Nativo
                    pgRes.Selecionado = 2;    // 1080p
                    pgUpscaler.Selecionado = 0; // XeSS
                    cbScale.SelectedIndex = 3;  // Quality
                    cbFg.SelectedIndex = 1;     // XeSS-FG 2x
                    pgInput.Selecionado = 0;    // Pad + KB
                    skipUntouched = true;
                    oneQueue = false;
                    cardTimes = false;
                }
                AtualizarEstadoUI();
            }
        }
    }

    void Confirmar()
    {
        Resultado = EscolhaAtual();
        Close();
    }

    protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
    {
        switch (keyData)
        {
            case Keys.Escape:
                Close();
                return true;
            case Keys.Enter:
                Confirmar();
                return true;
            case Keys.Up:
                MoverLinha(-1);
                return true;
            case Keys.Down:
                MoverLinha(1);
                return true;
            case Keys.Left:
                MoverValor(-1);
                return true;
            case Keys.Right:
                MoverValor(1);
                return true;
        }
        return base.ProcessCmdKey(ref msg, keyData);
    }

    void MoverLinha(int delta)
    {
        int n = linhasFoco.Length;
        for (int tries = 0; tries < n; tries++)
        {
            linhaAtiva = (linhaAtiva + delta + n) % n;
            if (linhasFoco[linhaAtiva].Enabled)
            {
                linhasFoco[linhaAtiva].Focus();
                return;
            }
        }
    }

    void MoverValor(int delta)
    {
        Control c = ActiveControl;
        var pg = c as PillGroup;
        if (pg != null) { pg.Mover(delta); return; }
        var cb = c as ComboBox;
        if (cb != null && cb.Enabled && cb.Items.Count > 0)
        {
            cb.SelectedIndex = (cb.SelectedIndex + delta + cb.Items.Count) % cb.Items.Count;
        }
    }

    void LerControle()
    {
        if (!controle.Disponivel) { timer.Stop(); return; }
        int b = controle.Ler();
        if (b == 0 || Form.ActiveForm != this) return;
        if ((b & ControleXInput.Back) != 0 || (b & ControleXInput.B) != 0) { Close(); return; }
        if ((b & (ControleXInput.A | ControleXInput.Start)) != 0) { Confirmar(); return; }
        if ((b & ControleXInput.Cima) != 0) MoverLinha(-1);
        else if ((b & ControleXInput.Baixo) != 0) MoverLinha(1);
        else if ((b & ControleXInput.Esquerda) != 0) MoverValor(-1);
        else if ((b & ControleXInput.Direita) != 0) MoverValor(1);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing) timer.Dispose();
        base.Dispose(disposing);
    }
}

// Modal limpa para comparar os 3 presets lado a lado (100% transparente, zero promessas de FPS).
sealed class ComparePresetsForm : Form
{
    [DllImport("dwmapi.dll")]
    static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

    public ComparePresetsForm(Tema tema, bool en)
    {
        Text = en ? "Preset Comparison" : "Compara\u00e7\u00e3o dos Presets";
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false; MinimizeBox = false;
        StartPosition = FormStartPosition.CenterParent;
        BackColor = Tema.Card; ForeColor = Tema.Texto;
        ClientSize = new Size(tema.S(720), tema.S(340));

        string[][] cols = en
            ? new[] {
                new[] {
                    "RDNA 1 Tuned  \u2605",
                    "Recommended for max smoothness",
                    "\u2022 Base: Series S + settings.rdna1.ini\n\n" +
                    "\u2022 Shadows: 3 near cascades kept; distant & dynamic RT off\n\n" +
                    "\u2022 Effects: GI, reflections, water (no SSR), volumetrics Low\n\n" +
                    "\u2022 World: grass 25%, crowds 15%, traffic 20%, dynamic LOD"
                },
                new[] {
                    "Series S Native  \u2605",
                    "Recommended for 8 GB VRAM",
                    "\u2022 Base: stock Xbox Series S (clean settings.ini)\n\n" +
                    "\u2022 Zero visual cuts: full shadows, GI, water & reflections\n\n" +
                    "\u2022 Crowds & traffic: 100% original console density\n\n" +
                    "\u2022 Streaming pool (~1.3 GB): fits 8 GB VRAM cleanly"
                },
                new[] {
                    "Series X Native",
                    "Max fidelity (heavier)",
                    "\u2022 Base: stock Xbox Series X (clean settings.ini)\n\n" +
                    "\u2022 Highest draw distance (LOD), textures & reflections\n\n" +
                    "\u2022 Crowds & traffic: 100% original console density\n\n" +
                    "\u2022 Larger pool (~2.2 GB): heavier on 8 GB VRAM & 16 GB RAM"
                }
            }
            : new[] {
                new[] {
                    "RDNA 1 Otimizado  \u2605",
                    "Recomendado para m\u00e1xima leveza",
                    "\u2022 Base: Series S + settings.rdna1.ini\n\n" +
                    "\u2022 Sombras: mant\u00e9m 3 cascatas pr\u00f3ximas; corta distantes e RT\n\n" +
                    "\u2022 Efeitos: GI, reflexos, \u00e1gua (sem SSR) e volum\u00e9tricos Low\n\n" +
                    "\u2022 Mundo: grama 25%, NPCs 15%, tr\u00e1fego 20%, LOD din\u00e2mico"
                },
                new[] {
                    "Series S Nativo  \u2605",
                    "Recomendado para 8 GB VRAM",
                    "\u2022 Base: Xbox Series S original (settings.ini limpo)\n\n" +
                    "\u2022 Zero cortes: sombras, GI, \u00e1gua e reflexos intactos\n\n" +
                    "\u2022 Multid\u00e3o e tr\u00e1fego: 100% originais do jogo\n\n" +
                    "\u2022 Pool de streaming (~1,3 GB): ideal para 8 GB de VRAM"
                },
                new[] {
                    "Series X Nativo",
                    "Fidelidade m\u00e1xima (mais pesado)",
                    "\u2022 Base: Xbox Series X original (settings.ini limpo)\n\n" +
                    "\u2022 Maior dist\u00e2ncia de detalhes (LOD), texturas e reflexos\n\n" +
                    "\u2022 Multid\u00e3o e tr\u00e1fego: 100% originais do jogo\n\n" +
                    "\u2022 Pool maior (~2,2 GB): mais pesado em 8 GB VRAM e 16 GB RAM"
                }
            };

        int w = 216, gap = 14, x = 22;
        for (int i = 0; i < 3; i++)
        {
            var card = new Panel();
            card.BackColor = Tema.Campo;
            card.SetBounds(tema.S(x + i * (w + gap)), tema.S(18), tema.S(w), tema.S(254));
            bool rec = i < 2;
            card.Paint += delegate(object s, PaintEventArgs pe)
            {
                using (var pen = new Pen(rec ? Tema.DestaqueBorda : Tema.Borda, 1))
                    pe.Graphics.DrawRectangle(pen, 0, 0, card.Width - 1, card.Height - 1);
            };
            var t1 = new Label { Text = cols[i][0], Font = tema.Pill, ForeColor = rec ? Tema.Destaque : Tema.Texto, BackColor = Tema.Campo };
            t1.SetBounds(tema.S(12), tema.S(12), tema.S(w - 24), tema.S(22));
            var t2 = new Label { Text = cols[i][1], Font = tema.PillSub, ForeColor = Tema.TextoFraco, BackColor = Tema.Campo };
            t2.SetBounds(tema.S(12), tema.S(34), tema.S(w - 24), tema.S(18));
            var t3 = new Label { Text = cols[i][2], Font = tema.InfoCorpo, ForeColor = Color.FromArgb(205, 212, 224), BackColor = Tema.Campo };
            t3.SetBounds(tema.S(12), tema.S(60), tema.S(w - 24), tema.S(184));
            card.Controls.Add(t1); card.Controls.Add(t2); card.Controls.Add(t3);
            Controls.Add(card);
        }

        var ok = new DarkButton(tema, en ? "Got it" : "Entendi", true);
        ok.SetBounds(tema.S(598), tema.S(286), tema.S(100), tema.S(36));
        ok.Click += delegate { Close(); };
        Controls.Add(ok);
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        int on = 1;
        try { if (DwmSetWindowAttribute(Handle, 20, ref on, 4) != 0) DwmSetWindowAttribute(Handle, 19, ref on, 4); } catch { }
    }
}

// Modal limpa de Opcoes Avancadas, user.ps1, Pasta do Jogo e Logs.
sealed class AdvancedForm : Form
{
    [DllImport("dwmapi.dll")]
    static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

    readonly string root, userPs1Path;
    readonly CheckBox chkUntouched, chkOneQueue, chkCardTimes;
    readonly TextBox txtUserPs1;

    public bool SkipUntouched { get { return chkUntouched.Checked; } }
    public bool OneQueue { get { return chkOneQueue.Checked; } }
    public bool CardTimes { get { return chkCardTimes.Checked; } }
    public bool ResetDefaults { get; private set; }

    public AdvancedForm(Tema tema, string root, bool en, bool skipUntouched, bool oneQueue, bool cardTimes)
    {
        this.root = root;
        this.userPs1Path = Path.Combine(root, "user.ps1");

        Text = en ? "Advanced Options & Diagnostics" : "Op\u00e7\u00f5es Avan\u00e7adas & Diagn\u00f3stico";
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false; MinimizeBox = false;
        StartPosition = FormStartPosition.CenterParent;
        BackColor = Tema.Card; ForeColor = Tema.Texto;
        ClientSize = new Size(tema.S(540), tema.S(410));

        var l1 = new Label { Text = en ? "V17 ENGINE FLAGS" : "FLAGS DA ENGINE V17", Font = tema.Secao, ForeColor = Tema.TextoFraco };
        l1.SetBounds(tema.S(22), tema.S(16), tema.S(496), tema.S(18));
        Controls.Add(l1);

        chkUntouched = MakeCheck(tema, en
            ? "Skip untouched command lists (LARP_OPT_SKIP_UNTOUCHED_LISTS=1)"
            : "Pular listas intocadas (LARP_OPT_SKIP_UNTOUCHED_LISTS=1)", skipUntouched, 22, 40, 496);
        chkOneQueue = MakeCheck(tema, en
            ? "Single GPU queue mode (LARP_ONE_QUEUE=1, diagnostic)"
            : "Modo fila \u00fanica na GPU (LARP_ONE_QUEUE=1, diagn\u00f3stico)", oneQueue, 22, 68, 496);
        chkCardTimes = MakeCheck(tema, en
            ? "GPU timing profiler in play.log (LARP_CARD_TIMES=1)"
            : "Perfilador de tempos da GPU no play.log (LARP_CARD_TIMES=1)", cardTimes, 22, 96, 496);
        Controls.Add(chkUntouched); Controls.Add(chkOneQueue); Controls.Add(chkCardTimes);

        var l2 = new Label { Text = "USER.PS1", Font = tema.Secao, ForeColor = Tema.TextoFraco };
        l2.SetBounds(tema.S(22), tema.S(134), tema.S(200), tema.S(18));
        Controls.Add(l2);

        txtUserPs1 = new TextBox();
        txtUserPs1.Multiline = true;
        txtUserPs1.ScrollBars = ScrollBars.Vertical;
        txtUserPs1.BackColor = Tema.Campo;
        txtUserPs1.ForeColor = Tema.Texto;
        txtUserPs1.BorderStyle = BorderStyle.FixedSingle;
        txtUserPs1.Font = tema.Mono;
        txtUserPs1.SetBounds(tema.S(22), tema.S(158), tema.S(496), tema.S(120));
        try
        {
            txtUserPs1.Text = File.Exists(userPs1Path)
                ? File.ReadAllText(userPs1Path, Encoding.UTF8)
                : "# Suas variaveis LARP_ extras (vazio = padroes).";
        }
        catch { txtUserPs1.Text = "# Suas variaveis LARP_ extras (vazio = padroes)."; }
        Controls.Add(txtUserPs1);

        var btnGameDir = new DarkButton(tema, en ? "Game Folder" : "Pasta do Jogo");
        btnGameDir.SetBounds(tema.S(22), tema.S(294), tema.S(156), tema.S(34));
        btnGameDir.Click += delegate { LarpCore.EscolherPastaDoJogo(root, en); };
        Controls.Add(btnGameDir);

        var btnLog = new DarkButton(tema, en ? "Open play.log" : "Abrir play.log");
        btnLog.SetBounds(tema.S(192), tema.S(294), tema.S(156), tema.S(34));
        btnLog.Click += delegate
        {
            string log = Path.Combine(root, "logs", "play.log");
            if (File.Exists(log)) { try { Process.Start(log); } catch { } }
            else MessageBox.Show(this, en ? "No play.log yet." : "Ainda n\u00e3o existe play.log.", "Larp-Navi", MessageBoxButtons.OK, MessageBoxIcon.Information);
        };
        Controls.Add(btnLog);

        var btnReset = new DarkButton(tema, en ? "Reset Defaults" : "Restaurar Padr\u00e3o");
        btnReset.SetBounds(tema.S(362), tema.S(294), tema.S(156), tema.S(34));
        btnReset.Click += delegate
        {
            ResetDefaults = true;
            chkUntouched.Checked = true;
            chkOneQueue.Checked = false;
            chkCardTimes.Checked = false;
            txtUserPs1.Text = "# Suas variaveis LARP_ extras (vazio = padroes).";
        };
        Controls.Add(btnReset);

        var btnCancel = new DarkButton(tema, en ? "Cancel" : "Cancelar");
        btnCancel.SetBounds(tema.S(314), tema.S(352), tema.S(96), tema.S(36));
        btnCancel.Click += delegate { DialogResult = DialogResult.Cancel; Close(); };
        Controls.Add(btnCancel);

        var btnSave = new DarkButton(tema, en ? "Save" : "Salvar", true);
        btnSave.SetBounds(tema.S(422), tema.S(352), tema.S(96), tema.S(36));
        btnSave.Click += delegate
        {
            try { File.WriteAllText(userPs1Path, txtUserPs1.Text, new UTF8Encoding(false)); } catch { }
            DialogResult = DialogResult.OK;
            Close();
        };
        Controls.Add(btnSave);
    }

    CheckBox MakeCheck(Tema tema, string text, bool check, int x, int y, int w)
    {
        var c = new CheckBox();
        c.Text = text;
        c.Checked = check;
        c.Font = tema.InfoCorpo;
        c.ForeColor = Tema.Texto;
        c.BackColor = Tema.Card;
        c.SetBounds(tema.S(x), tema.S(y), tema.S(w), tema.S(24));
        return c;
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        int on = 1;
        try { if (DwmSetWindowAttribute(Handle, 20, ref on, 4) != 0) DwmSetWindowAttribute(Handle, 19, ref on, 4); } catch { }
    }
}
