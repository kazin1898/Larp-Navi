// Larp-Navi Seletor.exe (v17) - launcher WPF moderno, compacto, animado e bilingue (PT-BR / EN).
// Zero dependencias externas (usa WPF do .NET Framework 4 nativo do Windows).
// Recursos: Segoe UI Variable + DirectWrite, pills com indicador deslizante 60fps, dropdowns dark arredondados,
// transparencia dos presets (sem promessa de FPS), MVFG 2x, update via GitHub, user.ps1, teclado + controle Xbox.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Effects;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using Path = System.IO.Path;

[assembly: AssemblyTitle("Larp-Navi Seletor")]
[assembly: AssemblyProduct("Larp-Navi")]
[assembly: AssemblyDescription("GTA VI Larp-Navi v17: launcher RDNA 1 moderno bilingue com update via GitHub")]
[assembly: AssemblyVersion("17.0.0.0")]
[assembly: AssemblyFileVersion("17.0.0.0")]

static class Seletor
{
    const string ExeName = "Larp-Navi Seletor.exe";
    const string LogName = "larp-navi-seletor.log";
    const string ArquivoUltima = "Larp-Navi Seletor.ini";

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

        var app = new Application();
        app.ShutdownMode = ShutdownMode.OnMainWindowClose;
        var win = new LauncherWindow(root, inicial, en);
        app.MainWindow = win;
        app.Run(win);

        if (win.Atualizando)
        {
            SalvarUltima(ultimaPath, win.EscolhaAtual(), win.Ingles);
            return 0;
        }
        if (win.Resultado == null) return 0;

        SalvarUltima(ultimaPath, win.Resultado, win.Ingles);
        return LarpCore.Jogar(root, ExeName, LogName, Cabecalho(win.Resultado), win.Resultado, args, win.Ingles);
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
            if (!info.IsNewer || info.Tag != "v17.2" || info.AssetName != "Larp-Navi-v17.2-RDNA1.zip")
                throw new Exception("parse mismatch");
            if (info.ExpectedSha256 != "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
                throw new Exception("sha mismatch");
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
            return new Escolha(preset, engine, scale ?? "quality", fg, res, semMouse, skipUntouched, oneQueue, cardTimes);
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

// Paleta e helpers visuais modernos (DirectWrite + Segoe UI Variable + cantos arredondados).
static class UiTheme
{
    public static readonly Color BgWindow = Color.FromRgb(15, 17, 24);
    public static readonly Color BgFooter = Color.FromRgb(12, 14, 20);
    public static readonly Color BgTrack = Color.FromRgb(22, 25, 35);
    public static readonly Color BgCard = Color.FromRgb(24, 28, 39);
    public static readonly Color BgHover = Color.FromRgb(33, 38, 52);
    public static readonly Color BorderSubtle = Color.FromRgb(42, 48, 64);
    public static readonly Color BorderHover = Color.FromRgb(68, 77, 102);

    public static readonly Color Accent = Color.FromRgb(236, 64, 122);
    public static readonly Color AccentLight = Color.FromRgb(255, 102, 154);
    public static readonly Color AccentBg = Color.FromArgb(46, 236, 64, 122);
    public static readonly Color AccentBorder = Color.FromArgb(185, 236, 64, 122);

    public static readonly Color Green = Color.FromRgb(52, 211, 153);
    public static readonly Color GreenBg = Color.FromArgb(36, 52, 211, 153);

    public static readonly Color TextPrimary = Color.FromRgb(243, 245, 250);
    public static readonly Color TextSecondary = Color.FromRgb(156, 164, 184);
    public static readonly Color TextMuted = Color.FromRgb(108, 117, 138);

    public static readonly FontFamily UiFont = new FontFamily("Segoe UI Variable Text, Segoe UI Variable Display, Segoe UI");
    public static readonly FontFamily DisplayFont = new FontFamily("Segoe UI Variable Display, Segoe UI Semibold, Segoe UI");
    public static readonly FontFamily MonoFont = new FontFamily("Cascadia Mono, Consolas");

    public static SolidColorBrush B(Color c) { var b = new SolidColorBrush(c); b.Freeze(); return b; }

    [DllImport("dwmapi.dll")]
    static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

    public static void ApplyDarkTitleBar(Window w)
    {
        IntPtr hwnd = new WindowInteropHelper(w).Handle;
        if (hwnd == IntPtr.Zero) return;
        int dark = 1;
        try { if (DwmSetWindowAttribute(hwnd, 20, ref dark, 4) != 0) DwmSetWindowAttribute(hwnd, 19, ref dark, 4); } catch { }
        // Windows 11 rounded window corners (DWMWA_WINDOW_CORNER_PREFERENCE = 33, DWMWCP_ROUND = 2).
        int round = 2;
        try { DwmSetWindowAttribute(hwnd, 33, ref round, 4); } catch { }
    }

    public static BitmapSource LoadAppIcon()
    {
        try
        {
            using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("larp-navi.ico"))
            {
                if (s == null) return null;
                var dec = new IconBitmapDecoder(s, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad);
                BitmapFrame best = dec.Frames[0];
                foreach (var f in dec.Frames)
                    if (f.PixelWidth >= 48 && f.PixelWidth <= 128 && f.PixelWidth > best.PixelWidth) best = f;
                best.Freeze();
                return best;
            }
        }
        catch { return null; }
    }

    public static System.Windows.Forms.IWin32Window Win32Owner(Window w)
    {
        return new Win32Wrap(new WindowInteropHelper(w).Handle);
    }

    sealed class Win32Wrap : System.Windows.Forms.IWin32Window
    {
        readonly IntPtr handle;
        public Win32Wrap(IntPtr h) { handle = h; }
        public IntPtr Handle { get { return handle; } }
    }
}

sealed class SegmentOption
{
    public string Title;
    public string Sub;
    public bool AccentSub;
    public SegmentOption(string title, string sub = null, bool accentSub = false)
    {
        Title = title; Sub = sub; AccentSub = accentSub;
    }
}

// Controle segmentado moderno com indicador pill que desliza suavemente (60fps CubicEase).
sealed class AnimatedSegment : Border
{
    readonly Grid rootGrid;
    readonly Border indicator;
    readonly TranslateTransform indicatorTx;
    readonly Grid buttonsGrid;
    readonly List<Border> cells = new List<Border>();
    readonly List<TextBlock> titleBlocks = new List<TextBlock>();
    readonly List<TextBlock> subBlocks = new List<TextBlock>();

    SegmentOption[] options;
    int selected;
    bool isFocusedRow;

    public event EventHandler Changed;

    public AnimatedSegment(SegmentOption[] options, int initialIndex, double height)
    {
        this.options = options;
        this.selected = Math.Max(0, Math.Min(options.Length - 1, initialIndex));

        Height = height;
        CornerRadius = new CornerRadius(12);
        Background = UiTheme.B(UiTheme.BgTrack);
        BorderBrush = UiTheme.B(UiTheme.BorderSubtle);
        BorderThickness = new Thickness(1);
        Padding = new Thickness(4);
        SnapsToDevicePixels = true;

        rootGrid = new Grid();
        indicatorTx = new TranslateTransform();
        indicator = new Border
        {
            CornerRadius = new CornerRadius(9),
            Background = UiTheme.B(UiTheme.AccentBg),
            BorderBrush = UiTheme.B(UiTheme.AccentBorder),
            BorderThickness = new Thickness(1.2),
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Stretch,
            RenderTransform = indicatorTx,
            Effect = new DropShadowEffect
            {
                Color = UiTheme.Accent,
                BlurRadius = 12,
                ShadowDepth = 0,
                Opacity = 0.22
            }
        };
        rootGrid.Children.Add(indicator);

        buttonsGrid = new Grid();
        rootGrid.Children.Add(buttonsGrid);
        Child = rootGrid;

        RebuildCells();
        SizeChanged += delegate { PositionIndicator(false); };
        Loaded += delegate { PositionIndicator(false); };
    }

    public int Selected
    {
        get { return selected; }
        set
        {
            int v = Math.Max(0, Math.Min(options.Length - 1, value));
            if (v == selected) return;
            selected = v;
            UpdateCellStyles();
            PositionIndicator(true);
            if (Changed != null) Changed(this, EventArgs.Empty);
        }
    }

    public bool RowFocused
    {
        get { return isFocusedRow; }
        set
        {
            isFocusedRow = value;
            BorderBrush = UiTheme.B(value ? UiTheme.AccentBorder : UiTheme.BorderSubtle);
        }
    }

    public void Move(int delta)
    {
        if (options.Length == 0) return;
        Selected = (selected + delta + options.Length) % options.Length;
    }

    public void UpdateOptions(SegmentOption[] newOptions)
    {
        options = newOptions;
        if (selected >= options.Length) selected = 0;
        if (cells.Count != options.Length)
        {
            RebuildCells();
            PositionIndicator(false);
            return;
        }
        for (int i = 0; i < options.Length; i++)
        {
            titleBlocks[i].Text = options[i].Title;
            if (subBlocks[i] != null)
            {
                subBlocks[i].Text = options[i].Sub ?? "";
                subBlocks[i].Foreground = UiTheme.B(options[i].AccentSub ? UiTheme.AccentLight : UiTheme.TextMuted);
            }
        }
        UpdateCellStyles();
    }

    void RebuildCells()
    {
        buttonsGrid.Children.Clear();
        buttonsGrid.ColumnDefinitions.Clear();
        cells.Clear();
        titleBlocks.Clear();
        subBlocks.Clear();

        for (int i = 0; i < options.Length; i++)
        {
            buttonsGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            int idx = i;
            var cell = new Border
            {
                CornerRadius = new CornerRadius(9),
                Background = Brushes.Transparent,
                Cursor = Cursors.Hand
            };
            var stack = new StackPanel
            {
                VerticalAlignment = VerticalAlignment.Center,
                HorizontalAlignment = HorizontalAlignment.Center
            };
            var t1 = new TextBlock
            {
                Text = options[i].Title,
                FontFamily = UiTheme.UiFont,
                FontSize = 13,
                FontWeight = FontWeights.SemiBold,
                HorizontalAlignment = HorizontalAlignment.Center,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            stack.Children.Add(t1);
            TextBlock t2 = null;
            if (!string.IsNullOrEmpty(options[i].Sub))
            {
                t2 = new TextBlock
                {
                    Text = options[i].Sub,
                    FontFamily = UiTheme.UiFont,
                    FontSize = 10.5,
                    FontWeight = FontWeights.SemiBold,
                    HorizontalAlignment = HorizontalAlignment.Center,
                    Margin = new Thickness(0, 1, 0, 0),
                    Foreground = UiTheme.B(options[i].AccentSub ? UiTheme.AccentLight : UiTheme.TextMuted)
                };
                stack.Children.Add(t2);
            }
            cell.Child = stack;
            cell.MouseEnter += delegate { if (idx != selected) cell.Background = UiTheme.B(Color.FromArgb(95, 42, 48, 66)); };
            cell.MouseLeave += delegate { cell.Background = Brushes.Transparent; };
            cell.MouseLeftButtonDown += delegate { Selected = idx; };

            Grid.SetColumn(cell, i);
            buttonsGrid.Children.Add(cell);
            cells.Add(cell);
            titleBlocks.Add(t1);
            subBlocks.Add(t2);
        }
        UpdateCellStyles();
    }

    void UpdateCellStyles()
    {
        for (int i = 0; i < titleBlocks.Count; i++)
        {
            bool sel = i == selected;
            titleBlocks[i].Foreground = UiTheme.B(sel ? UiTheme.TextPrimary : UiTheme.TextSecondary);
            if (sel) cells[i].Background = Brushes.Transparent;
        }
    }

    void PositionIndicator(bool animate)
    {
        if (options.Length == 0 || rootGrid.ActualWidth <= 0) return;
        double cellW = rootGrid.ActualWidth / options.Length;
        double targetX = selected * cellW;
        indicator.Width = Math.Max(0, cellW);
        if (!animate)
        {
            indicatorTx.BeginAnimation(TranslateTransform.XProperty, null);
            indicatorTx.X = targetX;
            return;
        }
        var anim = new DoubleAnimation(targetX, TimeSpan.FromMilliseconds(190))
        {
            EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
        };
        indicatorTx.BeginAnimation(TranslateTransform.XProperty, anim);
    }
}

// Dropdown escuro arredondado proprio (zero borda branca / seta cinza do WinForms!).
sealed class ModernDropdown : Border
{
    readonly TextBlock valueText;
    readonly TextBlock chevron;
    readonly RotateTransform chevronRot;
    readonly Popup popup;
    readonly StackPanel menuPanel;
    readonly Border menuFrame;

    string[] items = new string[0];
    int selected;
    bool enabled = true;
    bool isFocusedRow;
    bool armedForOpen;

    public event EventHandler Changed;

    public ModernDropdown(double height)
    {
        Height = height;
        CornerRadius = new CornerRadius(11);
        Background = UiTheme.B(UiTheme.BgTrack);
        BorderBrush = UiTheme.B(UiTheme.BorderSubtle);
        BorderThickness = new Thickness(1);
        Padding = new Thickness(13, 0, 12, 0);
        Cursor = Cursors.Hand;

        var g = new Grid();
        g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        valueText = new TextBlock
        {
            FontFamily = UiTheme.UiFont,
            FontSize = 13,
            FontWeight = FontWeights.Medium,
            Foreground = UiTheme.B(UiTheme.TextPrimary),
            VerticalAlignment = VerticalAlignment.Center,
            TextTrimming = TextTrimming.CharacterEllipsis
        };
        Grid.SetColumn(valueText, 0);
        g.Children.Add(valueText);

        chevronRot = new RotateTransform(0);
        chevron = new TextBlock
        {
            Text = "\u25be",
            FontFamily = UiTheme.UiFont,
            FontSize = 13,
            Foreground = UiTheme.B(UiTheme.TextSecondary),
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(8, 0, 0, 0),
            RenderTransformOrigin = new Point(0.5, 0.5),
            RenderTransform = chevronRot
        };
        Grid.SetColumn(chevron, 1);
        g.Children.Add(chevron);
        Child = g;

        menuPanel = new StackPanel();
        menuFrame = new Border
        {
            CornerRadius = new CornerRadius(12),
            Background = UiTheme.B(Color.FromRgb(20, 23, 33)),
            BorderBrush = UiTheme.B(UiTheme.BorderHover),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(5),
            Margin = new Thickness(0, 4, 8, 12),
            Effect = new DropShadowEffect
            {
                Color = Colors.Black,
                BlurRadius = 18,
                ShadowDepth = 4,
                Opacity = 0.55
            },
            Child = menuPanel
        };

        popup = new Popup
        {
            PlacementTarget = this,
            Placement = PlacementMode.Bottom,
            StaysOpen = false,
            AllowsTransparency = true,
            PopupAnimation = PopupAnimation.Fade,
            Child = menuFrame
        };
        popup.Opened += delegate
        {
            IsHitTestVisible = false;
            AnimateChevron(180);
        };
        popup.Closed += delegate
        {
            armedForOpen = false;
            AnimateChevron(0);
            Dispatcher.BeginInvoke(DispatcherPriority.Input, (Action)delegate { IsHitTestVisible = true; });
        };

        MouseEnter += delegate { if (enabled) BorderBrush = UiTheme.B(isFocusedRow ? UiTheme.Accent : UiTheme.BorderHover); };
        MouseLeave += delegate { armedForOpen = false; BorderBrush = UiTheme.B(isFocusedRow ? UiTheme.AccentBorder : UiTheme.BorderSubtle); };
        MouseLeftButtonDown += delegate(object s, MouseButtonEventArgs ev)
        {
            if (!enabled || popup.IsOpen) return;
            ev.Handled = true;
            armedForOpen = true;
        };
        MouseLeftButtonUp += delegate(object s, MouseButtonEventArgs ev)
        {
            if (!enabled) return;
            ev.Handled = true;
            if (!armedForOpen) return;
            armedForOpen = false;
            IsHitTestVisible = false;
            menuFrame.Width = Math.Max(220, ActualWidth);
            popup.IsOpen = true;
        };
    }

    public int Selected
    {
        get { return selected; }
        set
        {
            if (items.Length == 0) return;
            int v = Math.Max(0, Math.Min(items.Length - 1, value));
            if (v == selected && valueText.Text == items[v]) return;
            selected = v;
            valueText.Text = items[selected];
            RebuildMenu();
            if (Changed != null) Changed(this, EventArgs.Empty);
        }
    }

    public bool Active
    {
        get { return enabled; }
        set
        {
            enabled = value;
            Cursor = value ? Cursors.Hand : Cursors.Arrow;
            Opacity = value ? 1.0 : 0.42;
            if (!value) popup.IsOpen = false;
        }
    }

    public bool RowFocused
    {
        get { return isFocusedRow; }
        set
        {
            isFocusedRow = value;
            BorderBrush = UiTheme.B(value ? UiTheme.AccentBorder : UiTheme.BorderSubtle);
        }
    }

    public void Move(int delta)
    {
        if (!enabled || items.Length == 0) return;
        Selected = (selected + delta + items.Length) % items.Length;
    }

    public void SetItems(string[] newItems, int selectIdx)
    {
        items = newItems;
        selected = Math.Max(0, Math.Min(items.Length - 1, selectIdx));
        valueText.Text = items.Length > 0 ? items[selected] : "";
        RebuildMenu();
    }

    void AnimateChevron(double angle)
    {
        var anim = new DoubleAnimation(angle, TimeSpan.FromMilliseconds(150))
        {
            EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
        };
        chevronRot.BeginAnimation(RotateTransform.AngleProperty, anim);
    }

    void RebuildMenu()
    {
        menuPanel.Children.Clear();
        for (int i = 0; i < items.Length; i++)
        {
            int idx = i;
            bool sel = i == selected;
            var row = new Border
            {
                CornerRadius = new CornerRadius(8),
                Padding = new Thickness(10, 7, 10, 7),
                Margin = new Thickness(0, 1, 0, 1),
                Background = sel ? UiTheme.B(UiTheme.AccentBg) : Brushes.Transparent,
                Cursor = Cursors.Hand
            };
            var rowGrid = new Grid();
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            var lbl = new TextBlock
            {
                Text = items[i],
                FontFamily = UiTheme.UiFont,
                FontSize = 12.8,
                FontWeight = sel ? FontWeights.SemiBold : FontWeights.Normal,
                Foreground = UiTheme.B(sel ? UiTheme.TextPrimary : UiTheme.TextSecondary),
                VerticalAlignment = VerticalAlignment.Center
            };
            Grid.SetColumn(lbl, 0);
            rowGrid.Children.Add(lbl);

            if (sel)
            {
                var dot = new Ellipse
                {
                    Width = 6,
                    Height = 6,
                    Fill = UiTheme.B(UiTheme.Accent),
                    VerticalAlignment = VerticalAlignment.Center,
                    Margin = new Thickness(8, 0, 2, 0)
                };
                Grid.SetColumn(dot, 1);
                rowGrid.Children.Add(dot);
            }

            row.Child = rowGrid;
            row.MouseEnter += delegate { if (!sel) row.Background = UiTheme.B(UiTheme.BgHover); };
            row.MouseLeave += delegate { if (!sel) row.Background = Brushes.Transparent; };
            row.MouseLeftButtonDown += delegate(object s, MouseButtonEventArgs ev)
            {
                ev.Handled = true;
            };
            row.MouseLeftButtonUp += delegate(object s, MouseButtonEventArgs ev)
            {
                ev.Handled = true;
                popup.IsOpen = false;
                Selected = idx;
            };
            menuPanel.Children.Add(row);
        }
    }
}

// Botao moderno arredondado com hover suave e micro-animacao de clique.
sealed class ModernButton : Border
{
    readonly TextBlock label;
    readonly ScaleTransform scale;
    readonly bool primary;
    bool greenHighlight;

    public event EventHandler Clicked;

    public ModernButton(string text, bool primary = false, double height = 34, double padX = 14)
    {
        this.primary = primary;
        Height = height;
        CornerRadius = new CornerRadius(primary ? 12 : 9);
        Padding = new Thickness(padX, 0, padX, 0);
        Cursor = Cursors.Hand;
        RenderTransformOrigin = new Point(0.5, 0.5);
        scale = new ScaleTransform(1, 1);
        RenderTransform = scale;

        label = new TextBlock
        {
            Text = text,
            FontFamily = UiTheme.UiFont,
            FontSize = primary ? 14 : 12,
            FontWeight = FontWeights.SemiBold,
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Center
        };
        Child = label;

        ApplyRestVisual();

        MouseEnter += delegate
        {
            if (!IsEnabled) return;
            if (primary)
            {
                Effect = new DropShadowEffect { Color = UiTheme.Accent, BlurRadius = 18, ShadowDepth = 0, Opacity = 0.55 };
                AnimateScale(1.02);
            }
            else if (greenHighlight)
            {
                Background = UiTheme.B(Color.FromArgb(58, 52, 211, 153));
            }
            else
            {
                Background = UiTheme.B(UiTheme.BgHover);
                BorderBrush = UiTheme.B(UiTheme.BorderHover);
            }
        };
        MouseLeave += delegate
        {
            ApplyRestVisual();
            AnimateScale(1.0);
        };
        MouseLeftButtonDown += delegate
        {
            if (!IsEnabled) return;
            AnimateScale(0.96);
        };
        MouseLeftButtonUp += delegate
        {
            if (!IsEnabled) return;
            AnimateScale(1.0);
            if (Clicked != null) Clicked(this, EventArgs.Empty);
        };
    }

    public string ButtonText
    {
        get { return label.Text; }
        set { label.Text = value; }
    }

    public bool GreenHighlight
    {
        get { return greenHighlight; }
        set { greenHighlight = value; ApplyRestVisual(); }
    }

    void ApplyRestVisual()
    {
        if (primary)
        {
            Background = new LinearGradientBrush(UiTheme.Accent, Color.FromRgb(204, 24, 92), 18);
            BorderThickness = new Thickness(0);
            label.Foreground = Brushes.White;
            Effect = new DropShadowEffect { Color = UiTheme.Accent, BlurRadius = 14, ShadowDepth = 0, Opacity = 0.35 };
        }
        else if (greenHighlight)
        {
            Background = UiTheme.B(UiTheme.GreenBg);
            BorderBrush = UiTheme.B(UiTheme.Green);
            BorderThickness = new Thickness(1);
            label.Foreground = UiTheme.B(UiTheme.Green);
            Effect = null;
        }
        else
        {
            Background = UiTheme.B(UiTheme.BgTrack);
            BorderBrush = UiTheme.B(UiTheme.BorderSubtle);
            BorderThickness = new Thickness(1);
            label.Foreground = UiTheme.B(UiTheme.TextPrimary);
            Effect = null;
        }
    }

    void AnimateScale(double to)
    {
        var a = new DoubleAnimation(to, TimeSpan.FromMilliseconds(110))
        {
            EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
        };
        scale.BeginAnimation(ScaleTransform.ScaleXProperty, a);
        scale.BeginAnimation(ScaleTransform.ScaleYProperty, a);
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

sealed class LauncherWindow : Window
{
    static readonly int[] FgIds = { 0, 1, 7, 8, 4, 5, 6, 2, 3 };

    readonly string root;
    readonly ControleXInput controle = new ControleXInput();
    readonly DispatcherTimer padTimer = new DispatcherTimer();

    bool en;
    bool skipUntouched, oneQueue, cardTimes;
    ReleaseInfo latestRelease;

    // Textos dinamicos
    readonly TextBlock txtSub, txtPresetSec, txtCompareLink, txtInfoTitle, txtInfoTag, txtInfoBody;
    readonly TextBlock txtResSec, txtResReadout, txtUpSec, txtScaleSec, txtInternalRes, txtFgSec, txtInputSec;
    readonly TextBlock txtSummary, txtHint, txtLogsLink;
    readonly Border infoCard;
    readonly TranslateTransform infoSlide;

    // Controles interativos
    readonly AnimatedSegment segPreset, segRes, segUpscaler, segInput;
    readonly ModernDropdown ddScale, ddFg;
    readonly ModernButton btnLang, btnUpdate, btnAdv, btnPlay;

    int activeRow;

    public Escolha Resultado { get; private set; }
    public bool Ingles { get { return en; } }
    public bool Atualizando { get; private set; }

    public LauncherWindow(string root, Escolha inicial, bool ingles)
    {
        this.root = root;
        this.en = ingles;
        this.skipUntouched = inicial.SkipUntouchedLists;
        this.oneQueue = inicial.OneQueue;
        this.cardTimes = inicial.CardTimes;

        Title = "Larp-Navi";
        Width = 800;
        Height = 656;
        ResizeMode = ResizeMode.CanMinimize;
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
        Background = UiTheme.B(UiTheme.BgWindow);
        FontFamily = UiTheme.UiFont;
        TextOptions.SetTextFormattingMode(this, TextFormattingMode.Ideal);
        TextOptions.SetTextRenderingMode(this, TextRenderingMode.ClearType);

        BitmapSource appIcon = UiTheme.LoadAppIcon();
        if (appIcon != null) Icon = appIcon;

        var outer = new DockPanel { LastChildFill = true };

        // 1) Faixa gradiente Vice fina no topo (3.5px)
        var topGlow = new Border
        {
            Height = 3.5,
            Background = new LinearGradientBrush(
                new GradientStopCollection
                {
                    new GradientStop(UiTheme.Accent, 0.0),
                    new GradientStop(Color.FromRgb(142, 36, 170), 0.55),
                    new GradientStop(Color.FromRgb(57, 73, 171), 1.0)
                }, 0)
        };
        DockPanel.SetDock(topGlow, Dock.Top);
        outer.Children.Add(topGlow);

        // 2) Header limpo e bem espacado (zero sobreposicao!)
        var header = new Border
        {
            Padding = new Thickness(26, 16, 26, 15),
            BorderBrush = UiTheme.B(UiTheme.BorderSubtle),
            BorderThickness = new Thickness(0, 0, 0, 1)
        };
        var hGrid = new Grid();
        hGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        var brandStack = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        if (appIcon != null)
        {
            var iconHolder = new Border
            {
                Width = 40,
                Height = 40,
                CornerRadius = new CornerRadius(11),
                Background = UiTheme.B(UiTheme.BgTrack),
                BorderBrush = UiTheme.B(UiTheme.BorderSubtle),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(5),
                Margin = new Thickness(0, 0, 13, 0),
                Child = new Image { Source = appIcon, Stretch = Stretch.Uniform }
            };
            RenderOptions.SetBitmapScalingMode(iconHolder.Child, BitmapScalingMode.HighQuality);
            brandStack.Children.Add(iconHolder);
        }

        var titleCol = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        var titleRow = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        titleRow.Children.Add(new TextBlock
        {
            Text = "Larp-Navi",
            FontFamily = UiTheme.DisplayFont,
            FontSize = 20,
            FontWeight = FontWeights.SemiBold,
            Foreground = UiTheme.B(UiTheme.TextPrimary),
            VerticalAlignment = VerticalAlignment.Center
        });
        var badge = new Border
        {
            CornerRadius = new CornerRadius(10),
            Background = UiTheme.B(UiTheme.AccentBg),
            BorderBrush = UiTheme.B(UiTheme.AccentBorder),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(9, 2, 9, 2.5),
            Margin = new Thickness(10, 1, 0, 0),
            VerticalAlignment = VerticalAlignment.Center,
            Child = new TextBlock
            {
                Text = LarpCore.AppVersion + " \u00b7 RDNA 1",
                FontFamily = UiTheme.UiFont,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                Foreground = UiTheme.B(UiTheme.AccentLight)
            }
        };
        titleRow.Children.Add(badge);
        titleCol.Children.Add(titleRow);

        txtSub = new TextBlock
        {
            FontFamily = UiTheme.UiFont,
            FontSize = 12,
            Foreground = UiTheme.B(UiTheme.TextSecondary),
            Margin = new Thickness(0, 2, 0, 0)
        };
        titleCol.Children.Add(txtSub);
        brandStack.Children.Add(titleCol);
        Grid.SetColumn(brandStack, 0);
        hGrid.Children.Add(brandStack);

        var topActions = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        btnLang = new ModernButton(en ? "EN / PT" : "PT / EN", false, 32, 12);
        btnLang.Margin = new Thickness(0, 0, 8, 0);
        btnLang.Clicked += delegate { en = !en; ApplyLanguage(); };

        btnUpdate = new ModernButton("\u21bb Update", false, 32, 12);
        btnUpdate.Margin = new Thickness(0, 0, 8, 0);
        btnUpdate.Clicked += delegate { OnUpdateClicked(); };

        btnAdv = new ModernButton("", false, 32, 12);
        btnAdv.Clicked += delegate { OpenAdvanced(); };

        topActions.Children.Add(btnLang);
        topActions.Children.Add(btnUpdate);
        topActions.Children.Add(btnAdv);
        Grid.SetColumn(topActions, 1);
        hGrid.Children.Add(topActions);

        header.Child = hGrid;
        DockPanel.SetDock(header, Dock.Top);
        outer.Children.Add(header);

        // 3) Rodape limpo com resumo e botao PLAY em destaque
        var footer = new Border
        {
            Background = UiTheme.B(UiTheme.BgFooter),
            BorderBrush = UiTheme.B(UiTheme.BorderSubtle),
            BorderThickness = new Thickness(0, 1, 0, 0),
            Padding = new Thickness(26, 16, 26, 16)
        };
        var fGrid = new Grid();
        fGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        fGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        var sumCol = new StackPanel { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 16, 0) };
        txtSummary = new TextBlock
        {
            FontFamily = UiTheme.UiFont,
            FontSize = 13.5,
            FontWeight = FontWeights.SemiBold,
            Foreground = UiTheme.B(UiTheme.TextPrimary),
            TextTrimming = TextTrimming.CharacterEllipsis
        };
        var hintRow = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 4, 0, 0) };
        txtHint = new TextBlock { FontSize = 11.5, Foreground = UiTheme.B(UiTheme.TextMuted) };
        var sepDot = new TextBlock { Text = "  \u00b7  ", FontSize = 11.5, Foreground = UiTheme.B(UiTheme.TextMuted) };
        txtLogsLink = new TextBlock
        {
            Text = "Logs & user.ps1",
            FontSize = 11.5,
            Foreground = UiTheme.B(UiTheme.TextSecondary),
            TextDecorations = TextDecorations.Underline,
            Cursor = Cursors.Hand
        };
        txtLogsLink.MouseEnter += delegate { txtLogsLink.Foreground = UiTheme.B(UiTheme.AccentLight); };
        txtLogsLink.MouseLeave += delegate { txtLogsLink.Foreground = UiTheme.B(UiTheme.TextSecondary); };
        txtLogsLink.MouseLeftButtonDown += delegate { OpenAdvanced(); };

        hintRow.Children.Add(txtHint);
        hintRow.Children.Add(sepDot);
        hintRow.Children.Add(txtLogsLink);
        sumCol.Children.Add(txtSummary);
        sumCol.Children.Add(hintRow);
        Grid.SetColumn(sumCol, 0);
        fGrid.Children.Add(sumCol);

        btnPlay = new ModernButton("", true, 44, 30);
        btnPlay.MinWidth = 154;
        btnPlay.Clicked += delegate { ConfirmPlay(); };
        Grid.SetColumn(btnPlay, 1);
        fGrid.Children.Add(btnPlay);

        footer.Child = fGrid;
        DockPanel.SetDock(footer, Dock.Bottom);
        outer.Children.Add(footer);

        // 4) Corpo principal (4 blocos arejados, arredondados e animados)
        var body = new StackPanel { Margin = new Thickness(26, 20, 26, 18) };

        // --- Bloco 1: Console / Preset + Card de Transparencia ---
        var presetHdr = new Grid { Margin = new Thickness(0, 0, 0, 8) };
        txtPresetSec = SectionLabel();
        txtCompareLink = new TextBlock
        {
            FontSize = 11.5,
            Foreground = UiTheme.B(UiTheme.TextSecondary),
            TextDecorations = TextDecorations.Underline,
            HorizontalAlignment = HorizontalAlignment.Right,
            Cursor = Cursors.Hand
        };
        txtCompareLink.MouseEnter += delegate { txtCompareLink.Foreground = UiTheme.B(UiTheme.AccentLight); };
        txtCompareLink.MouseLeave += delegate { txtCompareLink.Foreground = UiTheme.B(UiTheme.TextSecondary); };
        txtCompareLink.MouseLeftButtonDown += delegate { OpenCompare(); };
        presetHdr.Children.Add(txtPresetSec);
        presetHdr.Children.Add(txtCompareLink);
        body.Children.Add(presetHdr);

        segPreset = new AnimatedSegment(new[]
        {
            new SegmentOption("1", "s", true),
            new SegmentOption("2", "s", true),
            new SegmentOption("3", "s", false)
        }, inicial.Preset - 1, 56);
        segPreset.Changed += delegate { UpdateStateUi(true); };
        body.Children.Add(segPreset);

        infoSlide = new TranslateTransform();
        infoCard = new Border
        {
            CornerRadius = new CornerRadius(12),
            Background = UiTheme.B(UiTheme.BgCard),
            BorderBrush = UiTheme.B(UiTheme.BorderSubtle),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(14, 10, 14, 11),
            Margin = new Thickness(0, 10, 0, 18),
            RenderTransform = infoSlide
        };
        var infoStack = new StackPanel();
        var infoTop = new Grid { Margin = new Thickness(0, 0, 0, 4) };
        txtInfoTitle = new TextBlock
        {
            FontSize = 12,
            FontWeight = FontWeights.SemiBold,
            Foreground = UiTheme.B(UiTheme.TextPrimary),
            VerticalAlignment = VerticalAlignment.Center
        };
        txtInfoTag = new TextBlock
        {
            FontSize = 11,
            FontWeight = FontWeights.SemiBold,
            Foreground = UiTheme.B(UiTheme.AccentLight),
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center
        };
        infoTop.Children.Add(txtInfoTitle);
        infoTop.Children.Add(txtInfoTag);
        txtInfoBody = new TextBlock
        {
            FontSize = 11.8,
            Foreground = UiTheme.B(UiTheme.TextSecondary),
            TextWrapping = TextWrapping.Wrap,
            LineHeight = 17
        };
        infoStack.Children.Add(infoTop);
        infoStack.Children.Add(txtInfoBody);
        infoCard.Child = infoStack;
        body.Children.Add(infoCard);

        // --- Bloco 2: Resolucao ---
        var resHdr = new Grid { Margin = new Thickness(0, 0, 0, 8) };
        txtResSec = SectionLabel();
        txtResReadout = new TextBlock
        {
            FontFamily = UiTheme.MonoFont,
            FontSize = 11.5,
            Foreground = UiTheme.B(UiTheme.TextSecondary),
            HorizontalAlignment = HorizontalAlignment.Right
        };
        resHdr.Children.Add(txtResSec);
        resHdr.Children.Add(txtResReadout);
        body.Children.Add(resHdr);

        int resIdx = Math.Max(0, Array.IndexOf(Escolha.ResolucoesValidas, inicial.Resolution));
        segRes = new AnimatedSegment(new[]
        {
            new SegmentOption("720p"), new SegmentOption("936p"), new SegmentOption("1080p"), new SegmentOption("1440p")
        }, resIdx, 42);
        segRes.Margin = new Thickness(0, 0, 0, 18);
        segRes.Changed += delegate { UpdateStateUi(false); };
        body.Children.Add(segRes);

        // --- Bloco 3: Upscaler + Qualidade Interna ---
        var row3 = new Grid { Margin = new Thickness(0, 0, 0, 18) };
        row3.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        row3.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(18) });
        row3.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var upCol = new StackPanel();
        txtUpSec = SectionLabel();
        txtUpSec.Margin = new Thickness(0, 0, 0, 8);
        int upIdx = inicial.UpscalerEngine == "fsr" ? 1 : (inicial.UpscalerEngine == "off" ? 2 : 0);
        segUpscaler = new AnimatedSegment(new[]
        {
            new SegmentOption("XeSS"), new SegmentOption("FSR 3.1"), new SegmentOption("TAAU")
        }, upIdx, 42);
        segUpscaler.Changed += delegate { UpdateStateUi(false); };
        upCol.Children.Add(txtUpSec);
        upCol.Children.Add(segUpscaler);
        Grid.SetColumn(upCol, 0);
        row3.Children.Add(upCol);

        var scaleCol = new StackPanel();
        var scaleHdr = new Grid { Margin = new Thickness(0, 0, 0, 8) };
        txtScaleSec = SectionLabel();
        txtInternalRes = new TextBlock
        {
            FontFamily = UiTheme.MonoFont,
            FontSize = 11.5,
            Foreground = UiTheme.B(UiTheme.TextSecondary),
            HorizontalAlignment = HorizontalAlignment.Right
        };
        scaleHdr.Children.Add(txtScaleSec);
        scaleHdr.Children.Add(txtInternalRes);
        ddScale = new ModernDropdown(42);
        ddScale.Changed += delegate { UpdateStateUi(false); };
        scaleCol.Children.Add(scaleHdr);
        scaleCol.Children.Add(ddScale);
        Grid.SetColumn(scaleCol, 2);
        row3.Children.Add(scaleCol);
        body.Children.Add(row3);

        // --- Bloco 4: Frame Generation (com MVFG 2x) + Controles ---
        var row4 = new Grid();
        row4.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        row4.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(18) });
        row4.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var fgCol = new StackPanel();
        txtFgSec = SectionLabel();
        txtFgSec.Margin = new Thickness(0, 0, 0, 8);
        ddFg = new ModernDropdown(42);
        ddFg.Changed += delegate { UpdateStateUi(false); };
        fgCol.Children.Add(txtFgSec);
        fgCol.Children.Add(ddFg);
        Grid.SetColumn(fgCol, 0);
        row4.Children.Add(fgCol);

        var inpCol = new StackPanel();
        txtInputSec = SectionLabel();
        txtInputSec.Margin = new Thickness(0, 0, 0, 8);
        segInput = new AnimatedSegment(new[]
        {
            new SegmentOption("Pad+KB"), new SegmentOption("Pad")
        }, inicial.SemMouse ? 1 : 0, 42);
        segInput.Changed += delegate { UpdateStateUi(false); };
        inpCol.Children.Add(txtInputSec);
        inpCol.Children.Add(segInput);
        Grid.SetColumn(inpCol, 2);
        row4.Children.Add(inpCol);
        body.Children.Add(row4);

        outer.Children.Add(body);
        Content = outer;

        // Preenche dropdowns + aplica idioma inicial
        int initScale = Math.Max(0, Array.IndexOf(Escolha.EscalasValidas, inicial.UpscalerEngine == "off" ? "quality" : inicial.UpscalerScale));
        int initFg = Math.Max(0, Array.IndexOf(FgIds, inicial.Fg));
        PopulateDropdowns(initScale, initFg);
        ApplyLanguage();
        HighlightRow(0);

        SourceInitialized += delegate { UiTheme.ApplyDarkTitleBar(this); };
        Loaded += delegate
        {
            // Animacao suave de entrada da janela
            Opacity = 0;
            BeginAnimation(OpacityProperty, new DoubleAnimation(0, 1, TimeSpan.FromMilliseconds(160))
            {
                EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
            });
        };

        PreviewKeyDown += OnWindowKeyDown;

        padTimer.Interval = TimeSpan.FromMilliseconds(33);
        padTimer.Tick += delegate { PollGamepad(); };
        padTimer.Start();

        // Verifica atualizacao silenciosamente no GitHub em segundo plano.
        GitHubUpdater.CheckAsync(delegate(ReleaseInfo info, string err)
        {
            if (info == null || !info.IsNewer) return;
            Dispatcher.BeginInvoke((Action)delegate
            {
                latestRelease = info;
                btnUpdate.GreenHighlight = true;
                btnUpdate.ButtonText = "\u2191 " + info.Tag;
            });
        });
    }

    TextBlock SectionLabel()
    {
        return new TextBlock
        {
            FontFamily = UiTheme.UiFont,
            FontSize = 11,
            FontWeight = FontWeights.SemiBold,
            Foreground = UiTheme.B(UiTheme.TextMuted)
        };
    }

    void PopulateDropdowns(int scaleIdx, int fgIdx)
    {
        ddScale.SetItems(en
            ? new[] { "Ultra Performance (33%)", "Performance (50%)", "Balanced (58%)", "Quality (67%)", "Ultra Quality (77%)", "Native AA (100%)" }
            : new[] { "Ultra Performance (33%)", "Performance (50%)", "Balanceado (58%)", "Qualidade (67%)", "Ultra Qualidade (77%)", "Nativo AA (100%)" },
            scaleIdx);

        ddFg.SetItems(en
            ? new[] {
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
            : new[] {
                "Desligado (FPS nativo)",
                "Intel XeSS-FG 2x + XeLL (recomendado)",
                "AMD FSR 3.1 FG 2x",
                "MVFG 2x (nativo da camada)",
                "MVFG 3x",
                "MVFG 4x",
                "MVFG 6x",
                "Intel XeSS-FG 3x + XeLL",
                "Intel XeSS-FG 4x + XeLL"
            },
            fgIdx);
    }

    void ApplyLanguage()
    {
        int sIdx = ddScale.Selected;
        int fIdx = ddFg.Selected;

        btnLang.ButtonText = en ? "EN / PT" : "PT / EN";
        btnAdv.ButtonText = en ? "\u2699 Advanced" : "\u2699 Avan\u00e7ado";
        if (latestRelease == null || !latestRelease.IsNewer)
            btnUpdate.ButtonText = en ? "\u21bb Update" : "\u21bb Atualizar";

        txtSub.Text = en
            ? "GTA VI Recomp \u00b7 Clean, transparent and ready to play"
            : "GTA VI Recomp \u00b7 Simples, transparente e pronto para jogar";
        txtPresetSec.Text = "CONSOLE / PRESET";
        txtCompareLink.Text = en ? "Compare all 3 presets" : "Comparar os 3 presets";
        txtResSec.Text = en ? "OUTPUT RESOLUTION" : "RESOLU\u00c7\u00c3O DE SA\u00cdDA";
        txtUpSec.Text = "UPSCALER";
        txtScaleSec.Text = en ? "RENDER QUALITY" : "QUALIDADE INTERNA";
        txtFgSec.Text = "FRAME GENERATION";
        txtInputSec.Text = en ? "CONTROLS" : "CONTROLES";
        txtHint.Text = en ? "Enter / A: Play  \u00b7  Esc: Quit" : "Enter / A: Jogar  \u00b7  Esc: Sair";
        btnPlay.ButtonText = en ? "\u25b6  PLAY" : "\u25b6  JOGAR";

        string rec = en ? "\u2605 Recommended" : "\u2605 Recomendado";
        segPreset.UpdateOptions(en
            ? new[] {
                new SegmentOption("RDNA 1 Tuned", rec, true),
                new SegmentOption("Series S Native", rec, true),
                new SegmentOption("Series X Native", "Max fidelity", false)
            }
            : new[] {
                new SegmentOption("RDNA 1 Otimizado", rec, true),
                new SegmentOption("Series S Nativo", rec, true),
                new SegmentOption("Series X Nativo", "Fidelidade m\u00e1xima", false)
            });

        segUpscaler.UpdateOptions(en
            ? new[] { new SegmentOption("Intel XeSS"), new SegmentOption("AMD FSR 3.1"), new SegmentOption("Native TAAU") }
            : new[] { new SegmentOption("Intel XeSS"), new SegmentOption("AMD FSR 3.1"), new SegmentOption("TAAU Nativo") });

        segInput.UpdateOptions(en
            ? new[] { new SegmentOption("Pad + Keyboard"), new SegmentOption("Controller Only") }
            : new[] { new SegmentOption("Controle + Teclado"), new SegmentOption("S\u00f3 Controle") });

        PopulateDropdowns(sIdx, fIdx);
        UpdateStateUi(false);
    }

    public Escolha EscolhaAtual()
    {
        int preset = segPreset.Selected + 1;
        string res = Escolha.ResolucoesValidas[segRes.Selected];
        string engine = segUpscaler.Selected == 1 ? "fsr" : (segUpscaler.Selected == 2 ? "off" : "xess");
        string scale = engine == "off" ? "default" : Escolha.EscalasValidas[ddScale.Selected];
        int fg = engine == "off" ? 0 : FgIds[ddFg.Selected];
        bool semMouse = segInput.Selected == 1;
        return new Escolha(preset, engine, scale, fg, res, semMouse, skipUntouched, oneQueue, cardTimes);
    }

    void UpdateStateUi(bool animateInfo)
    {
        bool taau = segUpscaler.Selected == 2;
        ddScale.Active = !taau;
        ddFg.Active = !taau;

        int p = segPreset.Selected;
        if (p == 0)
        {
            txtInfoTitle.Text = en ? "What RDNA 1 Tuned cuts (Series S base):" : "O que o RDNA 1 Otimizado reduz (base Series S):";
            txtInfoTag.Text = en ? "Lighter \u00b7 With cuts" : "Mais leve \u00b7 Com cortes";
            txtInfoBody.Text = en
                ? "Keeps 3 near shadow cascades (skips distant & dynamic RT shadows); lowers GI, reflections, water (no SSR), volumetrics, grass (25%), and NPC/vehicle textures to Low; disables motion blur/lens flares; trims crowds (15%), traffic (20%), and uses dynamic LOD."
                : "Mant\u00e9m 3 cascatas de sombra pr\u00f3ximas (corta distantes e RT din\u00e2micas); reduz GI, reflexos, \u00e1gua (sem SSR), volum\u00e9tricos, grama (25%) e texturas de NPCs/ve\u00edculos para Low; desativa motion blur/lens flares; reduz pedestres (15%), tr\u00e1fego (20%) e ativa LOD din\u00e2mico.";
        }
        else if (p == 1)
        {
            txtInfoTitle.Text = en ? "What Xbox Series S Native includes (ZERO cuts):" : "O que tem no Xbox Series S Nativo (ZERO cortes):";
            txtInfoTag.Text = en ? "Original look \u00b7 8 GB VRAM" : "Visual original \u00b7 8 GB VRAM";
            txtInfoBody.Text = en
                ? "100% stock Series S look: GI, lighting, shadows, water, particles, grass, crowds (100%), and traffic (100%) untouched. Uses the stock Series S streaming budget (~1.3 GB pool) \u2014 ideal for 8 GB VRAM cards with zero quality loss."
                : "100% fiel ao console Series S: GI, ilumina\u00e7\u00e3o, sombras, \u00e1gua, part\u00edculas, grama, multid\u00e3o (100%) e tr\u00e1fego (100%) intactos. Usa o or\u00e7amento nativo do Series S (pool ~1,3 GB) \u2014 ideal para placas de 8 GB sem perda visual.";
        }
        else
        {
            txtInfoTitle.Text = en ? "What Xbox Series X Native includes (ZERO cuts):" : "O que tem no Xbox Series X Nativo (ZERO cortes):";
            txtInfoTag.Text = en ? "Max fidelity \u00b7 Heavier" : "Fidelidade m\u00e1xima \u00b7 Mais pesado";
            txtInfoBody.Text = en
                ? "100% stock Series X look: higher LOD draw distances, textures, reflections, shadows, and larger streaming pool (~2.2 GB). Significantly heavier on GPU, 8 GB VRAM, and 16 GB system RAM."
                : "100% fiel ao console Series X: maior dist\u00e2ncia de detalhes (LOD), texturas, reflexos, sombras e pool de streaming (~2,2 GB). Exige bem mais GPU, VRAM (8 GB) e RAM (16 GB).";
        }

        if (animateInfo)
        {
            infoCard.BeginAnimation(OpacityProperty, new DoubleAnimation(0.55, 1.0, TimeSpan.FromMilliseconds(180)));
            infoSlide.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(4, 0, TimeSpan.FromMilliseconds(180))
            {
                EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut }
            });
        }

        string res = Escolha.ResolucoesValidas[segRes.Selected];
        string[] wh = res.Split('x');
        int w = int.Parse(wh[0]), h = int.Parse(wh[1]);
        txtResReadout.Text = w + " \u00d7 " + h;

        if (taau)
        {
            txtInternalRes.Text = "TAAU";
        }
        else
        {
            string sc = Escolha.EscalasValidas[ddScale.Selected];
            double pct = Escolha.PercentualEscala(sc);
            int iw = (int)Math.Round((w * pct) / 16.0) * 16;
            int ih = (int)Math.Round((h * pct) / 16.0) * 16;
            txtInternalRes.Text = iw + "\u00d7" + ih + " (" + Math.Round(pct * 100) + "%)";
        }

        string pName = p == 0 ? (en ? "RDNA 1 Tuned" : "RDNA 1 Otimizado") : (p == 1 ? (en ? "Series S Native" : "Series S Nativo") : (en ? "Series X Native" : "Series X Nativo"));
        string rShort = segRes.Selected == 0 ? "720p" : (segRes.Selected == 1 ? "936p" : (segRes.Selected == 2 ? "1080p" : "1440p"));
        string upShort = segUpscaler.Selected == 0 ? "XeSS" : (segUpscaler.Selected == 1 ? "FSR 3.1" : "TAAU");
        string scShort = Escolha.LabelEscala(Escolha.EscalasValidas[ddScale.Selected]).Split('-')[0].Trim();
        string fgShort = taau ? "FG Off" : EscolhaAtual().FgLabel.Split('-')[0].Trim();
        txtSummary.Text = taau
            ? (pName + " \u00b7 " + rShort + " \u00b7 " + upShort)
            : (pName + " \u00b7 " + rShort + " \u00b7 " + upShort + " " + scShort + " \u00b7 " + fgShort);
    }

    void OnUpdateClicked()
    {
        btnUpdate.ButtonText = en ? "Checking..." : "Verificando...";
        btnUpdate.IsEnabled = false;
        GitHubUpdater.CheckAsync(delegate(ReleaseInfo info, string err)
        {
            Dispatcher.BeginInvoke((Action)delegate
            {
                btnUpdate.IsEnabled = true;
                if (err != null || info == null)
                {
                    btnUpdate.ButtonText = en ? "\u21bb Update" : "\u21bb Atualizar";
                    var r = MessageBox.Show(this,
                        (en ? "Could not check GitHub right now:\n" : "N\u00e3o foi poss\u00edvel consultar o GitHub agora:\n") +
                        (err ?? "") +
                        (en ? "\n\nOpen the GitHub Releases page in your browser?" : "\n\nDeseja abrir a p\u00e1gina de Releases no navegador?"),
                        "Larp-Navi", MessageBoxButton.YesNo, MessageBoxImage.Information);
                    if (r == MessageBoxResult.Yes)
                    {
                        try { Process.Start("https://github.com/" + LarpCore.RepoOwner + "/" + LarpCore.RepoName + "/releases/latest"); } catch { }
                    }
                    return;
                }

                latestRelease = info;
                if (!info.IsNewer)
                {
                    btnUpdate.GreenHighlight = false;
                    btnUpdate.ButtonText = en ? "\u21bb Update" : "\u21bb Atualizar";
                    MessageBox.Show(this,
                        en
                            ? ("You are up to date! (" + LarpCore.AppVersion + ", latest on GitHub: " + info.Tag + ")")
                            : ("Voc\u00ea j\u00e1 est\u00e1 na vers\u00e3o mais recente! (" + LarpCore.AppVersion + ", \u00faltima no GitHub: " + info.Tag + ")"),
                        "Larp-Navi", MessageBoxButton.OK, MessageBoxImage.Information);
                    return;
                }

                btnUpdate.GreenHighlight = true;
                btnUpdate.ButtonText = "\u2191 " + info.Tag;
                string msg = en
                    ? ("New version " + info.Tag + " is available (current: " + LarpCore.AppVersion + ").\n\n" +
                       "Your saves, game-dir.txt, user.ps1, settings and shader cache will be preserved.\n\nDownload and install now?")
                    : ("Nova vers\u00e3o " + info.Tag + " dispon\u00edvel (atual: " + LarpCore.AppVersion + ").\n\n" +
                       "Seus saves, game-dir.txt, user.ps1, configura\u00e7\u00f5es e cache de shaders ser\u00e3o preservados.\n\nBaixar e atualizar agora?");
                if (MessageBox.Show(this, msg, "Larp-Navi Update", MessageBoxButton.YesNo, MessageBoxImage.Question) == MessageBoxResult.Yes)
                {
                    if (GitHubUpdater.DownloadAndApply(UiTheme.Win32Owner(this), root, info, en))
                    {
                        Atualizando = true;
                        Close();
                    }
                }
            });
        });
    }

    void OpenCompare()
    {
        var w = new CompareWindow(en) { Owner = this };
        w.ShowDialog();
    }

    void OpenAdvanced()
    {
        var w = new AdvancedWindow(root, en, skipUntouched, oneQueue, cardTimes) { Owner = this };
        if (w.ShowDialog() == true)
        {
            skipUntouched = w.SkipUntouched;
            oneQueue = w.OneQueue;
            cardTimes = w.CardTimes;
            if (w.ResetDefaults)
            {
                segPreset.Selected = 1;
                segRes.Selected = 2;
                segUpscaler.Selected = 0;
                ddScale.Selected = 3;
                ddFg.Selected = 1;
                segInput.Selected = 0;
                skipUntouched = true;
                oneQueue = false;
                cardTimes = false;
            }
            UpdateStateUi(true);
        }
    }

    void ConfirmPlay()
    {
        padTimer.Stop();
        Resultado = EscolhaAtual();
        Close();
    }

    void HighlightRow(int idx)
    {
        activeRow = idx;
        segPreset.RowFocused = idx == 0;
        segRes.RowFocused = idx == 1;
        segUpscaler.RowFocused = idx == 2;
        ddScale.RowFocused = idx == 3;
        ddFg.RowFocused = idx == 4;
        segInput.RowFocused = idx == 5;
    }

    void MoveRow(int delta)
    {
        bool taau = segUpscaler.Selected == 2;
        int next = activeRow;
        for (int tries = 0; tries < 6; tries++)
        {
            next = (next + delta + 6) % 6;
            if (taau && (next == 3 || next == 4)) continue;
            HighlightRow(next);
            return;
        }
    }

    void MoveOption(int delta)
    {
        switch (activeRow)
        {
            case 0: segPreset.Move(delta); break;
            case 1: segRes.Move(delta); break;
            case 2: segUpscaler.Move(delta); break;
            case 3: ddScale.Move(delta); break;
            case 4: ddFg.Move(delta); break;
            case 5: segInput.Move(delta); break;
        }
    }

    void OnWindowKeyDown(object sender, KeyEventArgs e)
    {
        switch (e.Key)
        {
            case Key.Escape: e.Handled = true; Close(); break;
            case Key.Enter: e.Handled = true; ConfirmPlay(); break;
            case Key.Up: e.Handled = true; MoveRow(-1); break;
            case Key.Down: e.Handled = true; MoveRow(1); break;
            case Key.Left: e.Handled = true; MoveOption(-1); break;
            case Key.Right: e.Handled = true; MoveOption(1); break;
        }
    }

    void PollGamepad()
    {
        if (!controle.Disponivel) { padTimer.Stop(); return; }
        int b = controle.Ler();
        if (b == 0 || !IsActive) return;
        if ((b & (ControleXInput.Back | ControleXInput.B)) != 0) { Close(); return; }
        if ((b & (ControleXInput.A | ControleXInput.Start)) != 0) { ConfirmPlay(); return; }
        if ((b & ControleXInput.Cima) != 0) MoveRow(-1);
        else if ((b & ControleXInput.Baixo) != 0) MoveRow(1);
        else if ((b & ControleXInput.Esquerda) != 0) MoveOption(-1);
        else if ((b & ControleXInput.Direita) != 0) MoveOption(1);
    }
}

sealed class CompareWindow : Window
{
    public CompareWindow(bool en)
    {
        Title = en ? "Preset Comparison" : "Compara\u00e7\u00e3o dos Presets";
        Width = 740; Height = 370;
        ResizeMode = ResizeMode.NoResize;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        Background = UiTheme.B(UiTheme.BgWindow);
        FontFamily = UiTheme.UiFont;
        SourceInitialized += delegate { UiTheme.ApplyDarkTitleBar(this); };

        var root = new DockPanel { Margin = new Thickness(20) };
        var ok = new ModernButton(en ? "Got it" : "Entendi", true, 36, 22);
        ok.HorizontalAlignment = HorizontalAlignment.Right;
        ok.Margin = new Thickness(0, 14, 0, 0);
        ok.Clicked += delegate { Close(); };
        DockPanel.SetDock(ok, Dock.Bottom);
        root.Children.Add(ok);

        var grid = new Grid();
        for (int i = 0; i < 3; i++) grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        string[][] cols = en
            ? new[] {
                new[] { "RDNA 1 Tuned \u2605", "Recommended · Lighter",
                    "\u2022 Base: Series S + settings.rdna1.ini\n\n\u2022 Shadows: 3 near cascades kept; distant & dynamic RT off\n\n\u2022 Effects: GI, reflections, water (no SSR), volumetrics Low\n\n\u2022 World: grass 25%, crowds 15%, traffic 20%, dynamic LOD" },
                new[] { "Series S Native \u2605", "Recommended · 8 GB VRAM",
                    "\u2022 Base: stock Xbox Series S (clean settings.ini)\n\n\u2022 Zero visual cuts: full shadows, GI, water & reflections\n\n\u2022 Crowds & traffic: 100% original console density\n\n\u2022 Streaming pool (~1.3 GB): fits 8 GB VRAM cleanly" },
                new[] { "Series X Native", "Max fidelity · Heavier",
                    "\u2022 Base: stock Xbox Series X (clean settings.ini)\n\n\u2022 Highest draw distance (LOD), textures & reflections\n\n\u2022 Crowds & traffic: 100% original console density\n\n\u2022 Larger pool (~2.2 GB): heavier on 8 GB VRAM & 16 GB RAM" }
            }
            : new[] {
                new[] { "RDNA 1 Otimizado \u2605", "Recomendado · Mais leve",
                    "\u2022 Base: Series S + settings.rdna1.ini\n\n\u2022 Sombras: mant\u00e9m 3 cascatas pr\u00f3ximas; corta distantes e RT\n\n\u2022 Efeitos: GI, reflexos, \u00e1gua (sem SSR) e volum\u00e9tricos Low\n\n\u2022 Mundo: grama 25%, NPCs 15%, tr\u00e1fego 20%, LOD din\u00e2mico" },
                new[] { "Series S Nativo \u2605", "Recomendado · 8 GB VRAM",
                    "\u2022 Base: Xbox Series S original (settings.ini limpo)\n\n\u2022 Zero cortes: sombras, GI, \u00e1gua e reflexos intactos\n\n\u2022 Multid\u00e3o e tr\u00e1fego: 100% originais do jogo\n\n\u2022 Pool de streaming (~1,3 GB): ideal para 8 GB de VRAM" },
                new[] { "Series X Nativo", "Fidelidade m\u00e1xima · Pesado",
                    "\u2022 Base: Xbox Series X original (settings.ini limpo)\n\n\u2022 Maior dist\u00e2ncia de detalhes (LOD), texturas e reflexos\n\n\u2022 Multid\u00e3o e tr\u00e1fego: 100% originais do jogo\n\n\u2022 Pool maior (~2,2 GB): mais pesado em 8 GB VRAM e 16 GB RAM" }
            };

        for (int i = 0; i < 3; i++)
        {
            bool rec = i < 2;
            var card = new Border
            {
                CornerRadius = new CornerRadius(12),
                Background = UiTheme.B(UiTheme.BgCard),
                BorderBrush = UiTheme.B(rec ? UiTheme.AccentBorder : UiTheme.BorderSubtle),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(14),
                Margin = new Thickness(i == 0 ? 0 : 6, 0, i == 2 ? 0 : 6, 0)
            };
            var sp = new StackPanel();
            sp.Children.Add(new TextBlock { Text = cols[i][0], FontSize = 13.5, FontWeight = FontWeights.SemiBold, Foreground = UiTheme.B(rec ? UiTheme.AccentLight : UiTheme.TextPrimary) });
            sp.Children.Add(new TextBlock { Text = cols[i][1], FontSize = 11, Foreground = UiTheme.B(UiTheme.TextMuted), Margin = new Thickness(0, 2, 0, 10) });
            sp.Children.Add(new TextBlock { Text = cols[i][2], FontSize = 11.8, Foreground = UiTheme.B(UiTheme.TextSecondary), TextWrapping = TextWrapping.Wrap, LineHeight = 16.5 });
            card.Child = sp;
            Grid.SetColumn(card, i);
            grid.Children.Add(card);
        }
        root.Children.Add(grid);
        Content = root;
    }
}

sealed class AdvancedWindow : Window
{
    readonly string userPs1Path;
    readonly CheckBox chkUntouched, chkOneQueue, chkCardTimes;
    readonly TextBox txtUserPs1;

    public bool SkipUntouched { get { return chkUntouched.IsChecked == true; } }
    public bool OneQueue { get { return chkOneQueue.IsChecked == true; } }
    public bool CardTimes { get { return chkCardTimes.IsChecked == true; } }
    public bool ResetDefaults { get; private set; }

    public AdvancedWindow(string rootDir, bool en, bool skipUntouched, bool oneQueue, bool cardTimes)
    {
        userPs1Path = Path.Combine(rootDir, "user.ps1");
        Title = en ? "Advanced Options & Diagnostics" : "Op\u00e7\u00f5es Avan\u00e7adas & Diagn\u00f3stico";
        Width = 560; Height = 452;
        ResizeMode = ResizeMode.NoResize;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        Background = UiTheme.B(UiTheme.BgWindow);
        FontFamily = UiTheme.UiFont;
        SourceInitialized += delegate { UiTheme.ApplyDarkTitleBar(this); };

        var sp = new StackPanel { Margin = new Thickness(22, 18, 22, 18) };
        sp.Children.Add(new TextBlock { Text = en ? "V17 ENGINE FLAGS" : "FLAGS DA ENGINE V17", FontSize = 11, FontWeight = FontWeights.SemiBold, Foreground = UiTheme.B(UiTheme.TextMuted), Margin = new Thickness(0, 0, 0, 8) });

        chkUntouched = MakeCheck(en ? "Skip untouched command lists (LARP_OPT_SKIP_UNTOUCHED_LISTS=1)" : "Pular listas intocadas (LARP_OPT_SKIP_UNTOUCHED_LISTS=1)", skipUntouched);
        chkOneQueue = MakeCheck(en ? "Single GPU queue mode (LARP_ONE_QUEUE=1, diagnostic)" : "Modo fila \u00fanica na GPU (LARP_ONE_QUEUE=1, diagn\u00f3stico)", oneQueue);
        chkCardTimes = MakeCheck(en ? "GPU timing profiler in play.log (LARP_CARD_TIMES=1)" : "Perfilador de tempos da GPU no play.log (LARP_CARD_TIMES=1)", cardTimes);
        sp.Children.Add(chkUntouched);
        sp.Children.Add(chkOneQueue);
        sp.Children.Add(chkCardTimes);

        sp.Children.Add(new TextBlock { Text = "USER.PS1", FontSize = 11, FontWeight = FontWeights.SemiBold, Foreground = UiTheme.B(UiTheme.TextMuted), Margin = new Thickness(0, 14, 0, 6) });
        txtUserPs1 = new TextBox
        {
            Height = 116,
            AcceptsReturn = true,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            FontFamily = UiTheme.MonoFont,
            FontSize = 12,
            Background = UiTheme.B(UiTheme.BgTrack),
            Foreground = UiTheme.B(UiTheme.TextPrimary),
            BorderBrush = UiTheme.B(UiTheme.BorderSubtle),
            CaretBrush = UiTheme.B(UiTheme.Accent),
            Padding = new Thickness(8)
        };
        try { txtUserPs1.Text = File.Exists(userPs1Path) ? File.ReadAllText(userPs1Path, Encoding.UTF8) : "# Suas variaveis LARP_ extras (vazio = padroes)."; }
        catch { txtUserPs1.Text = "# Suas variaveis LARP_ extras (vazio = padroes)."; }
        sp.Children.Add(txtUserPs1);

        var tools = new Grid { Margin = new Thickness(0, 14, 0, 16) };
        for (int i = 0; i < 3; i++) tools.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var bFolder = new ModernButton(en ? "Game Folder" : "Pasta do Jogo", false, 34, 10) { Margin = new Thickness(0, 0, 6, 0) };
        bFolder.Clicked += delegate { LarpCore.EscolherPastaDoJogo(rootDir, en); };
        var bLog = new ModernButton(en ? "Open play.log" : "Abrir play.log", false, 34, 10) { Margin = new Thickness(3, 0, 3, 0) };
        bLog.Clicked += delegate
        {
            string log = Path.Combine(rootDir, "logs", "play.log");
            if (File.Exists(log)) { try { Process.Start(log); } catch { } }
            else MessageBox.Show(this, en ? "No play.log yet." : "Ainda n\u00e3o existe play.log.", "Larp-Navi", MessageBoxButton.OK, MessageBoxImage.Information);
        };
        var bReset = new ModernButton(en ? "Reset Defaults" : "Restaurar Padr\u00e3o", false, 34, 10) { Margin = new Thickness(6, 0, 0, 0) };
        bReset.Clicked += delegate
        {
            ResetDefaults = true;
            chkUntouched.IsChecked = true;
            chkOneQueue.IsChecked = false;
            chkCardTimes.IsChecked = false;
            txtUserPs1.Text = "# Suas variaveis LARP_ extras (vazio = padroes).";
        };
        Grid.SetColumn(bFolder, 0); Grid.SetColumn(bLog, 1); Grid.SetColumn(bReset, 2);
        tools.Children.Add(bFolder); tools.Children.Add(bLog); tools.Children.Add(bReset);
        sp.Children.Add(tools);

        var actions = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right };
        var bCancel = new ModernButton(en ? "Cancel" : "Cancelar", false, 36, 18) { Margin = new Thickness(0, 0, 8, 0) };
        bCancel.Clicked += delegate { DialogResult = false; Close(); };
        var bSave = new ModernButton(en ? "Save" : "Salvar", true, 36, 22);
        bSave.Clicked += delegate
        {
            try { File.WriteAllText(userPs1Path, txtUserPs1.Text, new UTF8Encoding(false)); } catch { }
            DialogResult = true;
            Close();
        };
        actions.Children.Add(bCancel);
        actions.Children.Add(bSave);
        sp.Children.Add(actions);

        Content = sp;
    }

    CheckBox MakeCheck(string text, bool isChecked)
    {
        return new CheckBox
        {
            Content = text,
            IsChecked = isChecked,
            Foreground = UiTheme.B(UiTheme.TextPrimary),
            FontSize = 12.2,
            Margin = new Thickness(0, 3, 0, 4)
        };
    }
}
