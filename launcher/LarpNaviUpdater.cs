// LarpNaviUpdater.cs - verificador e atualizador seguro via GitHub Releases (kazin1898/Larp-Navi).
// Nunca toca em data\7952987A\saves, game-dir.txt, user.ps1, Larp-Navi Seletor.ini, cache\ ou logs\.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

sealed class ReleaseInfo
{
    public string Tag;
    public string HtmlUrl;
    public string AssetName;
    public string DownloadUrl;
    public string ExpectedSha256;
    public bool IsNewer;
}

static class GitHubUpdater
{
    const string LatestApiUrl = "https://api.github.com/repos/" + LarpCore.RepoOwner + "/" + LarpCore.RepoName + "/releases/latest";
    const string ReleasesPageUrl = "https://github.com/" + LarpCore.RepoOwner + "/" + LarpCore.RepoName + "/releases/latest";

    static void EnableTls12()
    {
        try
        {
            // TLS 1.2 (3072) + TLS 1.3 (12288) when supported on Windows 11.
            ServicePointManager.SecurityProtocol = (SecurityProtocolType)3072;
        }
        catch { }
    }

    public static int CompareVersions(string a, string b)
    {
        int[] pa = ParseVersionParts(a);
        int[] pb = ParseVersionParts(b);
        int n = Math.Max(pa.Length, pb.Length);
        for (int i = 0; i < n; i++)
        {
            int va = i < pa.Length ? pa[i] : 0;
            int vb = i < pb.Length ? pb[i] : 0;
            if (va != vb) return va.CompareTo(vb);
        }
        return 0;
    }

    static int[] ParseVersionParts(string tag)
    {
        if (string.IsNullOrEmpty(tag)) return new[] { 0 };
        string t = tag.Trim();
        if (t.StartsWith("v", StringComparison.OrdinalIgnoreCase)) t = t.Substring(1);
        int dash = t.IndexOf('-');
        if (dash >= 0) t = t.Substring(0, dash);
        string[] segs = t.Split('.');
        int[] nums = new int[segs.Length];
        for (int i = 0; i < segs.Length; i++)
        {
            int v;
            nums[i] = int.TryParse(segs[i], out v) ? v : 0;
        }
        return nums;
    }

    // Extrai campos do JSON da GitHub API sem depender de bibliotecas externas.
    public static ReleaseInfo ParseReleaseJson(string json, string currentVersion)
    {
        var info = new ReleaseInfo();
        info.Tag = JsonString(json, "tag_name");
        info.HtmlUrl = JsonString(json, "html_url");
        if (string.IsNullOrEmpty(info.HtmlUrl)) info.HtmlUrl = ReleasesPageUrl;

        // Procura asset .zip (preferindo Larp-Navi-*-RDNA1.zip).
        MatchCollection urls = Regex.Matches(json, "\"browser_download_url\"\\s*:\\s*\"([^\"]+)\"");
        string firstZip = null;
        foreach (Match m in urls)
        {
            string url = UnescapeJson(m.Groups[1].Value);
            if (!url.EndsWith(".zip", StringComparison.OrdinalIgnoreCase)) continue;
            if (firstZip == null) firstZip = url;
            if (url.IndexOf("RDNA1", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                info.DownloadUrl = url;
                break;
            }
        }
        if (info.DownloadUrl == null) info.DownloadUrl = firstZip;
        if (info.DownloadUrl != null)
        {
            int slash = info.DownloadUrl.LastIndexOf('/');
            info.AssetName = slash >= 0 ? info.DownloadUrl.Substring(slash + 1) : "Larp-Navi-update.zip";
        }

        // Procura SHA-256 de 64 caracteres hexadecimais nas notas do release (se presente).
        Match sha = Regex.Match(json, "SHA-?256[^0-9a-fA-F]{1,40}([0-9a-fA-F]{64})", RegexOptions.IgnoreCase);
        if (sha.Success) info.ExpectedSha256 = sha.Groups[1].Value.ToLowerInvariant();

        info.IsNewer = !string.IsNullOrEmpty(info.Tag) && CompareVersions(info.Tag, currentVersion) > 0;
        return info;
    }

    static string JsonString(string json, string key)
    {
        Match m = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");
        return m.Success ? UnescapeJson(m.Groups[1].Value) : "";
    }

    static string UnescapeJson(string s)
    {
        return s.Replace("\\/", "/").Replace("\\\"", "\"").Replace("\\\\", "\\");
    }

    public static ReleaseInfo CheckLatestSync()
    {
        EnableTls12();
        using (var wc = new WebClient())
        {
            wc.Encoding = Encoding.UTF8;
            wc.Headers[HttpRequestHeader.UserAgent] = "Larp-Navi-Launcher/" + LarpCore.AppVersion;
            wc.Headers[HttpRequestHeader.Accept] = "application/vnd.github+json";
            string json = wc.DownloadString(LatestApiUrl);
            return ParseReleaseJson(json, LarpCore.AppVersion);
        }
    }

    public static void CheckAsync(Action<ReleaseInfo, string> callback)
    {
        ThreadPool.QueueUserWorkItem(delegate
        {
            try
            {
                ReleaseInfo info = CheckLatestSync();
                callback(info, null);
            }
            catch (Exception ex)
            {
                callback(null, ex.Message);
            }
        });
    }

    public static bool DownloadAndApply(IWin32Window owner, string root, ReleaseInfo info, bool en)
    {
        if (info == null || string.IsNullOrEmpty(info.DownloadUrl))
        {
            try { Process.Start(info != null && !string.IsNullOrEmpty(info.HtmlUrl) ? info.HtmlUrl : ReleasesPageUrl); } catch { }
            return false;
        }

        string tempDir = Path.Combine(Path.GetTempPath(), "larp-navi-update-" + Guid.NewGuid().ToString("N").Substring(0, 8));
        Directory.CreateDirectory(tempDir);
        string zipPath = Path.Combine(tempDir, string.IsNullOrEmpty(info.AssetName) ? "update.zip" : info.AssetName);

        using (var dlg = new UpdateProgressForm(info, zipPath, en))
        {
            if (dlg.ShowDialog(owner) != DialogResult.OK)
            {
                try { Directory.Delete(tempDir, true); } catch { }
                return false;
            }
        }

        // Validacao basica do ZIP (assinatura PK\x03\x04) + SHA-256 opcional.
        try
        {
            byte[] header = new byte[4];
            using (var fs = File.OpenRead(zipPath))
            {
                if (fs.Read(header, 0, 4) != 4 || header[0] != 0x50 || header[1] != 0x4B || header[2] != 0x03 || header[3] != 0x04)
                    throw new InvalidDataException("ZIP header mismatch");
            }
            if (!string.IsNullOrEmpty(info.ExpectedSha256))
            {
                string got = FileSha256(zipPath);
                if (!string.Equals(got, info.ExpectedSha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("SHA-256 mismatch (" + got + " != " + info.ExpectedSha256 + ")");
            }
        }
        catch (Exception ex)
        {
            try { Directory.Delete(tempDir, true); } catch { }
            MessageBox.Show(owner,
                (en ? "Update verification failed:\n\n" : "Falha ao verificar o download da atualiza\u00e7\u00e3o:\n\n") + ex.Message,
                "Larp-Navi", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return false;
        }

        // Script PowerShell seguro que espera o launcher fechar, extrai o ZIP e NUNCA toca em saves/configs/cache.
        string psPath = Path.Combine(tempDir, "apply-update.ps1");
        string extractDir = Path.Combine(tempDir, "extract");
        int pid = Process.GetCurrentProcess().Id;
        string selfExe = Path.Combine(root, "Larp-Navi Seletor.exe");

        string script =
            "$ErrorActionPreference = 'Stop'\r\n" +
            "$pidToWait = " + pid + "\r\n" +
            "$zipPath = '" + zipPath.Replace("'", "''") + "'\r\n" +
            "$extractDir = '" + extractDir.Replace("'", "''") + "'\r\n" +
            "$targetDir = '" + root.Replace("'", "''") + "'\r\n" +
            "$tempDir = '" + tempDir.Replace("'", "''") + "'\r\n" +
            "$relaunch = '" + selfExe.Replace("'", "''") + "'\r\n" +
            "try { Wait-Process -Id $pidToWait -Timeout 15 -ErrorAction SilentlyContinue } catch {}\r\n" +
            "Start-Sleep -Milliseconds 400\r\n" +
            "Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force\r\n" +
            "$src = $extractDir\r\n" +
            "$topDirs = @(Get-ChildItem -LiteralPath $extractDir -Directory)\r\n" +
            "$topFiles = @(Get-ChildItem -LiteralPath $extractDir -File)\r\n" +
            "if ($topFiles.Count -eq 0 -and $topDirs.Count -eq 1) { $src = $topDirs[0].FullName }\r\n" +
            "$skipExact = @('game-dir.txt','user.ps1','user.env','Larp-Navi Seletor.ini','options.ini','controls.ini','data\\7952987A\\controls.ini','bin\\controls.ini')\r\n" +
            "$seedOnly = @('data\\7952987A\\settings.ini','data\\7952987A\\settings.mode','data\\7952987A\\settings.rdna1.ini')\r\n" +
            "Get-ChildItem -LiteralPath $src -Recurse -File | ForEach-Object {\r\n" +
            "    $rel = $_.FullName.Substring($src.Length).TrimStart('\\','/')\r\n" +
            "    $relLower = $rel.ToLowerInvariant()\r\n" +
            "    if ($relLower.StartsWith('data\\7952987a\\saves\\') -or $relLower -eq 'data\\7952987a\\saves') { return }\r\n" +
            "    if ($relLower.StartsWith('cache\\') -or $relLower.StartsWith('logs\\')) { return }\r\n" +
            "    if ($skipExact -contains $rel) { return }\r\n" +
            "    $dst = Join-Path $targetDir $rel\r\n" +
            "    if (($seedOnly -contains $rel) -and (Test-Path -LiteralPath $dst)) { return }\r\n" +
            "    $parent = Split-Path -Parent $dst\r\n" +
            "    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }\r\n" +
            "    Copy-Item -LiteralPath $_.FullName -Destination $dst -Force\r\n" +
            "}\r\n" +
            "if (Test-Path -LiteralPath $relaunch) { Start-Process -FilePath $relaunch }\r\n" +
            "try { Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}\r\n";

        File.WriteAllText(psPath, script, new UTF8Encoding(false));

        string ps = Path.Combine(Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe");
        if (!File.Exists(ps)) ps = "powershell.exe";
        var psi = new ProcessStartInfo(ps, "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File " + LarpCore.Quote(psPath));
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        Process.Start(psi);
        return true;
    }

    static string FileSha256(string path)
    {
        using (var sha = SHA256.Create())
        using (var fs = File.OpenRead(path))
        {
            byte[] hash = sha.ComputeHash(fs);
            var sb = new StringBuilder(64);
            for (int i = 0; i < hash.Length; i++) sb.Append(hash[i].ToString("x2"));
            return sb.ToString();
        }
    }
}

sealed class UpdateProgressForm : Form
{
    readonly ReleaseInfo info;
    readonly string destPath;
    readonly bool en;
    readonly Label statusLabel;
    readonly Panel barBg, barFill;
    readonly Button cancelBtn;
    WebClient client;
    int pct;

    [DllImport("dwmapi.dll")]
    static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

    public UpdateProgressForm(ReleaseInfo info, string destPath, bool en)
    {
        this.info = info;
        this.destPath = destPath;
        this.en = en;

        Text = en ? "Updating Larp-Navi" : "Atualizando Larp-Navi";
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        MinimizeBox = false;
        StartPosition = FormStartPosition.CenterParent;
        BackColor = Color.FromArgb(18, 20, 26);
        ForeColor = Color.FromArgb(242, 243, 246);
        ClientSize = new Size(440, 152);

        statusLabel = new Label();
        statusLabel.Text = (en ? "Downloading " : "Baixando ") + info.Tag + "...";
        statusLabel.Font = new Font("Segoe UI Semibold", 10f);
        statusLabel.ForeColor = ForeColor;
        statusLabel.SetBounds(22, 22, 396, 26);
        Controls.Add(statusLabel);

        barBg = new Panel();
        barBg.BackColor = Color.FromArgb(38, 42, 53);
        barBg.SetBounds(22, 60, 396, 12);
        Controls.Add(barBg);

        barFill = new Panel();
        barFill.BackColor = Color.FromArgb(236, 64, 122);
        barFill.SetBounds(0, 0, 0, 12);
        barBg.Controls.Add(barFill);

        cancelBtn = new Button();
        cancelBtn.Text = en ? "Cancel" : "Cancelar";
        cancelBtn.FlatStyle = FlatStyle.Flat;
        cancelBtn.BackColor = Color.FromArgb(38, 42, 53);
        cancelBtn.ForeColor = ForeColor;
        cancelBtn.FlatAppearance.BorderColor = Color.FromArgb(62, 68, 84);
        cancelBtn.SetBounds(326, 98, 92, 32);
        cancelBtn.Click += delegate
        {
            if (client != null) client.CancelAsync();
            DialogResult = DialogResult.Cancel;
        };
        Controls.Add(cancelBtn);
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        int on = 1;
        try { if (DwmSetWindowAttribute(Handle, 20, ref on, 4) != 0) DwmSetWindowAttribute(Handle, 19, ref on, 4); } catch { }
    }

    protected override void OnShown(EventArgs e)
    {
        base.OnShown(e);
        try { ServicePointManager.SecurityProtocol = (SecurityProtocolType)3072; } catch { }
        client = new WebClient();
        client.Headers[HttpRequestHeader.UserAgent] = "Larp-Navi-Launcher/" + LarpCore.AppVersion;
        client.DownloadProgressChanged += delegate(object s, DownloadProgressChangedEventArgs ev)
        {
            pct = ev.ProgressPercentage;
            barFill.Width = (int)Math.Round(barBg.Width * (pct / 100.0));
            double mbGot = ev.BytesReceived / (1024.0 * 1024.0);
            double mbTot = ev.TotalBytesToReceive / (1024.0 * 1024.0);
            statusLabel.Text = mbTot > 0
                ? string.Format("{0} {1} — {2:0.0} / {3:0.0} MB ({4}%)", en ? "Downloading" : "Baixando", info.Tag, mbGot, mbTot, pct)
                : string.Format("{0} {1} — {2:0.0} MB", en ? "Downloading" : "Baixando", info.Tag, mbGot);
        };
        client.DownloadFileCompleted += delegate(object s, System.ComponentModel.AsyncCompletedEventArgs ev)
        {
            if (ev.Cancelled) return;
            if (ev.Error != null)
            {
                MessageBox.Show(this,
                    (en ? "Download failed:\n\n" : "Falha no download:\n\n") + ev.Error.Message,
                    "Larp-Navi", MessageBoxButtons.OK, MessageBoxIcon.Error);
                DialogResult = DialogResult.Cancel;
                return;
            }
            DialogResult = DialogResult.OK;
        };
        client.DownloadFileAsync(new Uri(info.DownloadUrl), destPath);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing && client != null) { client.Dispose(); client = null; }
        base.Dispose(disposing);
    }
}
