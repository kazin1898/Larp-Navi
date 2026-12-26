// Larp-Navi.exe - launcher de um clique (para a Steam) do pacote Larp-Navi v17.
// Usa Series S Nativo + AMD FSR 3.1 Native AA + Intel XeSS-FG 2x (1080p) com otimizacoes v17.
using System;
using System.IO;
using System.Reflection;

[assembly: AssemblyTitle("Larp-Navi")]
[assembly: AssemblyProduct("Larp-Navi")]
[assembly: AssemblyDescription("GTA VI Larp-Navi v17.4: launcher rapido (usa sua ultima escolha do Seletor)")]
[assembly: AssemblyVersion("17.4.0.0")]
[assembly: AssemblyFileVersion("17.4.0.0")]

static class LarpNavi
{
    static string EnvHeader(Escolha e)
    {
        return "# Gerado automaticamente pelo Larp-Navi.exe (Larp-Navi RDNA1 " + LarpCore.AppVersion + ": " + e.Codigo + ")";
    }

    [STAThread]
    static int Main(string[] args)
    {
        bool semMouse = LarpCore.TirarSemMouse(ref args);
        string root = LarpCore.PastaDoExe();
        string ultimaPath = Path.Combine(root, LarpCore.ArquivoUltima);

        if (args.Length >= 2 && args[0] == "--dry-run")
        {
            try
            {
                bool dryEn;
                Escolha escolha = LarpCore.LerUltima(ultimaPath, out dryEn);
                if (semMouse)
                {
                    escolha = new Escolha(escolha.Preset, escolha.UpscalerEngine, escolha.UpscalerScale,
                        escolha.Fg, escolha.Resolution, true, escolha.SkipUntouchedLists, escolha.OneQueue, escolha.CardTimes);
                }
                LarpCore.WriteEnv(Path.GetFullPath(args[1]), LarpCore.EnvLines(escolha, EnvHeader(escolha)));
                if (args.Length >= 3) LarpCore.ApplySettings(Path.GetFullPath(args[2]), escolha);
                return 0;
            }
            catch (Exception e)
            {
                Console.Error.WriteLine("dry-run: " + e.Message);
                return 2;
            }
        }

        // Na primeira execucao (sem game-dir.txt ou sem escolha salva), abre o Seletor primeiro
        // para o jogador revisar preset, resolucao, upscaler e FG antes de compilar shaders.
        string gameDirFile = Path.Combine(root, "game-dir.txt");
        string seletorExe = Path.Combine(root, "Larp-Navi Seletor.exe");
        if ((!File.Exists(gameDirFile) || !File.Exists(ultimaPath)) && File.Exists(seletorExe))
        {
            var psi = new System.Diagnostics.ProcessStartInfo(seletorExe);
            psi.WorkingDirectory = root;
            if (semMouse || args.Length > 0)
            {
                var argList = new System.Text.StringBuilder();
                if (semMouse) argList.Append(LarpCore.ArgSemMouse);
                foreach (string a in args)
                {
                    if (argList.Length > 0) argList.Append(' ');
                    argList.Append(LarpCore.Quote(a));
                }
                psi.Arguments = argList.ToString();
            }
            System.Diagnostics.Process.Start(psi);
            return 0;
        }

        bool en;
        Escolha escolhaFinal = LarpCore.LerUltima(ultimaPath, out en);
        if (semMouse)
        {
            escolhaFinal = new Escolha(escolhaFinal.Preset, escolhaFinal.UpscalerEngine, escolhaFinal.UpscalerScale,
                escolhaFinal.Fg, escolhaFinal.Resolution, true, escolhaFinal.SkipUntouchedLists, escolhaFinal.OneQueue, escolhaFinal.CardTimes);
        }
        if (!LarpCore.GarantirPastaDoJogo(root, en)) return 0;
        return LarpCore.Jogar(root, "Larp-Navi.exe", "larp-navi-launcher.log", EnvHeader(escolhaFinal), escolhaFinal, args, en);
    }
}
