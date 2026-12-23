// Larp-Navi.exe - launcher de um clique (para a Steam) do pacote Larp-Navi v17.
// Usa Series S Nativo + AMD FSR 3.1 Native AA + Intel XeSS-FG 2x (1080p) com otimizacoes v17.
using System;
using System.IO;
using System.Reflection;

[assembly: AssemblyTitle("Larp-Navi")]
[assembly: AssemblyProduct("Larp-Navi")]
[assembly: AssemblyDescription("GTA VI Larp-Navi v17: Series S nativo + FSR 3.1 Native AA + XeSS-FG 2x")]
[assembly: AssemblyVersion("17.0.0.0")]
[assembly: AssemblyFileVersion("17.0.0.0")]

static class LarpNavi
{
    const string EnvHeader = "# Gerado automaticamente pelo Larp-Navi.exe (Larp-Navi RDNA1 v17: Series S / FSR 3.1 Native AA / XeSS-FG 2x)";

    [STAThread]
    static int Main(string[] args)
    {
        bool semMouse = LarpCore.TirarSemMouse(ref args);
        var escolha = Escolha.FromLegacy(2, 8, 1, semMouse);

        if (args.Length >= 2 && args[0] == "--dry-run")
        {
            try
            {
                LarpCore.WriteEnv(Path.GetFullPath(args[1]), LarpCore.EnvLines(escolha, EnvHeader));
                if (args.Length >= 3) LarpCore.ApplySettings(Path.GetFullPath(args[2]), escolha.PresetMode);
                return 0;
            }
            catch (Exception e)
            {
                Console.Error.WriteLine("dry-run: " + e.Message);
                return 2;
            }
        }

        string root = LarpCore.PastaDoExe();
        bool en = LarpCore.IdiomaPadraoIngles();
        if (!LarpCore.GarantirPastaDoJogo(root, en)) return 0;
        return LarpCore.Jogar(root, "Larp-Navi.exe", "larp-navi-launcher.log", EnvHeader, escolha, args, en);
    }
}
