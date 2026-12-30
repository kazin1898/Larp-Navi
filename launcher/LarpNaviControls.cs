// Larp-Navi Seletor.exe - teclas do teclado e mouse (controls.ini): tabela de acoes, leitura e
// gravacao do arquivo, conflitos por contexto, a janela "Controles" e o auto-teste --test-controls.
//
// As regras sao as do larp.exe (crates/larp-hle/src/modules/gameinput/mouse.rs). As linhas K(...)
// e V(...) abaixo sao lidas pelo teste launcher_table_matches_controls de la: uma por linha.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Threading;
using Path = System.IO.Path;

// Onde uma tecla age. Driver = no volante com keyboard_driving=1; Ui = pausa, menus e mapa.
[Flags]
enum Ctx { None = 0, Foot = 1, Driver = 2, Passenger = 4, Pilot = 8, Ui = 16, All = 31 }

enum Tab { Foot, Combat, Vehicle, Aircraft, Menus }

sealed class KeyAction
{
    public readonly string Key;
    public readonly string[] Aliases;
    public readonly Tab Tab;
    public readonly Ctx Where;
    // O que sai no controle Xbox: duas acoes na mesma tecla so brigam se isto for diferente.
    public readonly string Pad;
    // Valor no preset Classic PC (null = o preset nao define) e no Modern (o padrao interno).
    public readonly string Classic, Modern;
    // foot_* / veh_*: linhas gerais cujas teclas esta substitui no contexto dela (null = linha geral).
    public readonly string[] Inherits;
    public readonly int Max;
    public readonly string Pt, En;

    public KeyAction(string key, string aliases, Tab tab, Ctx where, string pad, string classic, string modern, string inherits, int max, string pt, string en)
    {
        Key = key;
        Aliases = Split(aliases);
        Tab = tab;
        Where = where;
        Pad = pad;
        Classic = classic == "-" ? null : classic;
        Modern = modern;
        Inherits = inherits == "-" ? null : Split(inherits);
        Max = max;
        Pt = pt;
        En = en;
    }

    static string[] Split(string s)
    {
        return s.Split(new[] { '|' }, StringSplitOptions.RemoveEmptyEntries);
    }

    public bool Scoped { get { return Inherits != null; } }

    // Linhas gerais que apertam um botao: no volante elas cedem a buzina, freio de mao etc.
    public bool IsButton { get { return !Scoped && Where == Ctx.All && Array.IndexOf(ButtonPads, Pad) >= 0; } }

    // As teclas de veiculo de antes dos veh_*: ja eram so do volante.
    public bool IsOldVehicleKey { get { return !Scoped && Where == Ctx.Driver; } }

    static readonly string[] ButtonPads = { "A", "B", "X", "Y", "LB", "RB", "LS", "RS", "Start", "Back", "Up", "Down", "Left", "Right" };

    // Os nomes na ordem em que o jogo procura no arquivo.
    public IEnumerable<string> LookupOrder()
    {
        bool keyFirst = Key == "menu" || Key == "view" || Key.StartsWith("flight_", StringComparison.Ordinal);
        if (keyFirst) yield return Key;
        foreach (string a in Aliases) yield return a;
        if (!keyFirst) yield return Key;
    }

    static KeyAction K(string key, string aliases, Tab tab, Ctx where, string pad, string classic, string modern, string inherits, int max, string pt, string en)
    {
        return new KeyAction(key, aliases, tab, where, pad, classic, modern, inherits, max, pt, en);
    }

    // K("chave", "apelidos", aba, contexto, "botao", "Classic", "Modern", "substitui" ("-" = linha geral), max, "PT", "EN")
    public static readonly KeyAction[] All =
    {
        K("move_up", "moveup", Tab.Foot, Ctx.All, "Stick up", "W", "W", "-", 4, "Andar para frente / Acelerar", "Move forward / Gas"),
        K("move_down", "movedown", Tab.Foot, Ctx.All, "Stick down", "S", "S", "-", 4, "Andar para tr\u00e1s / Frear", "Move backward / Brake"),
        K("move_left", "moveleft", Tab.Foot, Ctx.All, "Stick left", "A", "A", "-", 4, "Esquerda / Virar \u00e0 esquerda", "Move left / Steer left"),
        K("move_right", "moveright", Tab.Foot, Ctx.All, "Stick right", "D", "D", "-", 4, "Direita / Virar \u00e0 direita", "Move right / Steer right"),
        K("walk", "", Tab.Foot, Ctx.Foot | Ctx.Passenger, "Walk", "G", "none", "-", 4, "Andar devagar (segurar)", "Walk slowly (hold)"),
        K("sprint", "a", Tab.Foot, Ctx.All, "A", "SPACE", "Shift", "-", 4, "Pular / Confirmar / Freio de m\u00e3o", "Jump / Confirm / Handbrake"),
        K("crouch", "ls", Tab.Foot, Ctx.All, "LS", "SHIFT", "Ctrl", "-", 4, "Correr / Buzina", "Sprint / Horn"),
        K("reload", "b", Tab.Foot, Ctx.All, "B", "CTRL", "R", "-", 4, "Agachar / Descansar / Voltar", "Crouch / Rest / Back"),
        K("enter_vehicle", "y", Tab.Foot, Ctx.All, "Y", "F, E", "F", "-", 4, "Interagir / Entrar / Sair", "Interact / Enter / Exit"),
        K("look_behind", "rs", Tab.Foot, Ctx.All, "RS", "C", "C", "-", 4, "Olhar para tr\u00e1s", "Look behind"),
        K("foot_jump", "", Tab.Foot, Ctx.Foot, "A", "-", "none", "sprint", 4, "Pular", "Jump"),
        K("foot_sprint", "", Tab.Foot, Ctx.Foot, "LS", "-", "none", "crouch", 4, "Correr", "Sprint"),
        K("foot_crouch", "", Tab.Foot, Ctx.Foot, "B", "-", "none", "reload", 4, "Agachar / Descansar", "Crouch / Rest"),
        K("foot_interact", "", Tab.Foot, Ctx.Foot, "Y", "-", "none", "enter_vehicle", 4, "Interagir / Entrar no ve\u00edculo", "Interact / Enter vehicle"),
        K("foot_look_behind", "", Tab.Foot, Ctx.Foot, "RS", "-", "none", "look_behind", 4, "Olhar para tr\u00e1s", "Look behind"),
        K("aim_key", "lt", Tab.Combat, Ctx.All, "LT", "Z", "Z", "-", 1, "Mirar (al\u00e9m do bot\u00e3o direito)", "Aim (besides the right button)"),
        K("shoot_key", "rt", Tab.Combat, Ctx.All, "RT", "X", "X", "-", 1, "Atirar (al\u00e9m do bot\u00e3o esquerdo)", "Shoot (besides the left button)"),
        K("weapon_wheel", "lb", Tab.Combat, Ctx.All, "LB", "TAB", "Tab", "-", 4, "Roda de armas (segurar)", "Weapon wheel (hold)"),
        K("jump", "x", Tab.Combat, Ctx.All, "X", "B", "Space", "-", 4, "Soco / Recarregar", "Melee / Reload"),
        K("melee", "", Tab.Combat, Ctx.All, "X", "-", "none", "-", 4, "Soco / Recarregar, tecla extra", "Melee / Reload, extra key"),
        K("cover", "rb", Tab.Combat, Ctx.All, "RB", "Q, MOUSE3", "Q", "-", 4, "Cobertura / Pr\u00f3ximo painel", "Cover / Next panel"),
        K("focus", "", Tab.Combat, Ctx.All, "LS+RS", "CAPSLOCK", "CapsLock", "-", 4, "Foco / Especial", "Focus / Special"),
        K("foot_melee", "", Tab.Combat, Ctx.Foot, "X", "-", "none", "jump|melee", 4, "Soco (desarmado)", "Melee (unarmed)"),
        K("foot_reload", "", Tab.Combat, Ctx.Foot, "X", "-", "none", "", 4, "Recarregar (arma na m\u00e3o)", "Reload (gun out)"),
        K("foot_cover", "", Tab.Combat, Ctx.Foot, "RB", "-", "none", "cover", 4, "Cobertura", "Cover"),
        K("handbrake", "", Tab.Vehicle, Ctx.Driver, "A", "SPACE", "Space", "-", 1, "Freio de m\u00e3o", "Handbrake"),
        K("horn", "", Tab.Vehicle, Ctx.Driver, "LS", "G", "none", "-", 4, "Buzina", "Horn"),
        K("radio_wheel", "", Tab.Vehicle, Ctx.Driver, "Left", "Q", "none", "-", 4, "R\u00e1dio / Menu do ve\u00edculo", "Radio / Vehicle menu"),
        K("headlights", "", Tab.Vehicle, Ctx.Driver, "X", "H", "none", "-", 4, "Far\u00f3is", "Headlights"),
        K("veh_gas", "", Tab.Vehicle, Ctx.Driver, "RT", "-", "none", "move_up", 4, "Acelerar", "Gas"),
        K("veh_brake", "", Tab.Vehicle, Ctx.Driver, "LT", "-", "none", "move_down", 4, "Frear / R\u00e9", "Brake / Reverse"),
        K("veh_steer_left", "", Tab.Vehicle, Ctx.Driver, "Stick left", "-", "none", "move_left", 4, "Virar \u00e0 esquerda", "Steer left"),
        K("veh_steer_right", "", Tab.Vehicle, Ctx.Driver, "Stick right", "-", "none", "move_right", 4, "Virar \u00e0 direita", "Steer right"),
        K("veh_lean_forward", "", Tab.Vehicle, Ctx.Driver, "Stick up", "-", "Shift", "", 4, "Moto: inclinar para frente", "Bike: lean forward"),
        K("veh_lean_back", "", Tab.Vehicle, Ctx.Driver, "Stick down", "-", "Ctrl", "", 4, "Moto: inclinar para tr\u00e1s / empinar", "Bike: lean back / wheelie"),
        K("veh_shoot", "", Tab.Vehicle, Ctx.Driver, "RB", "-", "none", "", 4, "Atirar (al\u00e9m do bot\u00e3o esquerdo)", "Shoot (besides the left button)"),
        K("veh_duck", "", Tab.Vehicle, Ctx.Driver, "X", "-", "none", "", 4, "Abaixar no banco (segurar)", "Duck in the seat (hold)"),
        K("veh_exit", "", Tab.Vehicle, Ctx.Driver | Ctx.Passenger, "Y", "-", "none", "enter_vehicle", 4, "Sair do ve\u00edculo", "Exit vehicle"),
        K("veh_look_behind", "", Tab.Vehicle, Ctx.Driver | Ctx.Passenger, "RS", "-", "none", "look_behind", 4, "Olhar para tr\u00e1s", "Look behind"),
        K("flight_throttle_up", "flightthrottleup", Tab.Aircraft, Ctx.Pilot, "RT", "W, NUMADD", "none", "-", 4, "Acelerar / Subir", "Throttle up / Climb"),
        K("flight_throttle_down", "flightthrottledown", Tab.Aircraft, Ctx.Pilot, "LT", "S, NUMSUBTRACT", "none", "-", 4, "Desacelerar / Descer", "Throttle down / Descend"),
        K("flight_yaw_left", "flightyawleft", Tab.Aircraft, Ctx.Pilot, "X", "A, NUM7", "none", "-", 4, "Leme \u00e0 esquerda", "Yaw left"),
        K("flight_yaw_right", "flightyawright", Tab.Aircraft, Ctx.Pilot, "B", "D, NUM9", "none", "-", 4, "Leme \u00e0 direita", "Yaw right"),
        K("flight_pitch_down", "flightpitchdown", Tab.Aircraft, Ctx.Pilot, "Stick up", "NUM8, I", "none", "-", 4, "Baixar o nariz", "Nose down"),
        K("flight_pitch_up", "flightpitchup", Tab.Aircraft, Ctx.Pilot, "Stick down", "NUM5, K", "none", "-", 4, "Levantar o nariz", "Nose up"),
        K("flight_roll_left", "flightrollleft", Tab.Aircraft, Ctx.Pilot, "Stick left", "NUM4, J", "none", "-", 4, "Rolar \u00e0 esquerda", "Roll left"),
        K("flight_roll_right", "flightrollright", Tab.Aircraft, Ctx.Pilot, "Stick right", "NUM6, L", "none", "-", 4, "Rolar \u00e0 direita", "Roll right"),
        K("flight_fire", "flightfire", Tab.Aircraft, Ctx.Pilot, "RB", "SPACE, NUM0", "none", "-", 4, "Atirar", "Fire"),
        K("flight_gear", "flightgear", Tab.Aircraft, Ctx.Pilot, "LS", "G", "none", "-", 4, "Trem de pouso", "Landing gear"),
        K("menu", "start", Tab.Menus, Ctx.All, "Start", "ESC", "Esc", "-", 4, "Menu de pausa", "Pause menu"),
        K("pause", "", Tab.Menus, Ctx.All, "Start", "P", "P", "-", 4, "Pausa, tecla extra", "Pause, extra key"),
        K("map", "", Tab.Menus, Ctx.All, "Start", "none", "M", "-", 4, "Pausa / Mapa, tecla extra", "Pause / Map, extra key"),
        K("view", "back|select", Tab.Menus, Ctx.All, "Back", "V, M", "V", "-", 4, "C\u00e2mera / Mapa (View)", "Camera / Map (View)"),
        K("confirm", "", Tab.Menus, Ctx.All, "A", "ENTER", "Enter", "-", 4, "Confirmar, tecla extra", "Confirm, extra key"),
        K("cancel", "", Tab.Menus, Ctx.All, "B", "BACKSPACE", "Backspace", "-", 4, "Voltar, tecla extra", "Back, extra key"),
        K("dpad_up", "dpadup", Tab.Menus, Ctx.All, "Up", "UP, T", "Up", "-", 4, "D-pad para cima (celular)", "D-pad up (phone)"),
        K("dpad_down", "dpaddown", Tab.Menus, Ctx.All, "Down", "DOWN", "Down", "-", 4, "D-pad para baixo", "D-pad down"),
        K("dpad_left", "dpadleft", Tab.Menus, Ctx.All, "Left", "LEFT", "Left", "-", 4, "D-pad para a esquerda", "D-pad left"),
        K("dpad_right", "dpadright", Tab.Menus, Ctx.All, "Right", "RIGHT", "Right", "-", 4, "D-pad para a direita", "D-pad right"),
        K("interact", "", Tab.Menus, Ctx.All, "Right", "none", "E", "-", 4, "D-pad direita, tecla extra", "D-pad right, extra key"),
        K("left_stick_drag", "", Tab.Menus, Ctx.All, "Drag L", "MOUSE4", "none", "-", 4, "Puzzle: arrastar o anal\u00f3gico esquerdo", "Puzzle drag: left stick (hold)"),
        K("right_stick_drag", "", Tab.Menus, Ctx.All, "Drag R", "R, MOUSE5", "none", "-", 4, "Puzzle: arrastar o anal\u00f3gico direito", "Puzzle drag: right stick (hold)"),
        K("right_stick_mouse", "rightstickmouse", Tab.Menus, Ctx.All, "Mouse R", "ALT", "Alt", "-", 1, "Mouse vira anal\u00f3gico direito (segurar)", "Mouse as right stick (hold)"),
        K("right_stick_up", "rightstickup", Tab.Menus, Ctx.All, "R-stick up", "-", "I", "-", 4, "C\u00e2mera para cima", "Look up"),
        K("right_stick_down", "rightstickdown", Tab.Menus, Ctx.All, "R-stick down", "-", "K", "-", 4, "C\u00e2mera para baixo", "Look down"),
        K("right_stick_left", "rightstickleft", Tab.Menus, Ctx.All, "R-stick left", "-", "J", "-", 4, "C\u00e2mera para a esquerda", "Look left"),
        K("right_stick_right", "rightstickright", Tab.Menus, Ctx.All, "R-stick right", "-", "L", "-", 4, "C\u00e2mera para a direita", "Look right"),
    };

    static readonly Dictionary<string, KeyAction> ByKey = Index();

    static Dictionary<string, KeyAction> Index()
    {
        var d = new Dictionary<string, KeyAction>();
        foreach (KeyAction a in All) d.Add(a.Key, a);
        return d;
    }

    public static KeyAction Find(string key) { return ByKey[key]; }
}

// parse_vk / vk_name do mouse.rs.
static class VkNames
{
    sealed class Row
    {
        public int Vk;
        public string Name;
        public string[] Texts;
    }

    static Row V(int vk, string name, string texts)
    {
        return new Row { Vk = vk, Name = name, Texts = texts.Split('|') };
    }

    static readonly Row[] Rows =
    {
        V(0x01, "Mouse1", "MOUSE1|LMB|LEFTMOUSE"),
        V(0x02, "Mouse2", "MOUSE2|RMB|RIGHTMOUSE"),
        V(0x04, "Mouse3", "MOUSE3|MMB"),
        V(0x05, "Mouse4", "MOUSE4|XBUTTON1"),
        V(0x06, "Mouse5", "MOUSE5|XBUTTON2"),
        V(0x20, "Space", "SPACE|SPACEBAR"),
        V(0x10, "Shift", "SHIFT"),
        V(0xA0, "LShift", "LSHIFT|LEFT_SHIFT|LEFTSHIFT"),
        V(0xA1, "RShift", "RSHIFT|RIGHT_SHIFT|RIGHTSHIFT"),
        V(0x11, "Ctrl", "CTRL|CONTROL"),
        V(0xA2, "LCtrl", "LCTRL|LCONTROL|LEFT_CTRL|LEFTCTRL"),
        V(0xA3, "RCtrl", "RCTRL|RCONTROL|RIGHT_CTRL|RIGHTCTRL"),
        V(0x12, "Alt", "ALT|MENU"),
        V(0xA4, "LAlt", "LALT|LMENU|LEFT_ALT|LEFTALT"),
        V(0xA5, "RAlt", "RALT|RMENU|RIGHT_ALT|RIGHTALT"),
        V(0x09, "Tab", "TAB"),
        V(0x0D, "Enter", "ENTER|RETURN"),
        V(0x1B, "Esc", "ESC|ESCAPE"),
        V(0x08, "Backspace", "BACKSPACE|BACK"),
        V(0x26, "Up", "UP|ARROW_UP"),
        V(0x28, "Down", "DOWN|ARROW_DOWN"),
        V(0x25, "Left", "LEFT|ARROW_LEFT"),
        V(0x27, "Right", "RIGHT|ARROW_RIGHT"),
        V(0x14, "CapsLock", "CAPSLOCK|CAPS"),
        V(0x2D, "Insert", "INSERT|INS"),
        V(0x2E, "Delete", "DELETE|DEL"),
        V(0x24, "Home", "HOME"),
        V(0x23, "End", "END"),
        V(0x21, "PageUp", "PAGEUP|PGUP"),
        V(0x22, "PageDown", "PAGEDOWN|PGDN"),
        V(0x70, "F1", "F1"),
        V(0x71, "F2", "F2"),
        V(0x72, "F3", "F3"),
        V(0x73, "F4", "F4"),
        V(0x74, "F5", "F5"),
        V(0x75, "F6", "F6"),
        V(0x76, "F7", "F7"),
        V(0x77, "F8", "F8"),
        V(0x78, "F9", "F9"),
        V(0x79, "F10", "F10"),
        V(0x7A, "F11", "F11"),
        V(0x7B, "F12", "F12"),
        V(0x60, "Num0", "NUM0|NUMPAD0"),
        V(0x61, "Num1", "NUM1|NUMPAD1"),
        V(0x62, "Num2", "NUM2|NUMPAD2"),
        V(0x63, "Num3", "NUM3|NUMPAD3"),
        V(0x64, "Num4", "NUM4|NUMPAD4"),
        V(0x65, "Num5", "NUM5|NUMPAD5"),
        V(0x66, "Num6", "NUM6|NUMPAD6"),
        V(0x67, "Num7", "NUM7|NUMPAD7"),
        V(0x68, "Num8", "NUM8|NUMPAD8"),
        V(0x69, "Num9", "NUM9|NUMPAD9"),
        V(0x6A, "NumMultiply", "NUMMULTIPLY|NUMPADMULTIPLY|NUM*"),
        V(0x6B, "NumAdd", "NUMADD|NUMPADADD|NUMPLUS|NUM+"),
        V(0x6D, "NumSubtract", "NUMSUBTRACT|NUMPADSUBTRACT|NUMMINUS|NUM-"),
        V(0x6E, "NumDecimal", "NUMDECIMAL|NUMPADDECIMAL|NUM."),
        V(0x6F, "NumDivide", "NUMDIVIDE|NUMPADDIVIDE|NUM/"),
        V(0xBD, "Minus", "MINUS|-"),
        V(0xBB, "Equals", "EQUALS|PLUS|="),
        V(0xBC, "Comma", "COMMA|,"),
        V(0xBE, "Period", "PERIOD|DOT|."),
        V(0xBF, "Slash", "SLASH|/"),
        V(0xBA, "Semicolon", "SEMICOLON|;"),
        V(0xDB, "LBracket", "LBRACKET|["),
        V(0xDD, "RBracket", "RBRACKET|]"),
        V(0xDC, "Backslash", "BACKSLASH|\\"),
        V(0xC0, "Grave", "GRAVE|TILDE|`"),
        V(0xDE, "Quote", "QUOTE|'"),
    };

    // 0 = nome desconhecido.
    public static int Parse(string name)
    {
        string s = name.Trim().ToUpperInvariant();
        if (s.Length == 1 && ((s[0] >= 'A' && s[0] <= 'Z') || (s[0] >= '0' && s[0] <= '9'))) return s[0];
        if (s.StartsWith("0X", StringComparison.Ordinal))
        {
            int hex;
            if (int.TryParse(s.Substring(2), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out hex) && hex >= 0 && hex <= 255) return hex;
        }
        foreach (Row r in Rows)
            if (Array.IndexOf(r.Texts, s) >= 0) return r.Vk;
        return 0;
    }

    public static string Name(int vk)
    {
        if ((vk >= 'A' && vk <= 'Z') || (vk >= '0' && vk <= '9')) return ((char)vk).ToString();
        foreach (Row r in Rows)
            if (r.Vk == vk) return r.Name;
        return "0x" + vk.ToString("X2", CultureInfo.InvariantCulture);
    }

    // Teclas de um valor do arquivo: vazio = none, null = nenhum nome valido (vale o padrao).
    public static int[] ParseKeys(string raw)
    {
        if (raw == null) return null;
        string t = raw.Trim();
        if (t.Equals("none", StringComparison.OrdinalIgnoreCase) || t.Equals("unbound", StringComparison.OrdinalIgnoreCase)) return new int[0];
        var keys = new List<int>();
        foreach (string part in t.Split(','))
        {
            int vk = Parse(part);
            if (vk != 0 && !keys.Contains(vk)) keys.Add(vk);
        }
        return keys.Count == 0 ? null : keys.ToArray();
    }

    public static string Text(int[] keys)
    {
        if (keys.Length == 0) return "none";
        var names = new string[keys.Length];
        for (int i = 0; i < keys.Length; i++) names[i] = Name(keys[i]);
        return string.Join(", ", names);
    }

    // Mesma tecla, ou Ctrl e um dos seus lados (LCtrl).
    public static bool Overlaps(int a, int b)
    {
        return a == b || (Either(a) == Either(b) && (a == Either(a) || b == Either(b)));
    }

    // LShift / RShift -> Shift, e assim por diante.
    public static int Either(int vk)
    {
        switch (vk)
        {
            case 0xA0: case 0xA1: return 0x10;
            case 0xA2: case 0xA3: return 0x11;
            case 0xA4: case 0xA5: return 0x12;
            default: return vk;
        }
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern uint MapVirtualKeyW(uint code, uint mapType);

    // Nome para a tela: nas teclas de pontuacao, o caractere no teclado do usuario (ABNT2, ANSI...).
    public static string Display(int vk)
    {
        if (vk >= 0xBA && vk <= 0xE2)
        {
            char c = (char)(MapVirtualKeyW((uint)vk, 2) & 0x7FFF);
            if (c > ' ') return c.ToString();
        }
        return Name(vk);
    }
}

// controls.ini: linhas como estao no arquivo + o que elas significam para o jogo.
sealed class ControlsIni
{
    sealed class Line
    {
        public string Text;
        public string Eol;
    }

    public const string FileName = "controls.ini";
    const string Header = "# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)";

    // Teclas que entraram no preset Classic depois: um arquivo Classic sem elas continua Classic.
    static readonly string[] PresetAdditions =
    {
        "left_stick_drag", "right_stick_drag", "flight_throttle_up", "flight_throttle_down", "flight_yaw_left", "flight_yaw_right",
        "flight_pitch_down", "flight_pitch_up", "flight_roll_left", "flight_roll_right", "flight_fire", "flight_gear"
    };

    static readonly string[,] PreviousClassicFlight =
    {
        { "flight_throttle_up", "NUMADD" }, { "flight_throttle_down", "NUMSUBTRACT" }, { "flight_yaw_left", "Q, NUM7" }, { "flight_yaw_right", "E, NUM9" },
        { "flight_pitch_down", "W, NUM8" }, { "flight_pitch_up", "S, NUM5" }, { "flight_roll_left", "A, NUM4" }, { "flight_roll_right", "D, NUM6" }
    };

    // "Separar por acao": o Classic PC com uma tecla propria para cada acao a pe e no volante.
    static readonly string[,] SplitTemplate =
    {
        { "right_stick_drag", "MOUSE5" }, { "foot_jump", "SPACE" }, { "foot_sprint", "SHIFT" }, { "foot_melee", "V" }, { "foot_reload", "R" },
        { "foot_crouch", "CTRL" }, { "veh_exit", "F" }, { "veh_duck", "X" }, { "handbrake", "SPACE" }, { "headlights", "H" }, { "horn", "G" }, { "radio_wheel", "Q" }
    };

    public string FilePath { get; private set; }
    // "classic", "modern" ou "custom", como o jogo vai reconhecer.
    public string Profile { get; private set; }

    byte[] original;
    string loadedText;
    List<Line> lines;
    Dictionary<string, string> values;

    ControlsIni() { }

    // O primeiro que existir, na ordem do larp.exe; se nenhum existir, um novo na raiz.
    public static ControlsIni Load(string root)
    {
        string[] places =
        {
            Path.Combine(root, FileName),
            Path.Combine(root, "data", "7952987A", FileName),
            Path.Combine(root, "bin", FileName)
        };
        foreach (string p in places)
        {
            if (!File.Exists(p)) continue;
            try { return FromBytes(p, File.ReadAllBytes(p)); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
        return FromBytes(places[0], null);
    }

    public static ControlsIni FromBytes(string path, byte[] bytes)
    {
        var ini = new ControlsIni();
        ini.FilePath = path;
        ini.original = bytes;
        ini.lines = SplitLines(Decode(bytes ?? new byte[0]));
        ini.loadedText = ini.ToText();
        ini.values = ini.ParseValues();
        ini.Profile = Infer(ini.values);
        return ini;
    }

    static string Decode(byte[] b)
    {
        if (b.Length >= 2 && b[0] == 0xFF && b[1] == 0xFE) return Encoding.Unicode.GetString(b, 2, b.Length - 2);
        if (b.Length >= 2 && b[0] == 0xFE && b[1] == 0xFF) return Encoding.BigEndianUnicode.GetString(b, 2, b.Length - 2);
        int skip = b.Length >= 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF ? 3 : 0;
        try { return new UTF8Encoding(false, true).GetString(b, skip, b.Length - skip); }
        catch (DecoderFallbackException) { return Encoding.Default.GetString(b); }
    }

    static List<Line> SplitLines(string text)
    {
        var all = new List<Line>();
        int at = 0;
        while (at < text.Length)
        {
            int nl = text.IndexOf('\n', at);
            int end = nl < 0 ? text.Length : nl;
            string eol = nl < 0 ? "" : "\n";
            if (nl > at && text[nl - 1] == '\r') { end--; eol = "\r\n"; }
            all.Add(new Line { Text = text.Substring(at, end - at), Eol = eol });
            at = nl < 0 ? text.Length : nl + 1;
        }
        return all;
    }

    public string ToText()
    {
        var sb = new StringBuilder();
        foreach (Line l in lines) sb.Append(l.Text).Append(l.Eol);
        return sb.ToString();
    }

    // Indice do comentario (; ou #) da linha, ou o fim dela.
    static int CodeEnd(string line)
    {
        int c = line.IndexOfAny(new[] { ';', '#' });
        return c < 0 ? line.Length : c;
    }

    // "chave = valor" da linha; false para comentario, [secao] ou outra coisa.
    static bool ReadLine(string line, out string key, out string value)
    {
        key = value = null;
        string code = line.Substring(0, CodeEnd(line)).Trim();
        int eq = code.IndexOf('=');
        if (eq < 0 || code[0] == '[') return false;
        key = code.Substring(0, eq).Trim().ToLowerInvariant();
        value = code.Substring(eq + 1).Trim();
        return true;
    }

    Dictionary<string, string> ParseValues()
    {
        var d = new Dictionary<string, string>();
        foreach (Line l in lines)
        {
            string k, v;
            if (ReadLine(l.Text, out k, out v) && k.Length > 0 && v.Length > 0) d[k] = v;
        }
        return d;
    }

    // ---- edicao das linhas

    void SetLine(string key, string[] aliases, string value)
    {
        bool done = false;
        for (int i = 0; i < lines.Count; i++)
        {
            string k, v;
            if (!ReadLine(lines[i].Text, out k, out v) || (k != key && Array.IndexOf(aliases, k) < 0)) continue;
            if (done) { lines.RemoveAt(i--); continue; }
            done = true;
            string text = lines[i].Text;
            if (k == key && v == value) continue;
            string indent = text.Substring(0, text.Length - text.TrimStart().Length);
            // O comentario no fim da linha fica, com o espaco antes dele.
            string code = text.Substring(0, CodeEnd(text));
            string tail = CodeEnd(text) < text.Length ? text.Substring(code.TrimEnd().Length) : "";
            lines[i].Text = indent + key + " = " + value + tail;
        }
        if (!done) Append(key + " = " + value);
        values = ParseValues();
    }

    void Append(string text)
    {
        string eol = MainEol();
        if (lines.Count == 0) lines.Add(new Line { Text = Header, Eol = eol });
        Line last = lines[lines.Count - 1];
        if (last.Eol.Length == 0) last.Eol = eol;
        lines.Add(new Line { Text = text, Eol = eol });
    }

    string MainEol()
    {
        int crlf = 0, lf = 0;
        foreach (Line l in lines)
        {
            if (l.Eol == "\r\n") crlf++;
            else if (l.Eol == "\n") lf++;
        }
        return lf > crlf ? "\n" : "\r\n";
    }

    void RemoveLines(KeyAction a)
    {
        lines.RemoveAll(delegate(Line l)
        {
            string k, v;
            return ReadLine(l.Text, out k, out v) && (k == a.Key || Array.IndexOf(a.Aliases, k) >= 0);
        });
        values = ParseValues();
    }

    // ---- teclas

    static int[] Lookup(IDictionary<string, string> entries, KeyAction a)
    {
        foreach (string name in a.LookupOrder())
        {
            string raw;
            int[] keys = entries.TryGetValue(name, out raw) ? VkNames.ParseKeys(raw) : null;
            if (keys == null) continue;
            if (keys.Length > 1 && a.Max == 1) return new[] { keys[0] };
            return keys;
        }
        return null;
    }

    // As teclas da acao como o jogo as le; null = foot_* / veh_* que o arquivo nao define.
    public int[] Get(KeyAction a)
    {
        if (Profile == "classic")
        {
            if (a.Scoped) return null;
            return VkNames.ParseKeys(a.Classic ?? a.Modern);
        }
        int[] keys = Lookup(values, a);
        if (keys != null || a.Scoped) return keys;
        return VkNames.ParseKeys(a.Modern);
    }

    // As teclas que valem no lugar de uma linha foot_* / veh_* nao definida.
    public int[] Inherited(KeyAction a)
    {
        var keys = new List<int>(VkNames.ParseKeys(a.Modern));
        foreach (string from in a.Inherits)
            foreach (int vk in Get(KeyAction.Find(from)))
                if (!keys.Contains(vk)) keys.Add(vk);
        return keys.ToArray();
    }

    public bool HandbrakeInFile { get { return Profile == "classic" || values.ContainsKey("handbrake"); } }

    // Troca as teclas de uma acao (null = volta a herdar). Vira perfil Custom.
    public void Set(KeyAction a, int[] keys)
    {
        MakeCustom();
        if (keys == null) RemoveLines(a);
        else SetLine(a.Key, a.Aliases, VkNames.Text(keys));
    }

    // No perfil Custom toda tecla que falta no arquivo vale a do Modern. Quem edita uma so tecla
    // do Classic (ou nao tem arquivo) nao espera isso: o Classic inteiro e escrito antes.
    public void MakeCustom()
    {
        if (Profile == "classic") WritePreset(true);
        KeepKeyboardDriving();
        Profile = "custom";
        SetLine("profile", new string[0], "custom");
    }

    public void UseClassic() { UsePreset(true); }
    public void UseModern() { UsePreset(false); }

    void UsePreset(bool classic)
    {
        KeepKeyboardDriving();
        WritePreset(classic);
        Profile = classic ? "classic" : "modern";
        SetLine("profile", new string[0], Profile);
    }

    public void UseSplitTemplate()
    {
        WritePreset(true);
        for (int i = 0; i < SplitTemplate.GetLength(0); i++)
        {
            KeyAction a = KeyAction.Find(SplitTemplate[i, 0]);
            SetLine(a.Key, a.Aliases, SplitTemplate[i, 1]);
        }
        KeyboardDriving = true;
        Profile = "custom";
        SetLine("profile", new string[0], "custom");
    }

    void WritePreset(bool classic)
    {
        foreach (KeyAction a in KeyAction.All)
        {
            string want = classic ? a.Classic : null;
            // Uma linha que ja diz o mesmo fica como o usuario escreveu.
            int[] now = Lookup(values, a);
            bool same = now != null && !a.Scoped && Same(now, VkNames.ParseKeys(want ?? a.Modern)) && CountLines(a) == 1;
            if (same) continue;
            if (want == null) RemoveLines(a);
            else SetLine(a.Key, a.Aliases, want);
        }
    }

    int CountLines(KeyAction a)
    {
        int n = 0;
        foreach (Line l in lines)
        {
            string k, v;
            if (ReadLine(l.Text, out k, out v) && (k == a.Key || Array.IndexOf(a.Aliases, k) >= 0)) n++;
        }
        return n;
    }

    static bool Same(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return false;
        return true;
    }

    // ---- opcoes

    public string Option(string key)
    {
        string v;
        return values.TryGetValue(key, out v) ? v : null;
    }

    static bool IsOn(string v)
    {
        return v != null && (v == "1" || v.Equals("true", StringComparison.OrdinalIgnoreCase) || v.Equals("on", StringComparison.OrdinalIgnoreCase));
    }

    public bool Flag(string key) { return IsOn(Option(key)); }
    public void SetFlag(string key, bool on) { SetLine(key, new string[0], on ? "1" : "0"); }

    // Sem a linha, o jogo liga no Classic e desliga nos outros.
    public bool KeyboardDriving
    {
        get { return Option("keyboard_driving") == null ? Profile == "classic" : Flag("keyboard_driving"); }
        set { SetFlag("keyboard_driving", value); }
    }

    void KeepKeyboardDriving()
    {
        if (Option("keyboard_driving") == null) KeyboardDriving = KeyboardDriving;
    }

    public bool KbmDisabled
    {
        get
        {
            string v = Option("enabled");
            return v != null && (v == "0" || v.Equals("false", StringComparison.OrdinalIgnoreCase) || v.Equals("off", StringComparison.OrdinalIgnoreCase));
        }
    }

    static double Number(string v, double low, double high)
    {
        double d;
        if (v == null || !double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out d) || double.IsNaN(d) || double.IsInfinity(d) || d <= 0) return 1.0;
        return Math.Max(low, Math.Min(high, d));
    }

    public double Sensitivity
    {
        get { return Number(Option("sensitivity") ?? Option("mouse_sensitivity"), 0.05, 10.0); }
        set { SetLine("sensitivity", new[] { "mouse_sensitivity" }, value.ToString("0.00", CultureInfo.InvariantCulture)); }
    }

    public double AdsSensitivity
    {
        get { return Number(Option("ads_sensitivity"), 0.1, 2.0); }
        set { SetLine("ads_sensitivity", new string[0], value.ToString("0.00", CultureInfo.InvariantCulture)); }
    }

    // 0 = ligado (o do jogo), 1 = auto (espera 1,5 s apos o mouse), 2 = desligado.
    public int AutoCenter
    {
        get
        {
            switch ((Option("vehicle_auto_center") ?? "").ToLowerInvariant())
            {
                case "auto": case "delay": case "pc": return 1;
                case "0": case "off": case "false": case "no": return 2;
                default: return 0;
            }
        }
        set { SetLine("vehicle_auto_center", new string[0], value == 1 ? "auto" : (value == 2 ? "0" : "1")); }
    }

    // ---- perfil (infer_profile do mouse.rs)

    static readonly string[] ButtonOrder =
    {
        "menu", "pause", "view", "map", "sprint", "confirm", "jump", "reload", "cancel", "enter_vehicle", "interact", "weapon_wheel", "cover",
        "crouch", "look_behind", "dpad_up", "dpad_down", "dpad_left", "dpad_right", "melee"
    };

    // O layout que as entradas dao, para comparar: iguais aqui = Bindings iguais no jogo.
    static string Fingerprint(IDictionary<string, string> entries)
    {
        var sb = new StringBuilder();
        foreach (string key in ButtonOrder)
        {
            KeyAction a = KeyAction.Find(key);
            foreach (int vk in Lookup(entries, a) ?? VkNames.ParseKeys(a.Modern)) sb.Append(vk).Append(a.Pad).Append(' ');
        }
        foreach (KeyAction a in KeyAction.All)
        {
            if (Array.IndexOf(ButtonOrder, a.Key) >= 0) continue;
            int[] keys = Lookup(entries, a);
            if (a.Scoped && keys == null) continue;
            sb.Append(a.Key).Append('=').Append(VkNames.Text(keys ?? VkNames.ParseKeys(a.Modern))).Append(' ');
        }
        return sb.ToString();
    }

    static Dictionary<string, string> ClassicEntries()
    {
        var d = new Dictionary<string, string>();
        foreach (KeyAction a in KeyAction.All) if (a.Classic != null) d[a.Key] = a.Classic;
        return d;
    }

    static bool Has(IDictionary<string, string> entries, string key)
    {
        if (entries.ContainsKey(key)) return true;
        foreach (string alias in KeyAction.Find(key).Aliases) if (entries.ContainsKey(alias)) return true;
        return false;
    }

    static string Infer(Dictionary<string, string> entries)
    {
        string named = "";
        string raw;
        if (entries.TryGetValue("profile", out raw)) named = raw.Trim().ToLowerInvariant();
        if (named == "default") named = "modern";
        if (named == "custom") return "custom";
        bool unnamed = named != "classic" && named != "modern";
        if ((unnamed || named == "classic") && IsClassic(entries)) return "classic";
        if ((unnamed || named == "modern") && Fingerprint(entries) == Fingerprint(new Dictionary<string, string>())) return "modern";
        return "custom";
    }

    static bool IsClassic(Dictionary<string, string> entries)
    {
        bool any = false;
        foreach (KeyAction a in KeyAction.All) if (Has(entries, a.Key)) any = true;
        if (!any) return true;

        Dictionary<string, string> classic = ClassicEntries();
        var filled = new Dictionary<string, string>(entries);
        foreach (string k in PresetAdditions) if (!Has(entries, k)) filled[k] = classic[k];
        if (Fingerprint(classic) == Fingerprint(filled)) return true;

        bool explicitDrag = entries.ContainsKey("right_stick_drag");
        if (IsClassicBeforeDrag(filled, classic, explicitDrag)) return true;
        var previous = new Dictionary<string, string>(classic);
        var actual = new Dictionary<string, string>(filled);
        for (int i = 0; i < PreviousClassicFlight.GetLength(0); i++)
        {
            string k = PreviousClassicFlight[i, 0];
            previous[k] = PreviousClassicFlight[i, 1];
            if (!Has(entries, k)) actual[k] = PreviousClassicFlight[i, 1];
        }
        return Fingerprint(actual) == Fingerprint(previous) || IsClassicBeforeDrag(actual, previous, explicitDrag);
    }

    static bool IsClassicBeforeDrag(Dictionary<string, string> actual, Dictionary<string, string> previous, bool explicitDrag)
    {
        actual = new Dictionary<string, string>(actual);
        previous = new Dictionary<string, string>(previous);
        previous["right_stick_drag"] = "MOUSE5";
        if (!explicitDrag) actual["right_stick_drag"] = "MOUSE5";
        string have = Fingerprint(actual);
        if (have == Fingerprint(previous)) return true;
        previous["cover"] = "Q";
        previous["jump"] = "MOUSE3, B";
        if (have == Fingerprint(previous)) return true;
        previous["jump"] = "none";
        previous["melee"] = "MOUSE3, B";
        return have == Fingerprint(previous);
    }

    // ---- gravacao

    public bool Dirty { get { return ToText() != loadedText; } }

    // Alguem (o F10 do jogo, um editor) mexeu no arquivo depois que ele foi lido aqui.
    public bool ChangedOnDisk()
    {
        if (!File.Exists(FilePath)) return original != null;
        if (original == null) return true;
        byte[] now = File.ReadAllBytes(FilePath);
        if (now.Length != original.Length) return true;
        for (int i = 0; i < now.Length; i++) if (now[i] != original[i]) return true;
        return false;
    }

    // UTF-8 sem BOM, escrito ao lado e trocado de uma vez; o anterior fica em controls.ini.bak.
    public void Save()
    {
        string text = ToText();
        byte[] bytes = new UTF8Encoding(false).GetBytes(text);
        string tmp = FilePath + ".new", bak = FilePath + ".bak";
        try
        {
            using (var f = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                f.Write(bytes, 0, bytes.Length);
                f.Flush(true);
            }
            if (!File.Exists(FilePath)) File.Move(tmp, FilePath);
            else
            {
                try { File.Replace(tmp, FilePath, bak, true); }
                catch (IOException) { ReplaceByCopy(tmp, bak); }
                catch (PlatformNotSupportedException) { ReplaceByCopy(tmp, bak); }
            }
        }
        finally
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
        original = bytes;
        loadedText = text;
    }

    // Discos sem ReplaceFile (exFAT, rede).
    void ReplaceByCopy(string tmp, string bak)
    {
        if (!File.Exists(tmp)) throw new IOException(FilePath);
        if (File.Exists(FilePath)) File.Copy(FilePath, bak, true);
        File.Copy(tmp, FilePath, true);
    }
}

// Avisos de teclas: so quando duas acoes agem no mesmo contexto e apertam coisas diferentes.
static class KeyConflicts
{
    public sealed class Warning
    {
        public KeyAction A;
        // A outra acao, ou null para uma tecla fixa do jogo (1-4, botoes do mouse).
        public KeyAction B;
        public string Fixed;
        public int Vk;
        public Ctx Where;
        // A tomou de B a unica tecla que ele tinha ali.
        public bool Lost;

        public string Describe(KeyAction seenFrom, bool en)
        {
            KeyAction other = seenFrom == A ? B : A;
            string name = other == null ? Fixed : (en ? other.En : other.Pt);
            string key = VkNames.Display(Vk), where = Places(Where, en);
            if (Lost)
                return en ? key + " leaves \"" + name + "\" without a key " + where : key + " deixa \"" + name + "\" sem tecla " + where;
            return en ? key + " is also \"" + name + "\" " + where : key + " tamb\u00e9m \u00e9 \"" + name + "\" " + where;
        }

        static string Places(Ctx c, bool en)
        {
            var p = new List<string>();
            if ((c & Ctx.Foot) != 0) p.Add(en ? "on foot" : "a p\u00e9");
            if ((c & Ctx.Driver) != 0) p.Add(en ? "at the wheel" : "no volante");
            if ((c & Ctx.Passenger) != 0) p.Add(en ? "as a passenger" : "de passageiro");
            if ((c & Ctx.Pilot) != 0) p.Add(en ? "when flying" : "pilotando");
            if ((c & Ctx.Ui) != 0) p.Add(en ? "in menus" : "nos menus");
            return "(" + string.Join(", ", p.ToArray()) + ")";
        }
    }

    // O que uma acao (ou tecla fixa) aperta num contexto.
    sealed class Active
    {
        public KeyAction Act;
        public string Fixed;
        public string Pad;
        public List<int> Keys;
    }

    static bool Hits(IEnumerable<int> keys, int vk)
    {
        foreach (int k in keys) if (VkNames.Overlaps(k, vk)) return true;
        return false;
    }

    static bool IsMouse(int vk) { return vk == 1 || vk == 2 || (vk >= 4 && vk <= 6); }

    public static List<Warning> Find(ControlsIni ini)
    {
        var found = new List<Warning>();
        foreach (Ctx c in new[] { Ctx.Foot, Ctx.Driver, Ctx.Passenger, Ctx.Pilot, Ctx.Ui })
        {
            // Sem keyboard_driving o volante e lido como passageiro.
            if (c == Ctx.Driver && !ini.KeyboardDriving) continue;
            FindIn(ini, c, found);
        }
        return found;
    }

    static void FindIn(ControlsIni ini, Ctx c, List<Warning> found)
    {
        // As teclas foot_* / veh_* do contexto, o que elas substituem e as teclas que tomam das linhas gerais.
        var all = new List<Active>();
        var replaced = new List<string>();
        var claimed = new List<int>();
        foreach (KeyAction a in KeyAction.All)
        {
            int[] own = a.Scoped && (a.Where & c) != 0 ? ini.Get(a) : null;
            if (own == null) continue;
            var keys = new List<int>(own);
            if (a.Key == "veh_shoot") keys.Remove(0x01);
            replaced.AddRange(a.Inherits);
            claimed.AddRange(keys);
            all.Add(new Active { Act = a, Pad = a.Pad, Keys = keys });
        }
        int scoped = all.Count;

        // No volante: Shift / Ctrl inclinam a moto, se nada disser o contrario.
        var lean = new List<int>();
        if (c == Ctx.Driver)
        {
            foreach (string key in new[] { "veh_lean_forward", "veh_lean_back" })
            {
                KeyAction a = KeyAction.Find(key);
                int[] own = ini.Get(a);
                if (own != null) { lean.AddRange(own); continue; }
                var keys = new List<int>(VkNames.ParseKeys(a.Modern));
                keys.RemoveAll(delegate(int vk) { return Hits(claimed, vk); });
                lean.AddRange(keys);
                all.Add(new Active { Act = a, Pad = a.Pad, Keys = keys });
            }
        }

        // Teclas que so existem neste contexto ganham das linhas gerais: buzina, farois..., ou as de voo.
        var wins = new List<int>(lean);
        foreach (KeyAction a in KeyAction.All)
            if (!a.Scoped && a.Where == c && c != Ctx.Foot) wins.AddRange(ini.Get(a));

        var lost = new List<Active>();
        foreach (KeyAction a in KeyAction.All)
        {
            if (a.Scoped || (a.Where & c) == 0 || replaced.Contains(a.Key)) continue;
            var keys = new List<int>(ini.Get(a));
            bool own = a.Where == c;
            bool yields = !a.IsOldVehicleKey || (a.Key == "handbrake" && !ini.HandbrakeInFile);
            if (!own && (c == Ctx.Pilot || a.IsButton)) keys.RemoveAll(delegate(int vk) { return Hits(wins, vk); });
            int before = keys.Count;
            if (yields) keys.RemoveAll(delegate(int vk) { return Hits(claimed, vk); });
            string pad = a.Pad;
            if (c == Ctx.Driver && a.Key == "move_up") pad = "RT";
            if (c == Ctx.Driver && a.Key == "move_down") pad = "LT";
            var active = new Active { Act = a, Pad = pad, Keys = keys };
            all.Add(active);
            bool matters = c == Ctx.Foot || a.IsButton || a.Max == 1 || a.Pad.StartsWith("Stick", StringComparison.Ordinal);
            if (before > 0 && keys.Count == 0 && matters) lost.Add(active);
        }

        // Teclas fixas do jogo.
        string[] dpad = { "Up", "Down", "Left", "Right" };
        for (int i = 0; i < 4; i++) AddFixed(all, claimed, wins, '1' + i, dpad[i], "D-pad " + dpad[i]);
        if (c == Ctx.Driver) AddFixed(all, claimed, new List<int>(), 0x01, "RB", "LMB (RB)");
        else
        {
            if (!BoundToMouse(all, "shoot_key")) AddFixed(all, claimed, wins, 0x01, "RT", "LMB (RT)");
            if (!BoundToMouse(all, "aim_key")) AddFixed(all, claimed, wins, 0x02, "LT", "RMB (LT)");
        }

        for (int i = 0; i < all.Count; i++)
            for (int j = i + 1; j < all.Count; j++)
            {
                Active a = all[i], b = all[j];
                if (a.Pad == b.Pad) continue;
                foreach (int vk in a.Keys)
                {
                    if (!Hits(b.Keys, vk)) continue;
                    if (a.Act != null) Add(found, new Warning { A = a.Act, B = b.Act, Fixed = b.Fixed, Vk = vk, Where = c });
                }
            }

        foreach (Active l in lost)
        {
            bool still = false;
            foreach (Active x in all) if (x.Pad == l.Pad && x.Keys.Count > 0) still = true;
            if (still) continue;
            for (int i = 0; i < scoped; i++)
                foreach (int vk in all[i].Keys)
                    if (Hits(ini.Get(l.Act), vk)) Add(found, new Warning { A = all[i].Act, B = l.Act, Vk = vk, Where = c, Lost = true });
        }
    }

    static bool BoundToMouse(List<Active> all, string key)
    {
        foreach (Active a in all)
            if (a.Act != null && a.Act.Key == key) return a.Keys.Count > 0 && IsMouse(a.Keys[0]);
        return false;
    }

    static void AddFixed(List<Active> all, List<int> claimed, List<int> wins, int vk, string pad, string name)
    {
        if (Hits(claimed, vk) || Hits(wins, vk)) return;
        all.Add(new Active { Fixed = name, Pad = pad, Keys = new List<int> { vk } });
    }

    static void Add(List<Warning> found, Warning w)
    {
        foreach (Warning f in found)
            if (f.A == w.A && f.B == w.B && f.Fixed == w.Fixed && f.Vk == w.Vk && f.Lost == w.Lost) { f.Where |= w.Where; return; }
        found.Add(w);
    }
}

// Janela "Controles": edita o controls.ini. Nada e gravado antes do Salvar.
sealed class ControlsWindow : Window
{
    static readonly Color Amber = Color.FromRgb(251, 191, 36);
    static readonly Color AmberBg = Color.FromArgb(30, 251, 191, 36);
    const int MaxVk = 0xFE;

    readonly bool en, padOnly;
    readonly ControlsIni ini;
    readonly DispatcherTimer gameTimer = new DispatcherTimer();

    readonly ModernDropdown ddProfile, ddCenter;
    readonly TextBlock txtSens, txtAds, txtStatus;
    readonly CheckBox chkInvert, chkDriving, chkMelee;
    readonly AnimatedSegment tabs;
    readonly StackPanel banners, rows;
    readonly ScrollViewer scroll;
    readonly ModernButton btnSave;

    bool loading, gameRunning, saved;

    // Captura: a tecla que esta sendo trocada (index -1 = tecla nova).
    KeyAction armed;
    int armedIndex;
    Border armedChip;
    bool swallowMouseUp;
    Key swallowKeyUp = Key.None;

    public ControlsWindow(string root, bool en, bool padOnly)
    {
        this.en = en;
        this.padOnly = padOnly;
        ini = ControlsIni.Load(root);
        gameRunning = GameRunning();

        Title = T("Controles \u00b7 Teclado e mouse", "Controls \u00b7 Keyboard & mouse");
        Width = 780;
        Height = 664;
        ResizeMode = ResizeMode.NoResize;
        ShowInTaskbar = false;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        Background = UiTheme.B(UiTheme.BgWindow);
        FontFamily = UiTheme.UiFont;
        TextOptions.SetTextFormattingMode(this, TextFormattingMode.Ideal);
        SourceInitialized += delegate { UiTheme.ApplyDarkTitleBar(this); };

        var outer = new DockPanel { LastChildFill = true };

        // Opcoes no topo
        var strip = new StackPanel { Margin = new Thickness(22, 14, 22, 0) };
        var line1 = new StackPanel { Orientation = Orientation.Horizontal };
        ddProfile = new ModernDropdown(34) { Width = 178 };
        ddProfile.Changed += delegate { if (!loading) OnProfile(); };
        line1.Children.Add(Labeled(T("PERFIL", "PROFILE"), ddProfile));
        txtSens = StepValue();
        line1.Children.Add(Labeled(T("SENSIBILIDADE", "SENSITIVITY"), Stepper(txtSens, delegate(int d) { ini.Sensitivity = Step(ini.Sensitivity, d, 0.05, 10.0); })));
        txtAds = StepValue();
        line1.Children.Add(Labeled(T("AO MIRAR (x)", "WHILE AIMING (x)"), Stepper(txtAds, delegate(int d) { ini.AdsSensitivity = Step(ini.AdsSensitivity, d, 0.1, 2.0); })));
        ddCenter = new ModernDropdown(34) { Width = 214 };
        ddCenter.Changed += delegate { if (!loading) { ini.AutoCenter = ddCenter.Selected; Refresh(); } };
        line1.Children.Add(Labeled(T("C\u00c2MERA DO VE\u00cdCULO SE CENTRALIZA", "VEHICLE CAMERA AUTO-CENTER"), ddCenter));
        strip.Children.Add(line1);

        var line2 = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 10, 0, 0) };
        chkInvert = Check(T("Inverter mouse vertical", "Invert vertical look"), delegate(bool on) { ini.SetFlag("invert_y", on); });
        chkDriving = Check(T("Dirigir com o teclado (W/S = acelerar/frear)", "Keyboard driving (W/S = gas/brake)"), delegate(bool on) { ini.KeyboardDriving = on; });
        chkMelee = Check(T("Bot\u00e3o esquerdo soca se desarmado", "Left button punches when unarmed"), delegate(bool on) { ini.SetFlag("lmb_melee", on); });
        line2.Children.Add(chkInvert);
        line2.Children.Add(chkDriving);
        line2.Children.Add(chkMelee);
        strip.Children.Add(line2);

        banners = new StackPanel { Margin = new Thickness(0, 8, 0, 0) };
        strip.Children.Add(banners);

        tabs = new AnimatedSegment(new[]
        {
            new SegmentOption(T("A P\u00e9", "On Foot")), new SegmentOption(T("Combate", "Combat")), new SegmentOption(T("Ve\u00edculo", "Vehicle")),
            new SegmentOption(T("Aeronave", "Aircraft")), new SegmentOption("Menus & Extras")
        }, 0, 40);
        tabs.Margin = new Thickness(0, 4, 0, 8);
        tabs.Changed += delegate { Disarm(); scroll.ScrollToTop(); Refresh(); };
        strip.Children.Add(tabs);
        DockPanel.SetDock(strip, Dock.Top);
        outer.Children.Add(strip);

        // Rodape
        var footer = new Border
        {
            Background = UiTheme.B(UiTheme.BgFooter),
            BorderBrush = UiTheme.B(UiTheme.BorderSubtle),
            BorderThickness = new Thickness(0, 1, 0, 0),
            Padding = new Thickness(22, 10, 22, 14)
        };
        var foot = new StackPanel();
        txtStatus = new TextBlock
        {
            FontSize = 11.5,
            Foreground = UiTheme.B(UiTheme.TextMuted),
            Margin = new Thickness(0, 0, 0, 9),
            TextTrimming = TextTrimming.CharacterEllipsis
        };
        foot.Children.Add(txtStatus);
        var buttons = new Grid();
        buttons.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        buttons.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var left = new StackPanel { Orientation = Orientation.Horizontal };
        left.Children.Add(FootButton(T("Restaurar Classic", "Restore Classic"), T("Volta todas as teclas ao Classic PC (o padr\u00e3o). As op\u00e7\u00f5es acima ficam.", "All keys back to Classic PC (the default). The options above stay."), delegate { ini.UseClassic(); }));
        left.Children.Add(FootButton(T("Restaurar Modern", "Restore Modern"), T("Volta todas as teclas ao layout Modern PC. As op\u00e7\u00f5es acima ficam.", "All keys back to the Modern PC layout. The options above stay."), delegate { ini.UseModern(); }));
        left.Children.Add(FootButton(T("Separar por a\u00e7\u00e3o", "Split by action"),
            T("Classic PC com uma tecla para cada a\u00e7\u00e3o: V soco, R recarregar, Ctrl agachar, Espa\u00e7o pular, Shift correr; no volante F sai, X abaixa, H far\u00f3is. O arrasto de puzzle fica s\u00f3 no Mouse5.",
              "Classic PC with one key per action: V melee, R reload, Ctrl crouch, Space jump, Shift sprint; at the wheel F exits, X ducks, H headlights. The puzzle drag stays on Mouse5 only."),
            delegate { ini.UseSplitTemplate(); }));
        buttons.Children.Add(left);
        var right = new StackPanel { Orientation = Orientation.Horizontal };
        var cancel = new ModernButton(T("Cancelar", "Cancel"), false, 36, 16) { Margin = new Thickness(0, 0, 8, 0) };
        cancel.Clicked += delegate { Close(); };
        btnSave = new ModernButton(T("Salvar", "Save"), true, 36, 24);
        btnSave.Clicked += delegate { SaveAndClose(); };
        right.Children.Add(cancel);
        right.Children.Add(btnSave);
        Grid.SetColumn(right, 1);
        buttons.Children.Add(right);
        foot.Children.Add(buttons);
        footer.Child = foot;
        DockPanel.SetDock(footer, Dock.Bottom);
        outer.Children.Add(footer);

        rows = new StackPanel { Margin = new Thickness(22, 0, 14, 10) };
        scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = rows, Focusable = false };
        try { scroll.Resources.Add(typeof(System.Windows.Controls.Primitives.ScrollBar), XamlReader.Parse(ScrollBarStyle)); } catch (XamlParseException) { }
        outer.Children.Add(scroll);
        Content = outer;

        PreviewKeyDown += OnKeyDown;
        PreviewKeyUp += delegate(object s, KeyEventArgs e)
        {
            // Alt solto nao pode abrir o menu da janela depois de virar uma tecla.
            if (swallowKeyUp != Key.None && RealKey(e) == swallowKeyUp) { e.Handled = true; swallowKeyUp = Key.None; }
        };
        PreviewMouseDown += OnMouseDownPreview;
        PreviewMouseUp += delegate(object s, MouseButtonEventArgs e)
        {
            // O clique que virou tecla nao pode apertar o que esta embaixo dele.
            if (swallowMouseUp) { swallowMouseUp = false; e.Handled = true; }
        };
        Deactivated += delegate { Disarm(); };
        Closing += delegate(object s, System.ComponentModel.CancelEventArgs e)
        {
            if (saved || !ini.Dirty) return;
            MessageBoxResult r = MessageBox.Show(this, T("Descartar as mudan\u00e7as nas teclas?", "Discard the key changes?"), Title, MessageBoxButton.YesNo, MessageBoxImage.Question);
            if (r != MessageBoxResult.Yes) e.Cancel = true;
        };
        gameTimer.Interval = TimeSpan.FromSeconds(1);
        gameTimer.Tick += delegate
        {
            bool now = GameRunning();
            if (now == gameRunning) return;
            gameRunning = now;
            RefreshState();
        };
        gameTimer.Start();
        Closed += delegate { gameTimer.Stop(); };

        Refresh();
    }

    string T(string pt, string english) { return en ? english : pt; }

    static bool GameRunning()
    {
        Process[] p = Process.GetProcessesByName("larp");
        foreach (Process x in p) x.Dispose();
        return p.Length > 0;
    }

    // ---- pecas

    FrameworkElement Labeled(string label, FrameworkElement content)
    {
        var sp = new StackPanel { Margin = new Thickness(0, 0, 14, 0) };
        sp.Children.Add(new TextBlock { Text = label, FontSize = 10, FontWeight = FontWeights.SemiBold, Foreground = UiTheme.B(UiTheme.TextMuted), Margin = new Thickness(1, 0, 0, 5) });
        sp.Children.Add(content);
        return sp;
    }

    static TextBlock StepValue()
    {
        return new TextBlock
        {
            Width = 44,
            TextAlignment = TextAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            FontSize = 13,
            FontWeight = FontWeights.SemiBold,
            Foreground = UiTheme.B(UiTheme.TextPrimary)
        };
    }

    FrameworkElement Stepper(TextBlock value, Action<int> change)
    {
        var sp = new StackPanel { Orientation = Orientation.Horizontal };
        var minus = new ModernButton("\u2212", false, 34, 11);
        minus.Clicked += delegate { Disarm(); change(-1); Refresh(); };
        var plus = new ModernButton("+", false, 34, 11);
        plus.Clicked += delegate { Disarm(); change(1); Refresh(); };
        sp.Children.Add(minus);
        sp.Children.Add(value);
        sp.Children.Add(plus);
        return sp;
    }

    static double Step(double v, int d, double low, double high)
    {
        double step = v > 2.0 || (v == 2.0 && d > 0) ? 0.25 : 0.05;
        return Math.Max(low, Math.Min(high, Math.Round((v + d * step) / 0.05) * 0.05));
    }

    CheckBox Check(string text, Action<bool> change)
    {
        var c = new CheckBox
        {
            Content = text,
            Foreground = UiTheme.B(UiTheme.TextPrimary),
            FontSize = 12,
            Focusable = false,
            VerticalContentAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 0, 18, 0)
        };
        RoutedEventHandler h = delegate { if (loading) return; Disarm(); change(c.IsChecked == true); Refresh(); };
        c.Checked += h;
        c.Unchecked += h;
        return c;
    }

    ModernButton FootButton(string text, string tip, Action act)
    {
        var b = new ModernButton(text, false, 36, 12) { Margin = new Thickness(0, 0, 8, 0), ToolTip = Tip(tip) };
        b.Clicked += delegate { Disarm(); act(); Refresh(); };
        return b;
    }

    static object Tip(string text)
    {
        return new TextBlock { Text = text, TextWrapping = TextWrapping.Wrap, MaxWidth = 340 };
    }

    // ---- tela

    void OnProfile()
    {
        Disarm();
        if (ddProfile.Selected == 0) ini.UseClassic();
        else if (ddProfile.Selected == 1) ini.UseModern();
        else ini.MakeCustom();
        Refresh();
    }

    void Refresh()
    {
        loading = true;
        ddProfile.SetItems(new[] { "Classic PC", "Modern", T("Personalizado", "Custom") }, ini.Profile == "classic" ? 0 : (ini.Profile == "modern" ? 1 : 2));
        ddCenter.SetItems(new[] { T("Sim (padr\u00e3o do jogo)", "On (the game's default)"), T("Auto (1,5 s ap\u00f3s o mouse)", "Auto (1.5 s after the mouse)"), T("N\u00e3o", "Off") }, ini.AutoCenter);
        txtSens.Text = ini.Sensitivity.ToString("0.00", CultureInfo.InvariantCulture);
        txtAds.Text = ini.AdsSensitivity.ToString("0.00", CultureInfo.InvariantCulture);
        chkInvert.IsChecked = ini.Flag("invert_y");
        chkDriving.IsChecked = ini.KeyboardDriving;
        chkMelee.IsChecked = ini.Flag("lmb_melee");
        loading = false;

        List<KeyConflicts.Warning> warnings = KeyConflicts.Find(ini);
        rows.Children.Clear();
        bool? scoped = null;
        foreach (KeyAction a in KeyAction.All)
        {
            if ((int)a.Tab != tabs.Selected) continue;
            if (scoped != a.Scoped)
            {
                scoped = a.Scoped;
                rows.Children.Add(Heading((Tab)tabs.Selected, a.Scoped));
            }
            rows.Children.Add(Row(a, warnings));
        }
        RefreshState(warnings.Count);
    }

    int lastWarnings;
    void RefreshState() { RefreshState(lastWarnings); }

    void RefreshState(int warnings)
    {
        lastWarnings = warnings;
        banners.Children.Clear();
        if (gameRunning)
            banners.Children.Add(Banner(T("O jogo est\u00e1 aberto: feche-o para salvar aqui, ou mude as teclas ao vivo no F10 \u2192 Controls.", "The game is running: close it to save here, or change keys live in F10 \u2192 Controls."), null, null));
        if (padOnly)
            banners.Children.Add(Banner(T("\"S\u00f3 Controle\" est\u00e1 escolhido no Seletor (LARP_KBM=0): estas teclas n\u00e3o valem at\u00e9 voltar para \"Controle + Teclado\".", "\"Controller Only\" is selected in the launcher (LARP_KBM=0): these keys do nothing until you pick \"Pad + Keyboard\"."), null, null));
        if (ini.KbmDisabled)
            banners.Children.Add(Banner(T("O controls.ini est\u00e1 com enabled = 0: teclado e mouse desligados.", "controls.ini has enabled = 0: keyboard and mouse are off."), T("Ligar", "Turn on"), delegate { ini.SetFlag("enabled", true); Refresh(); }));
        if (!ini.KeyboardDriving && tabs.Selected == (int)Tab.Vehicle)
            banners.Children.Add(Banner(T("As teclas de volante s\u00f3 valem com \"Dirigir com o teclado\" ligado.", "The driving keys need \"Keyboard driving\" on."), T("Ligar", "Turn on"), delegate { ini.KeyboardDriving = true; Refresh(); }));

        if (warnings > 0)
        {
            txtStatus.Text = "\u26a0 " + (warnings == 1 ? T("1 aviso de tecla", "1 key warning") : warnings + T(" avisos de teclas", " key warnings")) + "  \u00b7  " + ini.FilePath;
            txtStatus.Foreground = UiTheme.B(Amber);
        }
        else
        {
            txtStatus.Text = T("Clique numa tecla para trocar  \u00b7  ", "Click a key to change it  \u00b7  ") + ini.FilePath;
            txtStatus.Foreground = UiTheme.B(UiTheme.TextMuted);
        }
        bool can = !gameRunning && ini.Dirty;
        btnSave.IsEnabled = can;
        btnSave.Opacity = can ? 1.0 : 0.4;
    }

    FrameworkElement Banner(string text, string action, Action act)
    {
        var dock = new DockPanel { LastChildFill = true };
        if (action != null)
        {
            var link = new TextBlock
            {
                Text = action,
                FontSize = 12,
                FontWeight = FontWeights.SemiBold,
                TextDecorations = TextDecorations.Underline,
                Foreground = UiTheme.B(UiTheme.TextPrimary),
                Cursor = Cursors.Hand,
                Margin = new Thickness(12, 0, 0, 0)
            };
            link.MouseLeftButtonUp += delegate { Disarm(); act(); };
            DockPanel.SetDock(link, Dock.Right);
            dock.Children.Add(link);
        }
        dock.Children.Add(new TextBlock { Text = text, FontSize = 12, TextWrapping = TextWrapping.Wrap, Foreground = UiTheme.B(Amber) });
        return new Border
        {
            CornerRadius = new CornerRadius(9),
            Background = UiTheme.B(AmberBg),
            Padding = new Thickness(12, 6, 12, 7),
            Margin = new Thickness(0, 0, 0, 6),
            Child = dock
        };
    }

    FrameworkElement Heading(Tab tab, bool scoped)
    {
        string text;
        if (scoped)
            text = tab == Tab.Vehicle
                ? T("UMA TECLA S\u00d3 PARA O VE\u00cdCULO  \u00b7  opcional; em cinza, a tecla geral que vale", "VEHICLE-ONLY KEYS  \u00b7  optional; in gray, the general key that applies")
                : T("UMA TECLA S\u00d3 PARA QUANDO EST\u00c1 A P\u00c9  \u00b7  opcional; em cinza, a tecla geral que vale", "ON-FOOT-ONLY KEYS  \u00b7  optional; in gray, the general key that applies");
        else if (tab == Tab.Vehicle) text = T("NO VOLANTE", "AT THE WHEEL");
        else if (tab == Tab.Aircraft) text = T("S\u00d3 NO BANCO DO PILOTO  \u00b7  a fun\u00e7\u00e3o normal da tecla fica de fora ao voar", "PILOT SEAT ONLY  \u00b7  the key's normal action is left out while flying");
        else text = T("TECLAS GERAIS  \u00b7  valem a p\u00e9, no ve\u00edculo e nos menus", "GENERAL KEYS  \u00b7  act on foot, in vehicles and in menus");
        return new TextBlock { Text = text, FontSize = 10.5, FontWeight = FontWeights.SemiBold, Foreground = UiTheme.B(UiTheme.TextMuted), Margin = new Thickness(2, 10, 0, 6) };
    }

    FrameworkElement Row(KeyAction a, List<KeyConflicts.Warning> warnings)
    {
        int[] own = ini.Get(a);
        bool inherited = own == null;
        int[] keys = own ?? ini.Inherited(a);

        var g = new Grid();
        g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        var name = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        var title = new StackPanel { Orientation = Orientation.Horizontal };
        title.Children.Add(new TextBlock { Text = en ? a.En : a.Pt, FontSize = 13, Foreground = UiTheme.B(UiTheme.TextPrimary), VerticalAlignment = VerticalAlignment.Center });
        title.Children.Add(new TextBlock { Text = a.Pad, FontSize = 10.5, Foreground = UiTheme.B(UiTheme.TextMuted), Margin = new Thickness(9, 1, 0, 0), VerticalAlignment = VerticalAlignment.Center });
        name.Children.Add(title);
        foreach (KeyConflicts.Warning w in warnings)
            if (w.A == a || w.B == a)
                name.Children.Add(new TextBlock { Text = "\u26a0 " + w.Describe(a, en), FontSize = 11, Foreground = UiTheme.B(Amber), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 2, 10, 0) });
        g.Children.Add(name);

        var chips = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        if (inherited)
        {
            string text = keys.Length == 0 ? T("sem tecla", "no key") : Names(keys);
            chips.Children.Add(Chip(a, 0, text, true, T("Clique para dar uma tecla s\u00f3 desta a\u00e7\u00e3o aqui.", "Click to give this action a key of its own here.")));
        }
        else
        {
            for (int i = 0; i < keys.Length; i++) chips.Children.Add(Chip(a, i, VkNames.Display(keys[i]), false, null));
            if (keys.Length == 0) chips.Children.Add(Chip(a, -1, T("sem tecla", "no key"), true, null));
            else if (keys.Length < a.Max) chips.Children.Add(Chip(a, -1, "+", true, T("Mais uma tecla", "One more key")));
            if (a.Scoped)
            {
                var back = new TextBlock
                {
                    Text = "\u21ba",
                    FontSize = 15,
                    Foreground = UiTheme.B(UiTheme.TextSecondary),
                    Background = Brushes.Transparent,
                    Cursor = Cursors.Hand,
                    VerticalAlignment = VerticalAlignment.Center,
                    Margin = new Thickness(8, 0, 2, 0),
                    ToolTip = Tip(T("Voltar a usar a tecla geral", "Use the general key again"))
                };
                back.MouseLeftButtonUp += delegate { Disarm(); ini.Set(a, null); Refresh(); };
                chips.Children.Add(back);
            }
        }
        Grid.SetColumn(chips, 1);
        g.Children.Add(chips);

        return new Border
        {
            CornerRadius = new CornerRadius(9),
            Background = UiTheme.B(UiTheme.BgCard),
            Padding = new Thickness(13, 5, 8, 5),
            Margin = new Thickness(0, 0, 0, 4),
            MinHeight = 38,
            Child = g
        };
    }

    static string Names(int[] keys)
    {
        var n = new string[keys.Length];
        for (int i = 0; i < n.Length; i++) n[i] = VkNames.Display(keys[i]);
        return string.Join(", ", n);
    }

    Border Chip(KeyAction a, int index, string text, bool dim, string tip)
    {
        var chip = new Border
        {
            MinWidth = 30,
            Height = 27,
            CornerRadius = new CornerRadius(7),
            Background = UiTheme.B(dim ? UiTheme.BgCard : UiTheme.BgHover),
            BorderBrush = UiTheme.B(dim ? UiTheme.BorderSubtle : UiTheme.BorderHover),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(9, 0, 9, 1),
            Margin = new Thickness(6, 0, 0, 0),
            Cursor = Cursors.Hand,
            Child = new TextBlock
            {
                Text = text,
                FontSize = 12,
                FontWeight = dim ? FontWeights.Normal : FontWeights.SemiBold,
                Foreground = UiTheme.B(dim ? UiTheme.TextMuted : UiTheme.TextPrimary),
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center
            }
        };
        if (tip != null) chip.ToolTip = Tip(tip);
        chip.MouseEnter += delegate { if (chip != armedChip) chip.BorderBrush = UiTheme.B(UiTheme.AccentBorder); };
        chip.MouseLeave += delegate { if (chip != armedChip) chip.BorderBrush = UiTheme.B(dim ? UiTheme.BorderSubtle : UiTheme.BorderHover); };
        // Arma ao soltar o botao, para este mesmo clique nao virar Mouse1.
        chip.MouseLeftButtonUp += delegate { Arm(a, index, chip); };
        return chip;
    }

    // ---- captura

    void Arm(KeyAction a, int index, Border chip)
    {
        armed = a;
        armedIndex = index;
        armedChip = chip;
        chip.Background = UiTheme.B(UiTheme.AccentBg);
        chip.BorderBrush = UiTheme.B(UiTheme.Accent);
        var t = (TextBlock)chip.Child;
        t.Text = T("aperte...", "press...");
        t.Foreground = UiTheme.B(UiTheme.AccentLight);
        txtStatus.Foreground = UiTheme.B(UiTheme.AccentLight);
        txtStatus.Text = T("Aperte a tecla ou o bot\u00e3o do mouse  \u00b7  Esc cancela  \u00b7  Delete deixa sem tecla  \u00b7  bot\u00e3o esquerdo: clique de novo na tecla",
                           "Press a key or mouse button  \u00b7  Esc cancels  \u00b7  Delete clears  \u00b7  left button: click the key again");
    }

    void Disarm()
    {
        if (armed == null) return;
        armed = null;
        armedChip = null;
        Refresh();
    }

    // Alt chega como Key.System; acentos do ABNT2 como tecla morta; com IME, como ImeProcessed.
    static Key RealKey(KeyEventArgs e)
    {
        if (e.Key == Key.System) return e.SystemKey;
        if (e.Key == Key.DeadCharProcessed) return e.DeadCharProcessedKey;
        if (e.Key == Key.ImeProcessed) return e.ImeProcessedKey;
        return e.Key;
    }

    void OnKeyDown(object sender, KeyEventArgs e)
    {
        Key key = RealKey(e);
        if (armed == null)
        {
            if (key == Key.Escape && !e.IsRepeat) { e.Handled = true; Close(); }
            return;
        }
        e.Handled = true;
        if (e.IsRepeat) return;
        swallowKeyUp = key;
        if (key == Key.Escape) { Disarm(); return; }
        if (key == Key.Delete) { Bind(0); return; }
        BindVk(KeyInterop.VirtualKeyFromKey(key));
    }

    void OnMouseDownPreview(object sender, MouseButtonEventArgs e)
    {
        if (armed == null) return;
        e.Handled = true;
        swallowMouseUp = true;
        switch (e.ChangedButton)
        {
            case MouseButton.Left:
                if (armedChip.IsMouseOver) BindVk(0x01);
                else Disarm();
                break;
            case MouseButton.Right: BindVk(0x02); break;
            case MouseButton.Middle: BindVk(0x04); break;
            case MouseButton.XButton1: BindVk(0x05); break;
            case MouseButton.XButton2: BindVk(0x06); break;
        }
    }

    // Por que uma tecla nao pode ser usada, ou null.
    public static string Refusal(int vk, bool en)
    {
        if (vk <= 0 || vk > MaxVk) return en ? "This key cannot be used." : "Esta tecla n\u00e3o pode ser usada.";
        if (vk >= 0x74 && vk <= 0x79) return VkNames.Name(vk) + (en ? " is a Larp hotkey (F5 to F10)." : " \u00e9 um atalho do Larp (F5 a F10).");
        if (vk == 0xDB || vk == 0xDD) return VkNames.Display(vk) + (en ? " adjusts the mouse sensitivity in the game." : " ajusta a sensibilidade do mouse no jogo.");
        if (vk == 0x5B || vk == 0x5C) return en ? "The Windows key cannot be used." : "A tecla Windows n\u00e3o pode ser usada.";
        return null;
    }

    void BindVk(int vk)
    {
        vk = VkNames.Either(vk);
        string refusal = Refusal(vk, en);
        if (refusal != null)
        {
            // Continua esperando outra tecla.
            txtStatus.Text = refusal + T("  Aperte outra, ou Esc para cancelar.", "  Press another, or Esc to cancel.");
            txtStatus.Foreground = UiTheme.B(Amber);
            return;
        }
        Bind(vk);
    }

    // Troca a tecla armada por vk (0 = tira a tecla).
    void Bind(int vk)
    {
        KeyAction a = armed;
        int[] own = ini.Get(a);
        var keys = new List<int>(own ?? new int[0]);
        int at = own == null ? -1 : armedIndex;
        armed = null;
        armedChip = null;
        if (vk == 0)
        {
            if (at >= 0 && at < keys.Count) keys.RemoveAt(at);
        }
        else if (at >= 0 && at < keys.Count)
        {
            if (!keys.Contains(vk)) keys[at] = vk;
            else if (keys[at] != vk) keys.RemoveAt(at);
        }
        else if (!keys.Contains(vk)) keys.Add(vk);

        bool nothing = own != null && keys.Count == own.Length;
        for (int i = 0; nothing && i < own.Length; i++) nothing = own[i] == keys[i];
        if (!nothing) ini.Set(a, keys.ToArray());
        Refresh();
    }

    // ---- salvar

    void SaveAndClose()
    {
        Disarm();
        gameRunning = GameRunning();
        if (gameRunning) { RefreshState(); return; }
        try
        {
            if (ini.ChangedOnDisk())
            {
                MessageBoxResult r = MessageBox.Show(this,
                    T("O controls.ini mudou no disco depois que esta janela abriu. Gravar por cima? (o atual fica em controls.ini.bak)",
                      "controls.ini changed on disk since this window opened. Overwrite it? (the current one stays in controls.ini.bak)"),
                    Title, MessageBoxButton.YesNo, MessageBoxImage.Warning);
                if (r != MessageBoxResult.Yes) return;
            }
            ini.Save();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, T("N\u00e3o foi poss\u00edvel gravar o controls.ini:\n", "Could not write controls.ini:\n") + ex.Message, Title, MessageBoxButton.OK, MessageBoxImage.Error);
            return;
        }
        saved = true;
        DialogResult = true;
    }

    const string ScrollBarStyle =
        "<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation' xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml' TargetType='ScrollBar'>" +
        "<Setter Property='Width' Value='8'/><Setter Property='MinWidth' Value='8'/><Setter Property='Template'><Setter.Value><ControlTemplate TargetType='ScrollBar'>" +
        "<Track x:Name='PART_Track' IsDirectionReversed='True'><Track.Thumb><Thumb><Thumb.Template><ControlTemplate TargetType='Thumb'>" +
        "<Border CornerRadius='4' Background='#FF444D66'/></ControlTemplate></Thumb.Template></Thumb></Track.Thumb></Track>" +
        "</ControlTemplate></Setter.Value></Setter></Style>";
}

// "Larp-Navi Seletor.exe" --test-controls: 0 = tudo certo. Nao abre janela nem toca no controls.ini do usuario.
static class ControlsSelfTest
{
    static int checks;

    static void Check(bool ok, string what)
    {
        checks++;
        if (!ok) throw new Exception(what);
    }

    static void Equal(string got, string want, string what)
    {
        Check(got == want, what + ": got <" + got + ">, want <" + want + ">");
    }

    static ControlsIni Ini(string text) { return ControlsIni.FromBytes("controls.ini", Encoding.UTF8.GetBytes(text)); }

    static string Keys(ControlsIni ini, string key)
    {
        int[] k = ini.Get(KeyAction.Find(key));
        return k == null ? "inherited" : VkNames.Text(k);
    }

    static void Set(ControlsIni ini, string key, params int[] vks) { ini.Set(KeyAction.Find(key), vks); }

    static string Warnings(ControlsIni ini)
    {
        var all = new List<string>();
        foreach (KeyConflicts.Warning w in KeyConflicts.Find(ini)) all.Add(w.A.Key + ": " + w.Describe(w.A, true));
        return string.Join(" | ", all.ToArray());
    }

    public static int Run()
    {
        string dir = Path.Combine(Path.GetTempPath(), "larp-navi-test-controls-" + Process.GetCurrentProcess().Id);
        try
        {
            Names();
            Lines();
            Encodings();
            Profiles();
            Expansion();
            Options();
            Conflicts();
            Files(dir);
            Console.WriteLine("[test-controls] OK (" + checks + " checks)");
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("[test-controls] FAIL: " + ex.Message);
            return 1;
        }
        finally
        {
            try { if (Directory.Exists(dir)) Directory.Delete(dir, true); } catch (IOException) { }
        }
    }

    static void Names()
    {
        for (int vk = 1; vk <= 255; vk++) Check(VkNames.Parse(VkNames.Name(vk)) == vk, "vk name round trip " + vk + " " + VkNames.Name(vk));
        Check(VkNames.Parse("lmb") == 1 && VkNames.Parse(" Page_Up ") == 0 && VkNames.Parse("pgup") == 0x21 && VkNames.Parse("0x45") == 0x45, "vk aliases");
        Check(VkNames.Parse("0x100") == 0 && VkNames.Parse("") == 0, "bad vk names");
        Check(VkNames.ParseKeys("nonsense") == null && VkNames.ParseKeys("None").Length == 0, "none / unknown");
        Equal(VkNames.Text(VkNames.ParseKeys("f, bogus, E, F")), "F, E", "key list");
        Check(VkNames.Overlaps(0x11, 0xA2) && VkNames.Overlaps(0xA3, 0x11) && !VkNames.Overlaps(0xA2, 0xA3) && !VkNames.Overlaps(0x41, 0x42), "modifier sides");
        foreach (int vk in new[] { 0, 0x74, 0x79, 0xDB, 0xDD, 0x5B, 0x5C }) Check(ControlsWindow.Refusal(vk, true) != null, "refused key " + vk);
        foreach (int vk in new[] { 0x73, 0x7A, 0x41, 0x01, 0x12, 0xC1, 0xBA }) Check(ControlsWindow.Refusal(vk, true) == null, "allowed key " + vk);
        foreach (KeyAction a in KeyAction.All)
        {
            Check(VkNames.ParseKeys(a.Modern) != null && (a.Classic == null || VkNames.ParseKeys(a.Classic) != null), "table values of " + a.Key);
            if (a.Scoped) foreach (string from in a.Inherits) Check(!KeyAction.Find(from).Scoped, "inherits of " + a.Key);
        }
    }

    // Comentarios, chaves desconhecidas, fins de linha, repetidas e apelidos.
    static void Lines()
    {
        string text = "; topo\r\n[Controls]\nprofile = custom\r\n  sprint = SPACE   ; pular\r\nmy_mod_key = 1 # fica\nstrange line\r\nmove_up = W";
        ControlsIni ini = Ini(text);
        Equal(ini.ToText(), text, "untouched text");
        Check(!ini.Dirty, "untouched is clean");
        Set(ini, "sprint", 'E', 0x05);
        Set(ini, "foot_reload", 'R');
        string want = "; topo\r\n[Controls]\nprofile = custom\r\n  sprint = E, Mouse4   ; pular\r\nmy_mod_key = 1 # fica\nstrange line\r\nmove_up = W\r\nkeyboard_driving = 0\r\nfoot_reload = R\r\n";
        Equal(ini.ToText(), want, "edit in place");
        Check(ini.Dirty, "edited is dirty");

        ini = Ini("profile=custom\nA = X\nsprint = SPACE\n; a = Z\na = Q\nkeyboard_driving=1\n");
        Equal(Keys(ini, "sprint"), "Q", "alias wins, last line wins");
        Set(ini, "sprint", 'T');
        Equal(ini.ToText(), "profile=custom\nsprint = T\n; a = Z\nkeyboard_driving=1\n", "duplicates and aliases become one line");
        Equal(Keys(ini, "sprint"), "T", "edited value");

        ini = Ini("profile = custom\nkeyboard_driving = 1\njump = bogus\nreload =\nfoot_jump = none\nveh_gas = bogus\n");
        Equal(Keys(ini, "jump"), "Space", "unknown name gives the default");
        Equal(Keys(ini, "reload"), "R", "empty value gives the default");
        Equal(Keys(ini, "foot_jump"), "none", "scoped none");
        Equal(Keys(ini, "veh_gas"), "inherited", "scoped unknown name inherits");
        ini.Set(KeyAction.Find("foot_jump"), null);
        Equal(Keys(ini, "foot_jump"), "inherited", "restored inheritance");
        Check(ini.ToText().IndexOf("foot_jump", StringComparison.Ordinal) < 0, "restored inheritance leaves no line");
    }

    static void Encodings()
    {
        string text = "; op\u00e7\u00e3o\r\nprofile = custom\r\nkeyboard_driving = 1\r\nsprint = E\r\n";
        var forms = new List<byte[]>();
        forms.Add(new UTF8Encoding(false).GetBytes(text));
        foreach (Encoding e in new Encoding[] { new UTF8Encoding(true), Encoding.Unicode, Encoding.BigEndianUnicode })
        {
            byte[] bom = e.GetPreamble(), body = e.GetBytes(text);
            var all = new byte[bom.Length + body.Length];
            bom.CopyTo(all, 0);
            body.CopyTo(all, bom.Length);
            forms.Add(all);
        }
        foreach (byte[] b in forms)
        {
            ControlsIni ini = ControlsIni.FromBytes("controls.ini", b);
            Equal(ini.ToText(), text, "decoded text");
            Equal(Keys(ini, "sprint"), "E", "decoded key");
        }
        byte[] ansi = { (byte)';', 0xE7, (byte)'\n', (byte)'a', (byte)'=', (byte)'E' };
        Equal(Keys(ControlsIni.FromBytes("controls.ini", ansi), "sprint"), "E", "code page file");
    }

    static void Profiles()
    {
        Equal(Ini("").Profile, "classic", "no file");
        Equal(Ini("sensitivity = 2\n").Profile, "classic", "options only");
        Equal(Ini("profile = modern\n").Profile, "modern", "modern by name");
        Equal(Ini("profile = custom\n").Profile, "custom", "custom by name");
        Equal(Ini("sprint = E\n").Profile, "custom", "edited");
        Equal(Ini("profile = classic\nfoot_jump = SPACE\n").Profile, "custom", "scoped key is custom");
        Equal(Ini("sprint = shift\njump = space\n").Profile, "modern", "modern by layout");

        ControlsIni ini = Ini("; x\nsprint = E\nsensitivity = 2\nfoot_melee = V\n");
        ini.UseClassic();
        string classic = ini.ToText();
        Check(classic.StartsWith("; x\nsprint = SPACE\nsensitivity = 2\n", StringComparison.Ordinal), "classic keeps comments and options");
        Check(classic.IndexOf("foot_melee", StringComparison.Ordinal) < 0, "classic drops scoped keys");
        Equal(Ini(classic).Profile, "classic", "written classic");
        Equal(Ini(classic.Replace("profile = classic\n", "")).Profile, "classic", "classic by layout");
        Check(!Ini(classic).KeyboardDriving, "a preset keeps keyboard_driving");
        // Arquivos Classic de versoes antigas.
        string old = classic.Replace("right_stick_drag = R, MOUSE5\n", "").Replace("flight_gear = G\n", "");
        Equal(Ini(old).Profile, "classic", "classic without the later keys");
        Equal(Ini(old.Replace("cover = Q, MOUSE3", "cover = Q").Replace("jump = B", "jump = MOUSE3, B")).Profile, "classic", "classic before the drag update");
        Equal(Ini(classic.Replace("flight_yaw_left = A, NUM7", "flight_yaw_left = Q, NUM7").Replace("flight_yaw_right = D, NUM9", "flight_yaw_right = E, NUM9")
            .Replace("flight_throttle_up = W, NUMADD", "flight_throttle_up = NUMADD").Replace("flight_throttle_down = S, NUMSUBTRACT", "flight_throttle_down = NUMSUBTRACT")
            .Replace("flight_pitch_down = NUM8, I", "flight_pitch_down = W, NUM8").Replace("flight_pitch_up = NUM5, K", "flight_pitch_up = S, NUM5")
            .Replace("flight_roll_left = NUM4, J", "flight_roll_left = A, NUM4").Replace("flight_roll_right = NUM6, L", "flight_roll_right = D, NUM6")).Profile, "classic", "classic with the previous flight keys");
        ini.UseModern();
        Equal(Ini(ini.ToText()).Profile, "modern", "written modern");
        Equal(ini.Option("sensitivity"), "2", "modern keeps options");
    }

    // A primeira tecla trocada num Classic (ou sem arquivo) nao pode mudar as outras.
    static void Expansion()
    {
        foreach (string start in new[] { "", "sensitivity = 1.5\r\n", "profile = classic\r\nkeyboard_driving = 0\r\n", "profile = modern\r\n" })
        {
            ControlsIni ini = Ini(start);
            bool driving = ini.KeyboardDriving;
            var before = new Dictionary<string, string>();
            foreach (KeyAction a in KeyAction.All) before[a.Key] = Keys(ini, a.Key);
            Set(ini, "foot_reload", 'R');
            before["foot_reload"] = "R";
            ControlsIni again = Ini(ini.ToText());
            Equal(again.Profile, "custom", "edited profile from <" + start + ">");
            foreach (KeyAction a in KeyAction.All) Equal(Keys(again, a.Key), before[a.Key], a.Key + " after the edit from <" + start + ">");
            Check(again.Option("keyboard_driving") != null && again.KeyboardDriving == driving, "keyboard_driving kept from <" + start + ">");
        }

        ControlsIni split = Ini("sensitivity = 1.5\nkeyboard_driving = 0\n");
        split.UseSplitTemplate();
        ControlsIni read = Ini(split.ToText());
        Equal(read.Profile, "custom", "split profile");
        Check(read.KeyboardDriving, "split turns keyboard driving on");
        string[,] want =
        {
            { "foot_reload", "R" }, { "foot_melee", "V" }, { "foot_crouch", "Ctrl" }, { "foot_jump", "Space" }, { "foot_sprint", "Shift" }, { "handbrake", "Space" },
            { "veh_duck", "X" }, { "headlights", "H" }, { "horn", "G" }, { "radio_wheel", "Q" }, { "veh_exit", "F" }, { "right_stick_drag", "Mouse5" },
            { "foot_cover", "inherited" }, { "move_up", "W" }, { "flight_gear", "G" }
        };
        for (int i = 0; i < want.GetLength(0); i++) Equal(Keys(read, want[i, 0]), want[i, 1], "split " + want[i, 0]);
        Equal(read.Option("sensitivity"), "1.5", "split keeps options");
    }

    static void Options()
    {
        ControlsIni ini = Ini("profile = classic\nmouse_sensitivity = 2.5 ; rapido\nvehicle_auto_center = pc\nlmb_melee = on\n");
        Check(ini.Sensitivity == 2.5 && ini.AutoCenter == 1 && ini.Flag("lmb_melee") && !ini.Flag("invert_y") && ini.AdsSensitivity == 1.0, "options read");
        ini.Sensitivity = 1.25;
        ini.AutoCenter = 2;
        ini.AdsSensitivity = 0.6;
        Equal(ini.ToText(), "profile = classic\nsensitivity = 1.25 ; rapido\nvehicle_auto_center = 0\nlmb_melee = on\nads_sensitivity = 0.60\n", "options written");
        Equal(ini.Profile, "classic", "options leave the profile");
        Check(Ini("enabled = off\n").KbmDisabled && !Ini("enabled = 1\n").KbmDisabled, "enabled");
    }

    static void Conflicts()
    {
        ControlsIni ini = Ini("");
        Equal(Warnings(ini), "", "classic conflicts");
        ini.UseModern();
        Equal(Warnings(ini), "", "modern conflicts");
        ini.KeyboardDriving = true;
        Equal(Warnings(ini), "", "modern conflicts, keyboard driving");
        ini.UseSplitTemplate();
        Equal(Warnings(ini), "", "split conflicts");
        // A mesma tecla a pe e no volante nao briga; duas a pe sim.
        Set(ini, "veh_duck", 'V');
        Equal(Warnings(ini), "", "same key in two contexts");
        Set(ini, "foot_crouch", 'V');
        Check(Warnings(ini).Contains("V is also \"Melee (unarmed)\" (on foot)") || Warnings(ini).Contains("V is also \"Crouch / Rest\" (on foot)"), "two on-foot actions: " + Warnings(ini));

        ini = Ini("");
        Set(ini, "sprint", '1');
        Check(Warnings(ini).Contains("D-pad Up"), "fixed digit: " + Warnings(ini));
        ini = Ini("");
        Set(ini, "foot_melee", '1', 0x01);
        Equal(Warnings(ini), "", "a scoped key takes the fixed ones");
        ini = Ini("");
        Set(ini, "foot_melee", 'Q', 0x04);
        Check(Warnings(ini).Contains("without a key (on foot)"), "cover lost its keys: " + Warnings(ini));
        ini = Ini("");
        Set(ini, "headlights", 'G');
        Check(Warnings(ini).Contains("G is also \"Horn\" (at the wheel)") || Warnings(ini).Contains("G is also \"Headlights\" (at the wheel)"), "two wheel keys: " + Warnings(ini));
        ini.KeyboardDriving = false;
        Equal(Warnings(ini), "", "wheel keys are off without keyboard driving");
    }

    static void Files(string dir)
    {
        string data = Path.Combine(dir, "data", "7952987A"), bin = Path.Combine(dir, "bin"), name = ControlsIni.FileName;
        Directory.CreateDirectory(data);
        Directory.CreateDirectory(bin);
        string rootFile = Path.Combine(dir, name), dataFile = Path.Combine(data, name), binFile = Path.Combine(bin, name);
        Equal(ControlsIni.Load(dir).FilePath, rootFile, "new file goes to the root");
        File.WriteAllText(binFile, "sprint = B\n");
        Equal(ControlsIni.Load(dir).FilePath, binFile, "bin");
        File.WriteAllText(dataFile, "sprint = D\n");
        Equal(ControlsIni.Load(dir).FilePath, dataFile, "data before bin");
        File.WriteAllText(rootFile, "; op\u00e7\u00e3o\r\nsprint = R\r\n", Encoding.Unicode);
        ControlsIni ini = ControlsIni.Load(dir);
        Equal(ini.FilePath, rootFile, "root first");

        byte[] before = File.ReadAllBytes(rootFile);
        Set(ini, "sprint", 'T');
        Check(!ini.ChangedOnDisk(), "unchanged on disk");
        ini.Save();
        Check(!ini.Dirty && !ini.ChangedOnDisk(), "clean after saving");
        byte[] now = File.ReadAllBytes(rootFile);
        Check(now[0] == (byte)';', "no byte order mark");
        Equal(new UTF8Encoding(false, true).GetString(now), ini.ToText(), "utf-8 on disk");
        Check(Convert.ToBase64String(File.ReadAllBytes(rootFile + ".bak")) == Convert.ToBase64String(before), "backup is the previous file");
        Check(!File.Exists(rootFile + ".new"), "no temporary file left");
        File.AppendAllText(rootFile, "; x\n");
        Check(ini.ChangedOnDisk(), "changed on disk");
        File.Delete(rootFile);
        Check(ini.ChangedOnDisk(), "deleted on disk");
        ini.Save();
        Equal(File.ReadAllText(rootFile), ini.ToText(), "written again");
        Equal(File.ReadAllText(dataFile), "sprint = D\n", "other places untouched");
    }
}
