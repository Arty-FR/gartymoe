// GartyMoE.exe: starts the active version, versions\<current.txt>\runtime\gartymoe-ui.exe.
// The same file with -DINTERPRETER is the Python interpreter of the package, with -DCONSOLE for the command line.
#ifdef INTERPRETER
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#ifdef CONSOLE
int wmain(int argc, wchar_t ** argv) {
    return Py_Main(argc, argv);
}
#else
#include <windows.h>
int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, LPWSTR cmd, int show) {
    (void) h; (void) p; (void) cmd; (void) show;
    return Py_Main(__argc, __wargv);
}
#endif
#else
#include <windows.h>
#include <stdio.h>
#include <wchar.h>

static int fail(const wchar_t * french, const wchar_t * english) {
    MessageBoxW(NULL, PRIMARYLANGID(GetUserDefaultUILanguage()) == LANG_FRENCH ? french : english, L"GartyMoE", MB_ICONERROR);
    return 1;
}

int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, LPWSTR args, int show) {
    (void) h; (void) p; (void) show;
    static wchar_t root[4096], path[4200], exe[4400], cmd[8192];
    DWORD n = GetModuleFileNameW(NULL, root, 4096);
    if (n == 0 || n >= 4096) {
        return fail(L"Chemin d'installation trop long.", L"The installation path is too long.");
    }
    *wcsrchr(root, L'\\') = 0;
    swprintf(path, 4200, L"%ls\\current.txt", root);
    char name[64] = "";
    FILE * f = _wfopen(path, L"rb");
    if (f) {
        size_t len = fread(name, 1, sizeof(name) - 1, f);
        name[len] = 0;
        fclose(f);
    }
    name[strcspn(name, "\r\n ")] = 0;
    if (!name[0] || strspn(name, "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-") != strlen(name)) {
        return fail(L"Le fichier current.txt est absent ou illisible. Extrayez de nouveau l'archive de GartyMoE en entier.",
                    L"The file current.txt is missing or unreadable. Extract the whole archive of GartyMoE again.");
    }
    swprintf(exe, 4400, L"%ls\\versions\\%hs\\runtime\\gartymoe-ui.exe", root, name);
    if (GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES) {
        return fail(L"La version active de GartyMoE est introuvable. Extrayez toute l'archive avant de lancer GartyMoE.exe.",
                    L"The active version of GartyMoE was not found. Extract the whole archive before you start GartyMoE.exe.");
    }
    if (swprintf(cmd, 8192, L"\"%ls\" -m gartymoe ui %ls", exe, args) < 0) {
        return fail(L"Ligne de commande trop longue.", L"The command line is too long.");
    }
    SetEnvironmentVariableW(L"GARTYMOE_ROOT", root);
    STARTUPINFOW si = { sizeof(si) };
    PROCESS_INFORMATION pi;
    if (!CreateProcessW(exe, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) {
        return fail(L"GartyMoE ne peut pas démarrer. Un antivirus bloque peut-être ses fichiers.",
                    L"GartyMoE cannot start. An antivirus may be blocking its files.");
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
#endif
