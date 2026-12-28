; Installer of GartyMoE for Windows, made with Inno Setup 7 from the folder that build_windows.py leaves in dist\GartyMoE.
;
;   ISCC.exe /DAppVersion=<version> packaging\gartymoe.iss
;
; Installed for the current user, without administrator rights: the "Versions..." button of GartyMoE must be able to write in the folder.
; The versions that this button added are removed with the program. The data of the user stays, unless the user says otherwise.

#ifndef AppVersion
  #error AppVersion is missing: /DAppVersion=<version>
#endif
#define Source "..\dist\GartyMoE"
#if !FileExists(AddBackslash(SourcePath) + Source + "\versions\" + AppVersion + "\SHA256SUMS")
  #error This version is not in dist\GartyMoE: run build_windows.py first
#endif

[Setup]
AppId={{6E0B7C54-3B0E-4B52-9D0C-0C6C5F2B7A41}
AppName=GartyMoE
AppVersion={#AppVersion}
AppVerName=GartyMoE {#AppVersion}
AppPublisher=arty
AppPublisherURL=https://github.com/Arty-FR/gartymoe
AppSupportURL=https://github.com/Arty-FR/gartymoe/issues
AppUpdatesURL=https://github.com/Arty-FR/gartymoe/releases
VersionInfoVersion={#Copy(AppVersion, 1, Pos("-", AppVersion + "-") - 1)}
PrivilegesRequired=lowest
DefaultDirName={autopf}\GartyMoE
DisableProgramGroupPage=yes
DisableDirPage=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Compression=lzma2/max
SolidCompression=yes
SetupIconFile=..\dist\work\gartymoe.ico
UninstallDisplayIcon={app}\GartyMoE.exe
OutputDir=..\dist
OutputBaseFilename=GartyMoE-{#AppVersion}-windows-x64-cuda-setup
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"

[CustomMessages]
en.InUse=GartyMoE or its server is still running.%n%nClose them, then click Retry.
fr.InUse=GartyMoE ou son serveur est encore ouvert.%n%nFermez-les, puis cliquez sur Réessayer.
en.KeepData=Also delete your profiles, settings and measured results?%n%n%1%n%nYour models are never deleted. Choose No if you plan to install GartyMoE again, or if you use another copy of it.
fr.KeepData=Effacer aussi vos profils, vos réglages et vos résultats de mesure ?%n%n%1%n%nVos modèles ne sont jamais effacés. Choisissez Non si vous comptez réinstaller GartyMoE, ou si vous en utilisez une autre copie.
en.HasModels=This folder contains GGUF models: it is kept.%n%n%1
fr.HasModels=Ce dossier contient des modèles GGUF : il est conservé.%n%n%1
en.Firewall=Also remove the rule that GartyMoE added to the Windows firewall for the local network?%n%nWindows will ask for an authorization. Choose No if you use another copy of GartyMoE.
fr.Firewall=Retirer aussi la règle que GartyMoE a ajoutée au pare-feu de Windows pour le réseau local ?%n%nWindows demandera une autorisation. Choisissez Non si vous utilisez une autre copie de GartyMoE.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"

[Files]
Source: "{#Source}\versions\{#AppVersion}\*"; DestDir: "{app}\versions\{#AppVersion}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "{#Source}\GartyMoE.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Source}\gartymoe.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Source}\current.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\GartyMoE"; Filename: "{app}\GartyMoE.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\GartyMoE"; Filename: "{app}\GartyMoE.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\GartyMoE.exe"; Description: "{cm:LaunchProgram,GartyMoE}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{app}\current.tmp"

[Code]
const
  RULES = 'SYSTEM\CurrentControlSet\Services\SharedAccess\Parameters\FirewallPolicy\FirewallRules';

{ Windows refuses to write in a program that runs. }
function InUse(const FileName: String): Boolean;
var
  S: TFileStream;
begin
  Result := False;
  if FileExists(FileName) then
    try
      S := TFileStream.Create(FileName, fmOpenReadWrite);
      S.Free;
    except
      Result := True;
    end;
end;

{ One pass over the versions of GartyMoE, recognized by their list of files. Anything else in the folder is left alone. }
function Versions(const Delete: Boolean): Boolean;
var
  R: TFindRec;
  Base, Folder: String;
begin
  Result := False;
  Base := ExpandConstant('{app}\versions');
  if FindFirst(Base + '\*', R) then
  try
    repeat
      Folder := Base + '\' + R.Name;
      if (R.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0) and (R.Name <> '.') and (R.Name <> '..') and FileExists(Folder + '\SHA256SUMS') then
        if Delete then
          DelTree(Folder, True, True, True)
        else if InUse(Folder + '\runtime\gartymoe-ui.exe') or InUse(Folder + '\engine\llama-server.exe') then
          Result := True;
    until not FindNext(R);
  finally
    FindClose(R);
  end;
end;

function HasModels(const Folder: String): Boolean;
var
  R: TFindRec;
begin
  Result := False;
  if FindFirst(Folder + '\*', R) then
  try
    repeat
      if R.Attributes and FILE_ATTRIBUTE_DIRECTORY = 0 then
        Result := CompareText(ExtractFileExt(R.Name), '.gguf') = 0
      else if (R.Name <> '.') and (R.Name <> '..') and (R.Attributes and $400 = 0) then
        Result := HasModels(Folder + '\' + R.Name);
    until Result or not FindNext(R);
  finally
    FindClose(R);
  end;
end;

function HasRule: Boolean;
var
  Names: TArrayOfString;
  I: Integer;
  Value: String;
begin
  Result := False;
  if RegGetValueNames(HKLM, RULES, Names) then
    for I := 0 to GetArrayLength(Names) - 1 do
      if RegQueryStringValue(HKLM, RULES, Names[I], Value) and (Pos('|Name=GartyMoE|', Value) > 0) then
        Result := True;
end;

{ "Open with Windows", only if it opens this copy. }
procedure ForgetStartup;
var
  Value: String;
begin
  if RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Run', 'GartyMoE', Value) then
    if Pos(Lowercase(ExpandConstant('"{app}\GartyMoE.exe"')), Lowercase(Value)) = 1 then
      RegDeleteValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Run', 'GartyMoE');
end;

function InitializeUninstall: Boolean;
begin
  Result := True;
  while Result and Versions(False) do
    Result := SuppressibleMsgBox(CustomMessage('InUse'), mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  Data: String;
  Code: Integer;
begin
  if Step = usUninstall then
  begin
    ForgetStartup;
    Versions(True);
  end;
  if Step <> usPostUninstall then
    Exit;
  RemoveDir(ExpandConstant('{app}\versions'));
  RemoveDir(ExpandConstant('{app}'));
  Data := ExpandConstant('{localappdata}\GartyMoE');
  if DirExists(Data) then
    if SuppressibleMsgBox(FmtMessage(CustomMessage('KeepData'), [Data]), mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      if HasModels(Data) then
        SuppressibleMsgBox(FmtMessage(CustomMessage('HasModels'), [Data]), mbInformation, MB_OK, IDOK)
      else
        DelTree(Data, True, True, True);
  if HasRule then
    if SuppressibleMsgBox(CustomMessage('Firewall'), mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      ShellExec('runas', ExpandConstant('{sys}\netsh.exe'), 'advfirewall firewall delete rule name="GartyMoE"', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;
