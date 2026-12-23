@echo off
rem Compila ..\Larp-Navi.exe e "..\Larp-Navi Seletor.exe" com o csc.exe do .NET Framework 4 (vem com o Windows).
setlocal
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
"%CSC%" /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 /win32icon:"%~dp0larp-navi.ico" /r:System.Windows.Forms.dll /out:"%~dp0..\Larp-Navi.exe" "%~dp0LarpNavi.cs" "%~dp0LarpNaviCore.cs"
if errorlevel 1 exit /b %errorlevel%
"%CSC%" /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 /win32icon:"%~dp0larp-navi.ico" /resource:"%~dp0larp-navi.ico",larp-navi.ico /r:System.Windows.Forms.dll /r:System.Drawing.dll /out:"%~dp0..\Larp-Navi Seletor.exe" "%~dp0LarpNaviSeletor.cs" "%~dp0LarpNaviCore.cs" "%~dp0LarpNaviUpdater.cs"
exit /b %errorlevel%
