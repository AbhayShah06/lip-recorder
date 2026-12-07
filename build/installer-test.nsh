; Test-only overrides for tools/test-installer.ps1. Not used for the release build.
; Sandbox folder names, so a test install and uninstall can never touch the real
; %APPDATA%\lip-recorder or %LOCALAPPDATA%\lip-recorder-engine.
!define LR_DATA_NAME "lip-recorder-installtest"
!define LR_ENGINE_NAME "lip-recorder-installtest-engine"
!include "${__FILEDIR__}\installer.nsh"
