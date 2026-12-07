; Lip Recorder installer and uninstaller hooks (electron-builder NSIS).
;
; Rules:
;  - The installer is per user. Nothing here needs administrator rights.
;  - Uninstall removes the app, its shortcuts (handled by the template) and the downloaded
;    engine folder (about 1.5 GB, downloadable again).
;  - User data in %APPDATA%\lip-recorder (recordings, profiles, trained models, settings,
;    logs) is KEPT. An interactive uninstall asks once, with No as the default. A silent
;    uninstall (/S) always keeps it.
;  - An in-place update runs the old uninstaller with --updated. That never removes the
;    engine or the data.
;
; LR_DATA_NAME and LR_ENGINE_NAME are overridable so a test build can use sandbox folders
; (see build/installer-test.nsh). Production builds use the defaults below.

!ifndef LR_DATA_NAME
  !define LR_DATA_NAME "lip-recorder"
!endif
!ifndef LR_ENGINE_NAME
  !define LR_ENGINE_NAME "lip-recorder-engine"
!endif

!macro customInstall
  ; Nothing extra. Shortcuts and the uninstall entry come from the template.
!macroend

; Stop every process that runs from the folder _DIR (path prefix, with trailing backslash).
; Graceful first, then forced after 3 seconds. Only processes from this app's folders match, so
; other programs are never touched.
!macro LR_STOP_RUNNING_IN _DIR
  nsExec::Exec `"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -C "$$p = @(Get-CimInstance -ClassName Win32_Process | ? {$$_.Path -and $$_.Path.StartsWith('${_DIR}\', 'CurrentCultureIgnoreCase')}); $$p | % { Stop-Process -Id $$_.ProcessId -ErrorAction SilentlyContinue }; Start-Sleep -Seconds 3; $$p | % { Stop-Process -Id $$_.ProcessId -Force -ErrorAction SilentlyContinue }"`
  Pop $0
!macroend

!macro customUnInstall
  ; Engine and data live in the per-user profile, so always resolve them for the current user.
  SetShellVarContext current

  ; The app and its workers must not be running, or their files stay locked. This also runs for
  ; in-place updates. electron-builder's own check can miss processes started outside the app.
  !insertmacro LR_STOP_RUNNING_IN "$INSTDIR"

  ${ifNot} ${isUpdated}
    ; Remove the downloaded engine (its workers are stopped first).
    !insertmacro LR_STOP_RUNNING_IN "$LOCALAPPDATA\${LR_ENGINE_NAME}"
    RMDir /r "$LOCALAPPDATA\${LR_ENGINE_NAME}"

    ${ifNot} ${Silent}
      MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 \
        "Also delete your recordings, profiles, trained models, settings and logs?$\r$\n$\r$\nThey are in:$\r$\n$APPDATA\${LR_DATA_NAME}$\r$\n$\r$\nThis cannot be undone. Choose No (the default) to keep them." \
        IDNO keepData
      RMDir /r "$APPDATA\${LR_DATA_NAME}"
      keepData:
    ${endIf}
  ${endIf}
!macroend
