; Custom messages for the Lip Recorder installer and uninstaller.
; Rule: uninstalling the app NEVER deletes recordings unless the user explicitly says yes.

!macro customInstall
  ; nothing extra: per-user install, no admin rights, shortcuts are created by the template
!macroend

!macro customUnInstall
  ${ifNot} ${Silent}
    MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 \
      "Lip Recorder has been removed.$\r$\n$\r$\nYour recordings, profiles and trained models are stored separately and are still on this PC.$\r$\n$\r$\nDelete them too? This cannot be undone." \
      IDNO keepData
    RMDir /r "$APPDATA\${PRODUCT_FILENAME}"
    keepData:
  ${endIf}
!macroend
