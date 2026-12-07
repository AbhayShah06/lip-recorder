const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('live', {
  onEvent: (cb) => ipcRenderer.on('live:event', (_e, m) => cb(m)),
  cmd: (c) => ipcRenderer.send('live:cmd', c),
});
