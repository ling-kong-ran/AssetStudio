'use strict';
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('libraryWindow', {
  getState: () => ipcRenderer.invoke('library-window:getState'),
  chooseFolder: () => ipcRenderer.invoke('library-window:chooseFolder'),
  confirm: () => ipcRenderer.invoke('library-window:confirm'),
  retry: () => ipcRenderer.invoke('library-window:retry'),
  locateExisting: () => ipcRenderer.invoke('library-window:locateExisting'),
  createNew: () => ipcRenderer.invoke('library-window:createNew'),
  onState: (fn) => {
    const cb = (_event, state) => fn(state);
    ipcRenderer.on('library-window:state', cb);
    return () => ipcRenderer.removeListener('library-window:state', cb);
  },
});
