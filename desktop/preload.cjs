const {contextBridge,ipcRenderer}=require('electron');
const listen=(name,fn)=>{const cb=(_e,value)=>fn(value);ipcRenderer.on(name,cb);return ()=>ipcRenderer.removeListener(name,cb);};
// A click on a notification can open a new window: keep the target until the page has asked for it.
let workflowTarget=null,workflowListeners=0;
ipcRenderer.on('studio:workflow-open',(_e,value)=>{if(!workflowListeners)workflowTarget=value;});
const onWorkflowOpen=fn=>{
  const off=listen('studio:workflow-open',fn);workflowListeners++;
  if(workflowTarget){const value=workflowTarget;workflowTarget=null;queueMicrotask(()=>fn(value));}
  let live=true;return ()=>{if(live){live=false;workflowListeners--;off();}};
};
contextBridge.exposeInMainWorld('assetStudio',{
  request:(request)=>ipcRenderer.invoke('studio:request',request),
  body:{
    open:size=>ipcRenderer.invoke('studio:request:open',size),
    write:(id,piece)=>ipcRenderer.invoke('studio:request:write',id,piece),
    end:id=>ipcRenderer.invoke('studio:request:end',id),
    drop:id=>ipcRenderer.invoke('studio:request:drop',id),
    next:id=>ipcRenderer.invoke('studio:request:next',id),
    cancel:id=>ipcRenderer.invoke('studio:request:cancel',id),
  },
  openProvider:kind=>ipcRenderer.invoke('studio:openProvider',kind),
  getProviderSession:kind=>ipcRenderer.invoke('studio:providerSession',kind),
  clearProviderSession:kind=>ipcRenderer.invoke('studio:clearProviderSession',kind),
  chooseProject:(target)=>ipcRenderer.invoke('studio:project',target),
  chooseEditorExe:(target)=>ipcRenderer.invoke('studio:editorExe',target),
  openLicenceTerms:()=>ipcRenderer.invoke('studio:openLicenceTerms'),
  openExternal:(url)=>ipcRenderer.invoke('studio:openExternal',url),
  textureEditor:{
    start:data=>ipcRenderer.invoke('studio:texture:start',data),
    read:id=>ipcRenderer.invoke('studio:texture:read',id),
    accept:(id,stamp)=>ipcRenderer.invoke('studio:texture:accept',id,stamp),
    stop:id=>ipcRenderer.invoke('studio:texture:stop',id),
  },
  onAsset:fn=>listen('studio:asset',fn),
  onWorkflowOpen,
  storage:{
    chooseFolder:()=>ipcRenderer.invoke('studio:storage:chooseFolder'),
    openFolder:()=>ipcRenderer.invoke('studio:storage:openFolder'),
    move:(targetPath)=>ipcRenderer.invoke('studio:storage:move',targetPath),
    cancelMove:()=>ipcRenderer.invoke('studio:storage:cancelMove'),
    onMoveProgress:fn=>listen('studio:storage-move-progress',fn),
  },
  providerWindows:{
    getState:()=>ipcRenderer.invoke('studio:providerWindows'),
    onChange:fn=>listen('studio:provider-windows',fn),
  },
  updates:{
    getState:()=>ipcRenderer.invoke('studio:update','state'),
    configure:url=>ipcRenderer.invoke('studio:update','configure',url),
    check:()=>ipcRenderer.invoke('studio:update','check'),
    install:()=>ipcRenderer.invoke('studio:update','install'),
    onChange:fn=>listen('studio:update-state',fn)
  }
});
