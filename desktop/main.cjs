const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {app,BrowserWindow,Menu,ipcMain,dialog,shell,safeStorage,nativeTheme,Notification}=require('electron');
const i18n=require('./i18n.cjs');
const {t}=i18n;
const {createGateway,CORE_EXE}=require('./service.cjs');
const {createPieces}=require('./pieces.cjs');
const library=require('./library.cjs');
const libraryUi=require('./library-ui.cjs');
const {createUpdates}=require('./updates.cjs');
const {createProviderViews}=require('./providerView.cjs');
const {createProviderSessions}=require('./providerSession.cjs');
const {startProviderCommands}=require('./providerCommands.cjs');
const {drawCovered}=require('./hiddenPage.cjs');
const {startWorkflowNotifications}=require('./workflowNotifications.cjs');
const root=path.join(__dirname,'..'), entry=path.join(root,'dist','index.html'), libraryWindowEntry=path.join(__dirname,'library-window.html');
const winIcon=path.join(root,'build','icon.ico'), pngIcon=path.join(root,'build','icon.png');
const appIcon=(process.platform==='win32' && fs.existsSync(winIcon)) ? winIcon : pngIcon;
const pieces=createPieces();
let main,updates,gateway,devCloud,websites,commands,workflowNotifications,providerSessions,activeMoveCancel=null;
// The daemon and the interface read the same list.
const providers=new Map(Object.entries(require('../core_daemon/data/websites.json')).map(([id,{label,url,domain}])=>
  [id,{name:label,url,domain,partition:`persist:${id}-studio`}]));
// The account session token and device key, encrypted by the operating system (DPAPI, Keychain, libsecret).
// Without a real OS store (Linux basic_text) the daemon keeps them in an owner-only file instead.
function sealedAccountSecrets(dir){
  if(!safeStorage.isEncryptionAvailable() || safeStorage.getSelectedStorageBackend?.()==='basic_text')return null;
  const file=path.join(dir,'account.sealed');
  return {
    load(){if(!fs.existsSync(file))return null;return safeStorage.decryptString(fs.readFileSync(file));},
    save(text){const tmp=file+'.tmp';fs.writeFileSync(tmp,safeStorage.encryptString(text),{mode:0o600});fs.renameSync(tmp,file);},
  };
}
async function promptLibraryLocation({mode,missingPath,pointerError,configDir,installDir}){
  const theme=nativeTheme.shouldUseDarkColors?'dark':'light';
  let state;
  let currentPath='';
  let isSystemDrive=false;
  let currentFreeBytes=null;
  let currentValidation=null;

  if(mode==='setup'){
    const suggested=library.suggestLibraryPath();
    currentPath=suggested.path;
    isSystemDrive=suggested.isSystemDrive;
    currentValidation=library.validateLibraryPath(currentPath,{installDir,allowExistingLibrary:true});
    currentFreeBytes=currentValidation.freeBytes ?? suggested.freeBytes;
    state=libraryUi.buildSetupState({path:currentPath,freeBytes:currentFreeBytes,isSystemDrive,validation:currentValidation,theme});
  }else{
    currentPath=missingPath || '';
    state=libraryUi.buildMissingState({path:currentPath,errorText:pointerError?libraryUi.pointerDamagedMessage(pointerError):'',theme});
  }

  return await new Promise((resolve)=>{
    let settled=false;
    const win=new BrowserWindow({
      title:state.strings.windowTitle,
      icon:appIcon,
      width:540,
      height:380,
      minWidth:460,
      minHeight:320,
      resizable:true,
      maximizable:false,
      backgroundColor:theme==='light'?'#fffcf7':'#2a2622',
      webPreferences:{preload:path.join(__dirname,'library-preload.cjs'),nodeIntegration:false,contextIsolation:true,sandbox:true},
    });
    win.webContents.setWindowOpenHandler(()=>({action:'deny'}));
    win.webContents.on('will-navigate',event=>event.preventDefault());

    const channels=['getState','chooseFolder','confirm','retry','locateExisting','createNew'];
    function cleanup(result){
      if(settled)return;
      settled=true;
      for(const ch of channels)ipcMain.removeHandler('library-window:'+ch);
      if(!win.isDestroyed())win.close();
      resolve(result);
    }
    function guard(channel,fn){
      ipcMain.handle('library-window:'+channel,async (event,...args)=>{
        if(win.isDestroyed()||event.sender!==win.webContents||event.senderFrame!==win.webContents.mainFrame||event.senderFrame.url!==pathToFileURL(libraryWindowEntry).href){
          throw Error(t('无效的工作区窗口'));
        }
        try{return await fn(...args);}
        catch(err){
          // For example a folder whose library.json is damaged: say so in the window, which stays usable.
          state={...state,errorText:err.message};
          return state;
        }
      });
    }
    guard('getState',()=>state);
    guard('chooseFolder',async()=>{
      const picked=await dialog.showOpenDialog(win,{
        title:libraryUi.dialogTitleChooseLibrary(),
        defaultPath:currentPath || undefined,
        properties:['openDirectory','createDirectory'],
      });
      if(!picked.canceled && picked.filePaths[0]){
        currentPath=picked.filePaths[0];
        isSystemDrive=false;
        currentValidation=library.validateLibraryPath(currentPath,{installDir,allowExistingLibrary:true});
        currentFreeBytes=currentValidation.freeBytes;
        state=libraryUi.buildSetupState({path:currentPath,freeBytes:currentFreeBytes,isSystemDrive,validation:currentValidation,theme});
      }
      return state;
    });
    guard('confirm',()=>{
      currentValidation=library.validateLibraryPath(currentPath,{installDir,allowExistingLibrary:true});
      currentFreeBytes=currentValidation.freeBytes;
      if(!currentValidation.ok){
        state=libraryUi.buildSetupState({path:currentPath,freeBytes:currentFreeBytes,isSystemDrive,validation:currentValidation,theme});
        return state;
      }
      library.ensureLibraryMeta(currentValidation.resolvedPath);
      library.writePointer(configDir,currentValidation.resolvedPath);
      cleanup(currentValidation.resolvedPath);
      return state;
    });
    guard('retry',()=>{
      if(currentPath && fs.existsSync(currentPath) && fs.statSync(currentPath).isDirectory()){
        library.ensureLibraryMeta(currentPath);
        cleanup(currentPath);
        return state;
      }
      state=libraryUi.buildMissingState({path:currentPath,errorText:libraryUi.missingStillNotFoundMessage(),theme});
      return state;
    });
    guard('locateExisting',async()=>{
      const picked=await dialog.showOpenDialog(win,{
        title:libraryUi.dialogTitleLocateLibrary(),
        properties:['openDirectory'],
      });
      if(picked.canceled || !picked.filePaths[0])return state;
      const candidate=picked.filePaths[0];
      if(!library.isExistingLibrary(candidate)){
        state=libraryUi.buildMissingState({path:currentPath,errorText:libraryUi.locateNotALibraryMessage(),theme});
        return state;
      }
      const check=library.validateLibraryPath(candidate,{installDir,allowExistingLibrary:true});
      if(!check.ok){
        state=libraryUi.buildMissingState({path:currentPath,errorText:check.message,theme});
        return state;
      }
      library.ensureLibraryMeta(check.resolvedPath);
      library.writePointer(configDir,check.resolvedPath);
      cleanup(check.resolvedPath);
      return state;
    });
    guard('createNew',async()=>{
      const suggested=library.suggestLibraryPath();
      const picked=await dialog.showOpenDialog(win,{
        title:libraryUi.dialogTitleCreateLibrary(),
        defaultPath:path.dirname(suggested.path),
        properties:['openDirectory','createDirectory'],
      });
      if(picked.canceled || !picked.filePaths[0])return state;
      const check=library.validateLibraryPath(picked.filePaths[0],{installDir,allowExistingLibrary:false});
      if(!check.ok){
        state=libraryUi.buildMissingState({path:currentPath,errorText:check.message,theme});
        return state;
      }
      library.ensureLibraryMeta(check.resolvedPath);
      library.writePointer(configDir,check.resolvedPath);
      cleanup(check.resolvedPath);
      return state;
    });
    win.on('closed',()=>cleanup(null));
    win.loadFile(libraryWindowEntry);
  });
}
async function collectRunningTasks(){
  const tasks=[];
  const res=await gateway.request('/storage/tasks','GET');
  if(!res.ok){
    throw Error(`Failed to query active tasks (${res.status})`);
  }
  const payload=await res.json();
  if(Array.isArray(payload?.activeTasks))tasks.push(...payload.activeTasks);
  return tasks;
}
async function setup(){
  Menu.setApplicationMenu(null);
  const configDir=app.getPath('userData');
  const installDir=app.isPackaged?path.dirname(process.execPath):null;
  let damagedLocale=null;
  i18n.init({userDataDir:configDir,systemLanguages:[...(app.getPreferredSystemLanguages?.()??[]),app.getLocale()],
    onDamaged:file=>{damagedLocale=file;}});
  if(damagedLocale)dialog.showErrorBox(t('AssetStudio · AI 游戏资产工作区'),t('语言设置文件已损坏，本次使用系统语言，可在设置里重新选择。文件：{file}',{file:damagedLocale}));
  // The renderer reports its language with its requests (service.cjs); window titles follow it.
  i18n.onLocaleChange(()=>websites?.retitle());
  let selectedLibraryDir=null;
  const useLauncher=app.isPackaged || process.env.ASSET_STUDIO_FORCE_LAUNCHER==='1';
  if(useLauncher){
    const startup=library.resolveStartupLibrary({configDir,envDataDir:process.env.ASSET_STUDIO_DATA_DIR});
    if(startup.status==='ready'){
      selectedLibraryDir=startup.path;
      library.ensureLibraryMeta(selectedLibraryDir);
    }else{
      selectedLibraryDir=await promptLibraryLocation({mode:startup.status==='missing'?'missing':'setup',missingPath:startup.path,pointerError:startup.error,configDir,installDir});
      if(!selectedLibraryDir){
        app.quit();
        return;
      }
    }
  }
  providerSessions=createProviderSessions({providers,userDataDir:configDir});
  if(!app.isPackaged){
    const devCloudPath=path.join(root,'private','desktop','dev-cloud.cjs');
    if(fs.existsSync(devCloudPath)){
      devCloud=require(devCloudPath).createDevCloud({root,onUrlChange:()=>gateway?.restart()});
      devCloud.start();
    }
  }
  gateway=createGateway({root,resources:app.isPackaged?process.resourcesPath:null,dataDir:selectedLibraryDir,secrets:sealedAccountSecrets(configDir),onSecretError:(err)=>{dialog.showErrorBox(t('AssetStudio · AI 游戏资产工作区'),err instanceof Error?err.message:String(err));},beforeStart:devCloud?()=>devCloud.ready():undefined,logDir:app.getPath('logs')});
  updates=createUpdates({app,configDir:app.getPath('userData'),onChange:s=>main?.webContents.send('studio:update-state',s)});
  websites=createProviderViews({sites:providers,sessions:providerSessions,gateway,tempRoot:app.getPath('temp'),icon:appIcon,parent:()=>main,
    // While the window closes its page goes first, and the windows of the sites, which report that they close, before it.
    send:(channel,value)=>{if(main && !main.isDestroyed() && !main.webContents.isDestroyed())main.webContents.send(channel,value);}});
  function handle(channel,fn){ipcMain.handle('studio:'+channel,(event,...args)=>{
    if(!main||event.sender!==main.webContents||event.senderFrame!==main.webContents.mainFrame||event.senderFrame.url!==pathToFileURL(entry).href)throw Error(t('无效的工作区窗口'));
    return fn(...args);
  });}
  handle('request',async ({route,method,body,sending,contentType,locale,project})=>{
    try{
      const res=await gateway.request(route,method,sending?pieces.body(sending):body?Buffer.from(body):undefined,contentType,undefined,undefined,locale,project);
      return {status:res.status,type:res.headers.get('content-type'),...await pieces.answer(res)};
    }finally{if(sending)pieces.drop(sending);}
  });
  handle('request:open',size=>pieces.open(size));
  handle('request:write',(id,piece)=>pieces.write(id,piece));
  handle('request:end',id=>pieces.end(id));
  handle('request:drop',id=>pieces.drop(id));
  handle('request:next',id=>pieces.next(id));
  handle('request:cancel',id=>pieces.cancel(id));
  const textureEditor = require('./textureEditor.cjs').createTextureEditor({
    choose: async () => (await dialog.showSaveDialog(main, {
      defaultPath: 'texture.png', filters: [{name:'PNG',extensions:['png']}],
    })).filePath,
    open: file => shell.openPath(file),
  });
  handle('texture:start', data => textureEditor.start(data));
  handle('texture:read', id => textureEditor.read(id));
  handle('texture:accept', (id,stamp) => textureEditor.accept(id,stamp));
  handle('texture:stop', id => textureEditor.stop(id));
  app.on('window-all-closed', () => textureEditor.clear());
  handle('openProvider',kind=>websites.open(kind));
  handle('providerSession',kind=>providerSessions.getStatus(kind));
  handle('clearProviderSession',kind=>providerSessions.clear(kind));
  handle('providerWindows',()=>websites.list());
  handle('project',async target=>{if(!['blender','godot','unity','unreal'].includes(target))throw Error(t('请选择目标引擎'));
    const result=await dialog.showOpenDialog(main,{title:t('选择 {target} 工程目录',{target}),properties:['openDirectory']});return result.canceled?null:result.filePaths[0];});
  handle('editorExe',async target=>{if(!['blender','godot','unity','unreal'].includes(target))throw Error(t('请选择外部软件'));
    const filters=process.platform==='win32'?[{name:t('可执行文件'),extensions:['exe']}]:undefined;
    const result=await dialog.showOpenDialog(main,{title:t('选择 {target} 可执行文件',{target:target.toUpperCase()}),properties:['openFile'],filters});
    return result.canceled?null:result.filePaths[0];});
  // The daemon serves the terms on a port and with a token the browser does not have, so they open in a window here.
  handle('openLicenceTerms',async()=>{
    const res=await gateway.request('/public/licence-terms','GET');
    const html=await res.text();
    if(!res.ok)throw Error(t('授权说明无法打开（{status}）',{status:String(res.status)}));
    const win=new BrowserWindow({title:t('授权说明'),icon:appIcon,parent:main,width:860,height:900,autoHideMenuBar:true,
      webPreferences:{nodeIntegration:false,contextIsolation:true,sandbox:true,javascript:false}});
    win.webContents.setWindowOpenHandler(()=>({action:'deny'}));
    win.webContents.on('will-navigate',event=>event.preventDefault());
    await win.loadURL('data:text/html;charset=utf-8,'+encodeURIComponent(html));
  });
  handle('openExternal',async rawUrl=>{
    const parsed=new URL(String(rawUrl||''));
    const allowed=new Set(['www.blender.org','blender.org','godotengine.org','www.godotengine.org','unity.com','www.unity.com','www.unrealengine.com','unrealengine.com']);
    if(parsed.protocol!=='https:' || !allowed.has(parsed.hostname.toLowerCase()))throw Error(t('仅允许打开官方软件下载页'));
    await shell.openExternal(parsed.toString());
    return {ok:true};
  });
  handle('storage:chooseFolder',async()=>{
    const activeTasks=await collectRunningTasks();
    if(activeTasks.length>0){
      return {canceled:false,blocked:true,activeTasks,message:t('当前有任务正在运行，请等待或停止后再更改资产库位置。')};
    }
    const picked=await dialog.showOpenDialog(main,{
      title:t('选择新的资产库位置'),
      defaultPath:path.dirname(gateway.data),
      properties:['openDirectory','createDirectory'],
    });
    if(picked.canceled || !picked.filePaths[0])return {canceled:true};
    const validation=library.validateLibraryPath(picked.filePaths[0],{
      installDir,
      currentLibraryDir:gateway.data,
      allowExistingLibrary:false,
    });
    return {canceled:false,path:validation.resolvedPath,validation,activeTasks:[]};
  });
  handle('storage:openFolder',async()=>{
    const err=await shell.openPath(gateway.data);
    if(err)throw Error(err);
    return {ok:true};
  });
  handle('storage:move',async(targetPath)=>{
    if(activeMoveCancel)return {ok:false,code:'MOVE_IN_PROGRESS',message:t('资产库迁移正在进行中。')};
    let cancelled=false;
    activeMoveCancel=()=>{cancelled=true;};
    const coreExe=app.isPackaged
      ? path.join(process.resourcesPath,'core',CORE_EXE)
      : path.join(root,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python');
    const coreArgs=app.isPackaged?[]:['-m','core_daemon'];
    try{
      return await library.moveLibrary({
        fromDir:gateway.data,
        toDir:targetPath,
        configDir,
        installDir,
        coreExe,
        coreArgs,
        getActiveTasks:collectRunningTasks,
        isCancelled:()=>cancelled,
        stopDaemon:async()=>{
          commands?.stop();
          workflowNotifications?.stop();
          await gateway.stop();
        },
        startDaemon:async(nextDir)=>{
          gateway.setDataDir(nextDir);
          await gateway.ensureStarted();
          commands=startCommands();
          workflowNotifications=startWorkflowNotifs();
        },
        onProgress:(event)=>{
          main?.webContents.send('studio:storage-move-progress',event);
        },
      });
    }finally{
      activeMoveCancel=null;
    }
  });
  handle('storage:cancelMove',()=>{
    activeMoveCancel?.();
    return {ok:true};
  });
  handle('update',async(action,url)=>{if(action==='state')return updates.getState();if(action==='configure')return updates.configure(url);
    if(action==='check')return updates.check();if(action==='install')return updates.install();throw Error(t('未知更新操作'));});
  openStudio();
  commands=startCommands();
  workflowNotifications=startWorkflowNotifs();
}
function openWorkflowRun(target){
  const send=win=>{if(win && !win.isDestroyed())win.webContents.send('studio:workflow-open',target);};
  if(!main || main.isDestroyed()){
    openStudio();
    const win=main;
    win.show();
    win.focus();
    win.webContents.once('did-finish-load',()=>send(win));
    return;
  }
  if(main.webContents.isLoading()){
    const win=main;
    win.webContents.once('did-finish-load',()=>send(win));
    return;
  }
  send(main);
}
function startCommands(){return startProviderCommands({gateway,run:websites.run,available:()=>Boolean(main)});}
function startWorkflowNotifs(){
  return startWorkflowNotifications({
    gateway,
    Notification,
    getWindow:()=>main,
    openRun:openWorkflowRun,
    isSupported:()=>Notification.isSupported(),
    onError:(err)=>{dialog.showErrorBox(t('AssetStudio · AI 游戏资产工作区'),err instanceof Error?err.message:String(err));},
  });
}
function openStudio(){
  main=new BrowserWindow({title:t('AssetStudio · AI 游戏资产工作区'),icon:appIcon,width:1520,height:960,minWidth:840,minHeight:600,backgroundColor:'#101518',
    webPreferences:{preload:path.join(__dirname,'preload.cjs'),nodeIntegration:false,contextIsolation:true,sandbox:true}});
  main.webContents.setWindowOpenHandler(()=>({action:'deny'}));main.webContents.on('will-navigate',event=>event.preventDefault());
  websites.leave(false);
  main.on('close',()=>websites.leave(true));
  main.on('closed',()=>{main=null;pieces.clear();});
  main.webContents.on('did-start-navigation',({isMainFrame,isSameDocument})=>{if(isMainFrame && !isSameDocument)pieces.clear();});
  main.loadFile(entry);
  workflowNotifications?.syncWindow?.();
}
// Match build/electron-builder.cjs appId so Windows shows native toast notifications.
if(process.platform==='win32')app.setAppUserModelId('studio.openasset.studio');
drawCovered(app);
app.whenReady().then(setup).catch(err=>{
  // Without this the process would stay in the background with no window and no message.
  dialog.showErrorBox(t('AssetStudio 无法启动'),err instanceof Error?err.message:String(err));
  process.exitCode=1;
  app.quit();
});
app.on('activate',()=>{if(gateway&&!main)openStudio();});
app.once('before-quit',()=>{
  websites?.leave(true);
  commands?.stop();
  workflowNotifications?.stop();
  updates?.dispose();
  gateway?.close();
  devCloud?.close();
});
let flushingQuit=false;
async function flushBeforeExit(event){
  if(!providerSessions)return;
  event.preventDefault();
  if(flushingQuit)return;
  flushingQuit=true;
  let timer;
  try{
    await Promise.race([
      providerSessions.flushAll(),
      new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error('Provider flush timed out')),2500);}),
    ]);
  }catch{
    console.warn('Provider storage flush did not finish before exit');
  }finally{
    clearTimeout(timer);
    app.off('will-quit',flushBeforeExit);
    app.quit();
  }
}
app.on('will-quit',flushBeforeExit);
app.on('window-all-closed',()=>{if(process.platform!=='darwin')app.quit();});
