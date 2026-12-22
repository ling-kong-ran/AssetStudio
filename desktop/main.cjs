const fs=require('node:fs');
const path=require('node:path');
const {randomUUID}=require('node:crypto');
const {pathToFileURL}=require('node:url');
const {app,BrowserWindow,WebContentsView,Menu,ipcMain,dialog,session,shell,safeStorage,nativeTheme,Notification}=require('electron');
const i18n=require('./i18n.cjs');
const {t}=i18n;
const {createGateway,CORE_EXE}=require('./service.cjs');
const library=require('./library.cjs');
const libraryUi=require('./library-ui.cjs');
const {createUpdates}=require('./updates.cjs');
const {createWebProviderDriver}=require('./webProviderDriver.cjs');
const {createProviderBrowserUse}=require('./providerBrowserUse.cjs');
const {createProviderDownloads}=require('./providerDownloads.cjs');
const {createProviderSessions,isProviderCookieDomain}=require('./providerSession.cjs');
const {startProviderCommands}=require('./providerCommands.cjs');
const {createProviderDock}=require('./providerDock.cjs');
const {drawCovered,keepPainting}=require('./hiddenPage.cjs');
const {startWorkflowNotifications}=require('./workflowNotifications.cjs');
const root=path.join(__dirname,'..'), entry=path.join(root,'dist','index.html'), libraryWindowEntry=path.join(__dirname,'library-window.html');
const winIcon=path.join(root,'build','icon.ico'), pngIcon=path.join(root,'build','icon.png');
const appIcon=(process.platform==='win32' && fs.existsSync(winIcon)) ? winIcon : pngIcon;
let main,updates,gateway,devCloud,driver,browserUse,commands,workflowNotifications,providerSessions,activeMoveCancel=null;
const providers=new Map([
  ['tripo',{name:'Tripo Studio',url:'https://studio.tripo3d.ai/',domain:'tripo3d.ai',partition:'persist:tripo-studio'}],
  ['meshy',{name:'Meshy',url:'https://app.meshy.ai/',domain:'meshy.ai',partition:'persist:meshy-studio'}],
]);
const providerWindows=new Map();
const dock=createProviderDock({windows:providerWindows,providers,
  busy:kind=>Boolean(driver?.getAutomationState().some(state=>state.provider===kind)),
  send:list=>{if(main && !main.isDestroyed())main.webContents.send('studio:provider-windows',list);},
  alert:askForHelp});
const oauthHosts=new Set(['accounts.google.com','appleid.apple.com','discord.com','github.com','login.microsoftonline.com','login.live.com']);
const modelCdnPattern=/(?:^|\.)(?:tripo3d\.ai|tripo3d\.com|tripo3d\.cn|meshy\.ai|amazonaws\.com|cloudfront\.net|r2\.cloudflarestorage\.com|storage\.googleapis\.com|aliyuncs\.com)$/i;
function isModelDownloadUrl(raw){
  try {
    const url=new URL(raw);
    if(url.protocol==='blob:')return true;
    if(url.protocol!=='https:' || url.username || url.password || url.port)return false;
    const text=(url.pathname+'?'+url.search).toLowerCase();
    const looksLikeModel=/\.(?:glb|gltf|fbx|obj|zip)(?:[?&#]|$)/.test(text) || /content-disposition=attachment/i.test(text);
    return looksLikeModel && modelCdnPattern.test(url.hostname);
  }catch{return false;}
}
function allowed(raw,domain){
  try {
    const url=new URL(raw);
    return url.protocol==='https:' && !url.username && !url.password && !url.port &&
      (url.hostname===domain || url.hostname.endsWith('.'+domain) || oauthHosts.has(url.hostname));
  }catch{return false;}
}
function guardProviderNavigation(wc,kind,parent,authPopups,loginRoutes){
  const config=providers.get(kind);
  const guard=event=>{if(!allowed(event.url,config.domain) && !isModelDownloadUrl(event.url))event.preventDefault();};
  wc.on('will-navigate',guard);
  wc.on('will-redirect',guard);
  // A provider callback can store tokens in localStorage without changing a
  // cookie. Include committed provider navigations in the same debounced flush.
  function onCommit(raw){
    if(URL.canParse(raw) && isProviderCookieDomain(new URL(raw).hostname,config.domain))providerSessions.scheduleFlush(kind);
  }
  wc.on('did-navigate',(_event,url)=>onCommit(url));
  wc.on('did-navigate-in-page',(_event,url,isMainFrame)=>{if(isMainFrame)onCommit(url);});
  wc.setWindowOpenHandler(({url})=>{
    if(isModelDownloadUrl(url)){
      wc.downloadURL(url);
      return {action:'deny'};
    }
    if(!allowed(url,config.domain))return {action:'deny'};
    return {action:'allow',overrideBrowserWindowOptions:{parent,webPreferences:{
      partition:config.partition,sandbox:true,contextIsolation:true,nodeIntegration:false,
    }}};
  });
  wc.on('did-create-window',(child,details)=>{
    // Some OAuth popups signal completion to their opener and close without
    // navigating it. Observe only navigation metadata and the close event.
    const markAuth=raw=>{
      if(!URL.canParse(raw))return;
      const url=new URL(raw);
      if(authPopups.has(parent) || oauthHosts.has(url.hostname) || loginRoutes.some(rule=>rule.test(url.href))){
        authPopups.add(child);
      }
    };
    markAuth(details.url);
    const childContents=child.webContents;
    childContents.on('will-navigate',event=>markAuth(event.url));
    childContents.on('will-redirect',event=>markAuth(event.url));
    childContents.on('did-start-navigation',event=>{if(event.isMainFrame)markAuth(event.url);});
    child.once('closed',()=>{
      if(authPopups.delete(child))providerSessions.scheduleFlush(kind);
    });
    guardProviderNavigation(childContents,kind,child,authPopups,loginRoutes);
  });
}
function providerTitle(config){return t('{name} · 导出 GLB 后自动加入资产库',{name:config.name});}
function getProviderView(kind){
  const config=providers.get(kind);
  if(!config)throw Error(t('未知模型供应商'));
  const existing=providerWindows.get(kind);
  if(existing && !existing.window.isDestroyed())return existing.view;
  const title=providerTitle(config);
  const provider=new BrowserWindow({parent:main || undefined,show:false,skipTaskbar:true,title,icon:appIcon,width:1220,height:840,backgroundColor:'#121515',webPreferences:{sandbox:true,contextIsolation:true,nodeIntegration:false}});
  const view=new WebContentsView({webPreferences:{partition:config.partition,sandbox:true,contextIsolation:true,nodeIntegration:false,backgroundThrottling:false}});
  const authPopups=new Set();
  const loginRoutes=require('./providerSelectors.json')[kind].authWall.urlPatterns.map(pattern=>new RegExp(pattern,'i'));
  view.hasAuthPopup=()=>authPopups.size>0;
  const record={window:provider,view,title,authPopups,page:keepPainting(provider,view.webContents)};
  providerWindows.set(kind,record);
  dock.watch(kind,record);
  const wc=view.webContents;
  provider.contentView.addChildView(view);
  function fit(){const [width,height]=provider.getContentSize();view.setBounds({x:0,y:0,width,height});}
  fit();provider.on('resize',fit);
  guardProviderNavigation(wc,kind,provider,authPopups,loginRoutes);
  provider.on('closed',()=>{
    if(providerWindows.get(kind)===record)providerWindows.delete(kind);
    if(!wc.isDestroyed()) wc.close();
    providerSessions.flush(kind).catch(()=>console.warn('Could not flush provider storage on close:',kind));
  });
  record.ready=wc.loadURL(config.url);
  // Automation observes navigation on its own deadline, including view closure.
  record.ready.catch(error=>{
    if(error.code!=='ERR_ABORTED' && !provider.isDestroyed())provider.close();
  });
  return view;
}
function showProviderWindow(kind){
  const record=providerWindows.get(kind);
  if(!record || record.window.isDestroyed())throw Error(t('供应商窗口已关闭'));
  record.page.restore();
  if(record.window.isMinimized())record.window.restore();
  record.window.show();
  dock.changed();
  const loginWindow=Array.from(record.authPopups).at(-1);
  const target=loginWindow || record.window;
  if(loginWindow){
    if(loginWindow.isMinimized())loginWindow.restore();
    loginWindow.show();
  }
  target.focus();
  (loginWindow?.webContents || record.view.webContents).focus();
}
let helpNotice=null;
// The icon in the workspace shows it too; the notification is for a user who is in another program.
function askForHelp(kind,message){
  if(!main || main.isDestroyed() || main.isFocused() || !Notification.isSupported())return;
  helpNotice=new Notification({title:providers.get(kind).name,body:message || '',icon:appIcon});
  helpNotice.on('click',()=>{void providerWindow(kind).catch((err)=>{dialog.showErrorBox(providers.get(kind).name,err instanceof Error?err.message:String(err));});});
  helpNotice.show();
}
// Automation works in the background: only a user who asked to watch gets the window, anyone else the icon.
function automationWindow(kind,{asked=false}={}){
  if(asked)showProviderWindow(kind);
  else dock.changed();
}
// A window that was opened only for this piece of work is closed again, unless the user is looking at it.
async function inBackground(kind,work,{quiet=false}={}){
  const open=providerWindows.has(kind);
  try{
    if(!open && quiet){getProviderView(kind);providerWindows.get(kind).checking=true;}
    return await work();
  }finally{
    const record=providerWindows.get(kind);
    if(record)record.checking=false;
    if(!open && record && !record.window.isDestroyed() && !record.page.visible())record.window.close();
  }
}
function providerWindow(kind='tripo'){
  getProviderView(kind);
  showProviderWindow(kind);
  return providerWindows.get(kind).ready;
}
function progress(event){
  const record=providerWindows.get(event.provider);
  if(record && !record.window.isDestroyed()){
    const attention=event.stage==='awaiting_auth' || event.stage==='needs_attention';
    record.window.setTitle(attention ? providers.get(event.provider).name+' · '+event.message : record.title);
  }
  dock.note(event);
  main?.webContents.send('studio:automation-progress',event);
}
const checkProviderLogin=provider=>inBackground(provider,async()=>({provider,...await driver.checkLogin(provider)}),{quiet:true});
// Tasks of agents and workflows never open a window, whatever they ask for.
const runProviderCommand=(command,jobId)=>runProviderJob({...command,showWindow:false},jobId);
async function runProviderJob(options,jobId=randomUUID()){
  try{
    if(!options || typeof options!=='object' || Array.isArray(options))throw Error(t('任务参数无效'));
    if(options.type==='provider.browser'){
      return await browserUse.execute(options);
    }
    if(options.type==='provider.login')return await checkProviderLogin(options.provider);
    let {provider,prompt,imageName,imageBytes,imagePath,showWindow,timeoutMs,loginWaitMs}=options;
    if(!imageBytes && typeof imagePath==='string' && imagePath.trim()){
      const resolved=path.resolve(imagePath.trim());
      imageBytes=await fs.promises.readFile(resolved);
      imageName=imageName || path.basename(resolved);
    }
    if(!providers.has(provider))throw Error(t('未知模型供应商'));
    const {asset}=await inBackground(provider,()=>driver.runAutomation({jobId,provider,prompt,imageName,imageBytes,showWindow,timeoutMs,loginWaitMs}));
    return {ok:true,jobId,asset};
  }catch(error){
    return {ok:false,jobId,code:error.code || 'AUTOMATION_FAILED',error:error.message,submitted:error.submitted===true};
  }
}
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
  for(const st of driver?.getAutomationState() || []){
    tasks.push({kind:'provider_command',id:st.jobId,label:t('供应商自动化 · {name}',{name:providers.get(st.provider)?.name || st.provider})});
  }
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
  i18n.onLocaleChange(()=>{
    for(const [kind,record] of providerWindows){
      record.title=providerTitle(providers.get(kind));
      if(!record.window.isDestroyed())record.window.setTitle(record.title);
    }
  });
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
  gateway=createGateway({root,resources:app.isPackaged?process.resourcesPath:null,dataDir:selectedLibraryDir,secrets:sealedAccountSecrets(configDir),onSecretError:(err)=>{dialog.showErrorBox(t('AssetStudio · AI 游戏资产工作区'),err instanceof Error?err.message:String(err));},beforeStart:devCloud?()=>devCloud.ready():undefined});
  updates=createUpdates({app,configDir:app.getPath('userData'),onChange:s=>main?.webContents.send('studio:update-state',s)});
  browserUse=createProviderBrowserUse({getProviderView,showProviderWindow:automationWindow,allowed,providers,
    capture:wc=>Array.from(providerWindows.values()).find(record=>record.view.webContents===wc)?.page.capture() ?? null});
  const downloads=createProviderDownloads({gateway,tempRoot:app.getPath('temp'),
    onAsset:detail=>{browserUse?.recordAsset(detail);main?.webContents.send('studio:asset',detail);},
    onDownload:info=>{browserUse?.recordDownload(info);}});
  for(const [kind,config] of providers){
    const ps=session.fromPartition(config.partition);
    ps.setPermissionCheckHandler(()=>false);
    ps.setPermissionRequestHandler((_wc,_permission,reply)=>reply(false));
    downloads.attach(kind,ps,()=>providerWindows.get(kind)?.view.webContents);
  }
  driver=createWebProviderDriver({getProviderView,showProviderWindow:automationWindow,
    registerDownloadCapture:downloads.registerDownloadCapture,gateway,onProgress:progress});
  function handle(channel,fn){ipcMain.handle('studio:'+channel,(event,...args)=>{
    if(!main||event.sender!==main.webContents||event.senderFrame!==main.webContents.mainFrame||event.senderFrame.url!==pathToFileURL(entry).href)throw Error(t('无效的工作区窗口'));
    return fn(...args);
  });}
  handle('request',async ({route,method,body,contentType,locale,project})=>{
    const res=await gateway.request(route,method,body?Buffer.from(body):undefined,contentType,undefined,undefined,locale,project);
    return {status:res.status,type:res.headers.get('content-type'),body:new Uint8Array(await res.arrayBuffer())};
  });
  handle('tripo',()=>providerWindow());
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
  handle('openProvider',kind=>providerWindow(kind));
  handle('providerSession',kind=>providerSessions.getStatus(kind));
  handle('clearProviderSession',kind=>providerSessions.clear(kind));
  handle('automateProvider',options=>runProviderJob(options));
  handle('cancelAutomation',jobId=>driver.cancelAutomation(jobId));
  handle('automationState',()=>driver.getAutomationState());
  handle('providerWindows',()=>dock.list());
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
          commands=startProviderCommands({gateway,run:runProviderCommand,available:()=>Boolean(main)&&!driver.getAutomationState().length});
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
  commands=startProviderCommands({gateway,run:runProviderCommand,
    available:()=>Boolean(main) && !driver.getAutomationState().length});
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
  dock.leave(false);
  main.on('close',()=>dock.leave(true));
  main.on('closed',()=>{main=null;});main.loadFile(entry);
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
  dock.leave(true);
  commands?.stop();
  workflowNotifications?.stop();
  for(const state of driver?.getAutomationState() || [])driver.cancelAutomation(state.jobId);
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
