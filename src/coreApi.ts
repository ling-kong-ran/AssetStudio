import { getLocale, t } from "./i18n";

export interface UpdateState {
  status: string;
  supported: boolean;
  installedVersion: string;
  version: string | null;
  percent: number | null;
  url: string | null;
  autoInstallOnQuit: boolean;
  lastCheckedAt: string | null;
  error: string | null;
}

export type PublishTarget = "blender" | "godot" | "unity" | "unreal";

export interface ProviderEntry {
  id: string;
  name: string;
  mode: string;
  ready: boolean;
  configured?: boolean;
  maskedKey?: string | null;
  requiresKey?: boolean;
}

export interface AutomationProgress {
  jobId: string;
  provider: "tripo" | "meshy";
  stage: string;
  percent?: number | null;
  message: string;
  asset?: { id: string; name: string; source: string };
  error?: string;
}

export interface AutomateProviderRequest {
  provider: "tripo" | "meshy";
  prompt: string;
  imageBytes?: ArrayBuffer;
  imageName?: string;
  showWindow?: boolean;
}

export interface ProviderSessionStatus {
  provider: "tripo" | "meshy";
  persistent: boolean;
  partition: string;
  cookieCount: number;
  persistentCookieCount?: number;
  hasSession: boolean;
  storageDir?: string;
}

export interface StorageConsumer {
  id: "assets" | "exports" | "presets" | "editors" | "caches";
  bytes: number;
  clearable?: boolean;
}

export interface StorageTask {
  kind: string;
  id: string;
  label: string;
}

export interface StorageInfo {
  path: string;
  libraryId: string;
  previousRoots: string[];
  totalBytes: number;
  freeBytes: number;
  diskTotalBytes: number;
  consumers: StorageConsumer[];
  otherBytes: number;
  cacheFolders: string[];
  activeTasks: StorageTask[];
}

export interface StorageMoveProgress {
  phase: "stopping" | "copying" | "verifying" | "deleting" | "starting" | "done" | "error";
  copiedBytes: number;
  totalBytes: number;
  copiedFiles: number;
  totalFiles: number;
  currentFile: string;
  canCancel: boolean;
  path?: string;
  warning?: string | null;
  error?: string;
}

export interface StorageChooseResult {
  canceled?: boolean;
  blocked?: boolean;
  path?: string;
  message?: string;
  activeTasks?: StorageTask[];
  validation?: {
    ok: boolean;
    code?: string;
    message?: string;
    resolvedPath?: string;
    freeBytes?: number | null;
  };
}

export interface StorageMoveResult {
  ok: boolean;
  mode?: "rename" | "copy";
  path?: string;
  code?: string;
  message?: string;
  warning?: string | null;
  activeTasks?: StorageTask[];
}

/** A model website that is open in the desktop app, usually hidden while automation works in it. */
export interface ProviderWindowState {
  provider: "tripo" | "meshy";
  name: string;
  visible: boolean;
  stage: string | null;
  message: string | null;
  percent: number | null;
}

export type NativeStudio = {
  request(r:{route:string;method:string;contentType:string;body?:ArrayBuffer;locale?:string;project?:string}):Promise<{status:number;type:string;body:Uint8Array}>;
  tripo():Promise<void>;
  openProvider?: (kind: "tripo" | "meshy") => Promise<void>;
  getProviderSession?: (kind: "tripo" | "meshy") => Promise<ProviderSessionStatus>;
  clearProviderSession?: (kind: "tripo" | "meshy") => Promise<ProviderSessionStatus>;
  chooseProject(target:string):Promise<string|null>;
  chooseEditorExe?:(target:PublishTarget)=>Promise<string|null>;
  openExternal?:(url:string)=>Promise<{ok:boolean}>;
  openLicenceTerms?:()=>Promise<void>;
  textureEditor?: {
    start(data: Uint8Array): Promise<string | null>;
    read(id: string): Promise<{stamp: string; bytes: Uint8Array} | null>;
    accept(id: string, stamp: string): Promise<void>;
    stop(id: string): Promise<void>;
  };
  onAsset(fn:(event:{error?:string})=>void):()=>void;
  automateProvider?: (req: AutomateProviderRequest) => Promise<{ jobId?: string; ok?: boolean; asset?: { id: string; name: string; source: string }; error?: string }>;
  cancelAutomation?: (jobId: string) => Promise<void>;
  getAutomationState?: () => Promise<AutomationProgress | null>;
  onAutomationProgress?: (fn: (event: AutomationProgress) => void) => () => void;
  storage?: {
    chooseFolder(): Promise<StorageChooseResult>;
    openFolder(): Promise<{ ok: boolean }>;
    move(targetPath: string): Promise<StorageMoveResult>;
    cancelMove(): Promise<{ ok: boolean }>;
    onMoveProgress(fn: (event: StorageMoveProgress) => void): () => void;
  };
  providerWindows?: {
    getState(): Promise<ProviderWindowState[]>;
    onChange(fn: (windows: ProviderWindowState[]) => void): () => void;
  };
  updates?: {
    getState(): Promise<UpdateState>;
    configure(url: string | null): Promise<UpdateState>;
    check(): Promise<UpdateState>;
    install(): Promise<void>;
    onChange(fn: (state: UpdateState) => void): () => void;
  };
}
export function nativeStudio(): NativeStudio|undefined {
  return (window as Window & {assetStudio?:NativeStudio}).assetStudio;
}
let projectHeaderProvider: (() => string | undefined) | null = null;
export function setProjectHeaderProvider(fn: () => string | undefined): void {
  projectHeaderProvider = fn;
}
async function core(route:string,options:RequestInit={}):Promise<Response>{
  const native=nativeStudio();
  const project=projectHeaderProvider?.();
  let response:Response;
  if(native && typeof native.request==="function"){
    const data=options.body?await new Response(options.body).arrayBuffer():undefined;
    const r=await native.request({route,method:options.method??"GET",contentType:new Headers(options.headers).get("Content-Type")??"application/json",body:data,locale:getLocale(),project});
    response=new Response(new Uint8Array(r.body).buffer,{status:r.status,headers:{"Content-Type":r.type}});
  }else{
    const headers=new Headers(options.headers);
    headers.set("X-Studio-Client","workspace");
    // The daemon writes user-facing messages in this language.
    headers.set("X-Studio-Locale",getLocale());
    if(project && !headers.has("X-Studio-Project")) headers.set("X-Studio-Project",project);
    if(!headers.has("Content-Type"))headers.set("Content-Type","application/json");
    response=await fetch("/__studio/api"+route,{...options,headers,cache:"no-store"});
  }
  if(!response.ok){
    const issue=await response.json().catch(()=>({}));
    const err = new Error(typeof issue.detail==="string"?issue.detail:t("资产服务请求失败 ({status})",{status:String(response.status)})) as Error & { status?: number; code?: string; payload?: Record<string, unknown> };
    err.status = response.status;
    if (typeof issue.code === "string") err.code = issue.code;
    err.payload = issue;
    throw err;
  }
  return response;
}
/**
 * The daemon's error code (`Problem(..., code=...)`) kept on a thrown request error. React to
 * this, never to the message: the message is written in the interface language.
 */
export function errorCode(error: unknown): string | undefined {
  const code = error instanceof Error ? (error as Error & { code?: unknown }).code : undefined;
  return typeof code === "string" ? code : undefined;
}
export function errorPayload(error: unknown): Record<string, unknown> | undefined {
  const payload = error instanceof Error ? (error as Error & { payload?: unknown }).payload : undefined;
  return payload && typeof payload === "object" ? (payload as Record<string, unknown>) : undefined;
}
export async function apiJson<T=Record<string,unknown>>(route:string,options?:RequestInit):Promise<T>{return (await core(route,options)).json();}
export async function apiBytes(route:string,options?:RequestInit){return (await core(route,options)).arrayBuffer();}

export interface ModelMasters {
  available: boolean;
  masterId: string;
  engineeringBytes: number;
  exchangeBytes: number;
  maxTexturePx: number | null;
}

export async function saveMaster(asset: string, tier: "engineering" | "exchange", name: string) {
  const suffix = tier === "engineering" ? ".blend" : ".glb";
  const filename = (name.replace(/[\\/:*?"<>|]/g, "_").replace(/\.(blend|glb|fbx)$/i, "") || "model") + "_master" + suffix;
  const route = "/assets/" + encodeURIComponent(asset) + "/masters/" + tier;
  const picker = (window as Window & {
    showSaveFilePicker?: (options: { suggestedName: string }) => Promise<{ createWritable(): Promise<WritableStream<Uint8Array>> }>;
  }).showSaveFilePicker;
  if (picker) {
    const destination = await picker.call(window, { suggestedName: filename });
    const response = await core(route);
    if (response.body) {
      await response.body.pipeTo(await destination.createWritable());
      return;
    }
    throw new Error(t("高模母版文件为空"));
  }
  // In browsers without the File System Access API a Blob can be backed
  // by disk. Avoid an extra full-size ArrayBuffer copy of each project.
  const url = URL.createObjectURL(await (await core(route)).blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

export function downloadGlb(bytes: ArrayBuffer, name: string) {
  const url=URL.createObjectURL(new Blob([bytes],{type:"model/gltf-binary"}));
  const a=document.createElement("a");
  a.href=url;
  a.download=(name.trim().replace(/\.glb$/i,"")||"model")+".glb";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),15000);
}
export function uploadAsset(file:File,source="local"){
  const contentType = file.name.toLowerCase().endsWith(".glb") ? "model/gltf-binary" : (file.type || "application/octet-stream");
  return apiJson<{id:string;name:string;source:string}>("/assets?source="+encodeURIComponent(source)+"&name="+encodeURIComponent(file.name),
    {method:"POST",body:file,headers:{"Content-Type":contentType}});
}
export function uploadVideo(file:File,footLock=true){
  return apiJson<{jobId:string}>("/production/motion/video?name="+encodeURIComponent(file.name)+"&footLock="+String(footLock),
    {method:"POST",body:file,headers:{"Content-Type":file.type||"video/mp4"}});
}
export interface PublishReceipt {
  assetId: string;
  status: string;
  target: PublishTarget;
  path: string;
  projectPath: string;
  sha256: string;
  reused?: boolean;
  /** It took the place of a delivered version; references in the project were kept. */
  updated?: boolean;
  /** Parts and clips that version had and this one does not. */
  missingParts?: string[];
  /** Materials, textures and clips the project had changed, left as they were. */
  keptAssets?: string[];
  /** The scene to try a character with a state machine in, next to the model. */
  playScene?: string;
  /** Clips the state machine in the project has no place for any more, because the project changed it. */
  unplacedClips?: string[];
  /** The model has clips with a use, and this engine gets no state machine for them. */
  withoutStateMachine?: boolean;
  mode?: string;
  fbxPath?: string;
  importScript?: string;
  engineLaunched?: boolean;
  enginePid?: number;
  engineExecutable?: string;
}
export function publishAsset(
  assetId: string,
  target: PublishTarget,
  projectPath?: string | null,
  openEngine = true,
  expectedCredits?: number | null,
  replaces?: string | null,
) {
  return apiJson<PublishReceipt>(
    "/assets/" + encodeURIComponent(assetId) + "/publish/" + target,
    post({
      ...(projectPath ? { projectPath } : {}),
      openEngine,
      ...(typeof expectedCredits === "number" ? { expectedCredits } : {}),
      ...(replaces ? { replaces } : {}),
    }),
  );
}
/** Another version of a model that is in the engine project. `direct`: one was made from the other. */
export interface DeliveredVersion { assetId: string; name: string; path: string; direct: boolean }
export function fetchDeliveries(assetId: string, target: PublishTarget, projectPath: string | null) {
  return apiJson<{ delivered: boolean; updatable: DeliveredVersion[] }>(
    "/assets/" + encodeURIComponent(assetId) + "/deliveries/" + target
      + (projectPath ? "?projectPath=" + encodeURIComponent(projectPath) : ""));
}
export function fetchStorageInfo() {
  return apiJson<StorageInfo>("/storage/info");
}
export function clearStorageCache() {
  return apiJson<{ ok: boolean; freedBytes: number; cleared: string[]; skipped: string[]; errors?: string[]; storage: StorageInfo }>(
    "/storage/clear-cache",
    post({}),
  );
}
export function fetchProviders(){
  return apiJson<{providers:ProviderEntry[]}>("/production/providers");
}
export function configureProvider(provider:string,apiKey:string|null){
  return apiJson<{ok?:boolean;provider?:ProviderEntry;providers?:ProviderEntry[]}>("/production/providers/config",post({provider,apiKey}));
}
export interface AssetRevision {
  id: string;
  asset: string;
  parent: string | null;
  operation: Record<string, unknown> | string;
  name: string;
  source: string;
  created: number;
}
export function fetchAssetHistory(assetId:string){
  return apiJson<{revisions:AssetRevision[]}>("/assets/"+encodeURIComponent(assetId)+"/history");
}
export type AssetCategory =
  | "character_anim"
  | "motion_clip"
  | "rigged_char"
  | "weapon_prop"
  | "scene_prop"
  | "draft"
  | "uncategorized";

// Labels are getters so they read the current language on every access.
export const ASSET_CATEGORIES: readonly { id: AssetCategory; readonly label: string; readonly short: string }[] = [
  { id: "character_anim", get label() { return t("角色成品动画"); }, get short() { return t("角色动画"); } },
  { id: "motion_clip", get label() { return t("纯动作骨架"); }, get short() { return t("动作骨架"); } },
  { id: "rigged_char", get label() { return t("绑定角色底模"); }, get short() { return t("绑定底模"); } },
  { id: "weapon_prop", get label() { return t("武器与挂件"); }, get short() { return t("武器挂件"); } },
  { id: "scene_prop", get label() { return t("场景与道具"); }, get short() { return t("场景道具"); } },
  { id: "draft", get label() { return t("待清理/草稿"); }, get short() { return t("待清理"); } },
  { id: "uncategorized", get label() { return t("未分类"); }, get short() { return t("未分类"); } },
];

/** Suggested tags in the current language; a picked tag is stored as the user's own text. */
export function quickAssetTags(): string[] {
  return [t("已验收"), t("待删")];
}

export function updateAssetMeta(
  assetId: string,
  patch: { name?: string; category?: string; tags?: string[] },
) {
  return apiJson<{
    id: string;
    name: string;
    source: string;
    size?: number;
    category?: string;
    tags?: string[];
  }>("/assets/" + encodeURIComponent(assetId) + "/meta", post(patch));
}

export function deleteAsset(assetId: string) {
  return apiJson<{ ok: boolean; deleted: string[]; skipped: string[]; freedBytes: number }>(
    "/assets/" + encodeURIComponent(assetId) + "/delete",
    post({}),
  );
}

export function batchDeleteAssets(ids: string[]) {
  return apiJson<{ ok: boolean; deleted: string[]; skipped: string[]; freedBytes: number }>(
    "/assets/batch-delete",
    post({ ids }),
  );
}
export interface EditorStatus {
  id: PublishTarget;
  name: string;
  available: boolean;
  path: string | null;
  savedPath?: string | null;
  source: "saved" | "env" | "registry" | "path" | "scan" | "missing" | string;
  version?: string | null;
  versionNumber?: string | null;
  managed?: boolean;
  supported?: EditorSupport;
  required?: boolean;
  recommended?: string;
  downloadUrl: string;
  purpose: string;
  detail?: string;
}

export type EditorSupportState = "below_minimum" | "older_than_tested" | "tested" | "newer_than_tested" | "unknown";

export interface EditorSupport {
  min: string | null;
  tested: string | null;
  note?: string | null;
  state: EditorSupportState;
}

export interface EditorReleaseRef {
  version: string;
  releaseDate?: string | null;
  revision?: string;
  hubUrl?: string;
  url?: string | null;
  tag?: string;
}

export interface EditorLatestCheck {
  status: "ok" | "unknown" | "manual";
  source: string | null;
  latest: EditorReleaseRef | null;
  tested: EditorReleaseRef | null;
  checkedAt: string | null;
  stale: boolean;
  fromCache: boolean;
  error: string | null;
  note: string | null;
}

export interface EditorUpdateJob {
  id: string;
  kind: PublishTarget;
  channel: string;
  version: string;
  state: "queued" | "resolving" | "downloading" | "verifying" | "extracting" | "finalizing" | "done" | "error" | "cancelled";
  message: string;
  bytesDone: number;
  bytesTotal: number;
  percent: number | null;
  error: string | null;
  warning: string | null;
  path: string | null;
}

export interface EditorUpdateStatus extends EditorStatus {
  check: EditorLatestCheck;
  state: "unknown" | "manual" | "not_installed" | "up_to_date" | "update_available";
  updateAvailable: boolean;
  newerExists: boolean;
  recommendedChannel: "tested" | "latest" | null;
  action: { type: "managed_install" | "open_hub" | "open_launcher" | "open_page"; label: string; available: boolean; url?: string; reason?: string };
  installRoot: string | null;
  activeJob: EditorUpdateJob | null;
}

export type EditorUpdateStart =
  | { kind: "job"; job: EditorUpdateJob }
  | { kind: "opened" | "page"; result: { type: string; opened: boolean; url: string | null; message: string; version?: string | null } };

export interface ProductionStatus {
  editors: Record<PublishTarget, EditorStatus>;
  videoMotion: { available: boolean; detail: string };
  faceRetopo?: { available: boolean; detail: string };
  providers: ProviderEntry[];
  /** Local records the lists had to leave out because the file cannot be read (core_daemon/damaged_files.py). */
  damagedRecords: Array<{ path: string; detail: string }>;
}

export function fetchProductionStatus() {
  return apiJson<ProductionStatus>("/production/status");
}

export function configureEditor(editor: PublishTarget, path: string | null) {
  return apiJson<{ editors: Record<PublishTarget, EditorStatus> }>(
    "/production/editors/config",
    post({ editor, path }),
  );
}

export function fetchEditorUpdates() {
  return apiJson<{ editors: Record<PublishTarget, EditorUpdateStatus> }>("/production/editors/updates");
}

/** Queries the official sources (12h cache unless refresh). Offline resolves with status "unknown", it does not reject. */
export function checkEditorUpdates(refresh = false) {
  return apiJson<{ editors: Record<PublishTarget, EditorUpdateStatus> }>(
    "/production/editors/updates/check",
    post({ refresh }),
  );
}

export function startEditorUpdate(editor: PublishTarget, channel: "tested" | "latest") {
  return apiJson<EditorUpdateStart>("/production/editors/update", post({ editor, channel }));
}

export function fetchEditorUpdateJob(jobId: string) {
  return apiJson<{ job: EditorUpdateJob }>("/production/editors/update/jobs/" + encodeURIComponent(jobId));
}

export function cancelEditorUpdateJob(jobId: string) {
  return apiJson<{ job: EditorUpdateJob }>("/production/editors/update/jobs/" + encodeURIComponent(jobId) + "/cancel", post({}));
}

export async function chooseEditorExe(target: PublishTarget) {
  return nativeStudio()?.chooseEditorExe?.(target) ?? null;
}

export async function openExternalUrl(url: string) {
  const n = nativeStudio();
  if (n?.openExternal) {
    await n.openExternal(url);
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}

export async function chooseProject(target:string){return nativeStudio()?.chooseProject(target)??null;}
export async function openProvider(kind:"tripo"|"meshy"){
  const n=nativeStudio();
  if(n?.openProvider){
    await n.openProvider(kind);
    return;
  }
  if(kind==="tripo" && n?.tripo){
    await n.tripo();
    return;
  }
  window.open(kind==="meshy"?"https://app.meshy.ai/":"https://studio.tripo3d.ai/","_blank","noopener,noreferrer");
}
export async function openTripo(){await openProvider("tripo");}
export const post=(body:unknown):RequestInit=>({method:"POST",body:JSON.stringify(body)});
