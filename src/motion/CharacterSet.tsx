import { useCallback, useEffect, useState } from "react";
import { PackageCheck, Trash2, UserRoundCheck } from "lucide-react";
import { apiJson } from "../coreApi";
import { t, useT } from "../i18n";
import { projectDraftKey } from "../projects";
import { Prop, Section, Select, useSections } from "../shell/Plate";
import { jsonPost, messageOf, type ProductionAsset } from "../useProduction";
import { motionTitle } from "./model";

/** What a clip is for in a game. The user picks it; names never decide it. Same values as core_daemon/character_set.py. */
const ROLES = ["idle", "walk", "run", "jump", "attack", "hit", "death", "action"] as const;
type Role = typeof ROLES[number];
/** `plain`: packed under its own name, outside the state machine. "" has not been decided yet. */
type RoleChoice = Role | "plain" | "";

const roleLabel = (role: Role): string => ({
  idle: t("待机"), walk: t("走"), run: t("跑"), jump: t("跳跃"), attack: t("攻击"),
  hit: t("受击"), death: t("倒地"), action: t("其他动作"),
})[role];

/** A clip as the daemon stores it; fields this panel does not show are kept. */
interface SavedClip { assetId?: string; presetId?: string; name?: string; role?: Role; speed?: number; [key: string]: unknown }
interface Assembly {
  id: string; name: string; rigAssetId: string; bakedAssetId: string | null; clips: SavedClip[]; tags: string[]; notes: string; updatedAt: number;
}
interface DraftClip { uid: string; saved: SavedClip; role: RoleChoice; name: string; speed: string }
interface Draft { id: string | null; name: string; rigAssetId: string; clips: DraftClip[]; changed: boolean }

const DRAFT_KEY = "assetstudio.motion.character-set.v1";
const EMPTY: Draft = { id: null, name: "", rigAssetId: "", clips: [], changed: false };
const uid = () => Math.random().toString(36).slice(2, 10);

function readDraft(key: string): Draft {
  try {
    const draft = JSON.parse(sessionStorage.getItem(key) ?? "null");
    return draft && Array.isArray(draft.clips) ? draft : EMPTY;
  } catch {
    return EMPTY;
  }
}

const opened = (set: Assembly): Draft => ({
  id: set.id, name: set.name, rigAssetId: set.rigAssetId, changed: false,
  clips: set.clips.map((c) => ({ uid: uid(), saved: c, role: c.role ?? "plain", name: c.name ?? "", speed: c.speed === undefined ? "" : String(c.speed) })),
});

function toSaved(clip: DraftClip): SavedClip {
  const { name: _name, role: _role, speed: _speed, ...rest } = clip.saved;
  const role = clip.role === "plain" || clip.role === "" ? undefined : clip.role;
  return {
    ...rest,
    ...(role ? { role } : {}),
    ...(!role || role === "action" ? { name: clip.name.trim() } : {}),
    ...((role === "walk" || role === "run") && clip.speed.trim() ? { speed: Number(clip.speed) } : {}),
  };
}

/** The character set being put together: one rigged model and clips with a use each. Kept while the page is open. */
export function useCharacterSet(library: ProductionAsset[], onError: (message: string) => void) {
  const key = projectDraftKey(DRAFT_KEY);
  const [draft, setDraft] = useState<Draft>(() => readDraft(key));
  const [sets, setSets] = useState<Assembly[]>([]);
  useEffect(() => {
    try { sessionStorage.setItem(key, JSON.stringify(draft)); } catch { /* editing works without browser storage */ }
  }, [key, draft]);

  const reload = useCallback(() => apiJson<{ assemblies: Assembly[] }>("/production/assemblies")
    .then((res) => setSets(res.assemblies), (err) => onError(messageOf(err))), [onError]);
  // A finished bake changes the library, and the set then knows its new result.
  useEffect(() => { void reload(); }, [reload, library]);

  const edit = (patch: Partial<Draft>) => setDraft((d) => ({ ...d, ...patch, changed: true }));
  const current = sets.find((s) => s.id === draft.id);
  return {
    draft, sets, edit,
    /** The baked character, while it is what the panel shows and still in the library. */
    baked: !draft.changed && current?.bakedAssetId && library.some((a) => a.id === current.bakedAssetId) ? current.bakedAssetId : null,
    open: (id: string) => { const set = sets.find((s) => s.id === id); setDraft(set ? opened(set) : EMPTY); },
    add: (asset: ProductionAsset) => edit({ clips: [...draft.clips, { uid: uid(), saved: { assetId: asset.id }, role: "", name: motionTitle(asset.name), speed: "" }] }),
    patch: (id: string, patch: Partial<DraftClip>) => edit({ clips: draft.clips.map((c) => (c.uid === id ? { ...c, ...patch } : c)) }),
    remove: (id: string) => edit({ clips: draft.clips.filter((c) => c.uid !== id) }),
    async save(): Promise<string> {
      const { assembly } = await apiJson<{ assembly: Assembly }>("/production/assemblies", jsonPost({
        ...(draft.id ? { id: draft.id } : {}), name: draft.name.trim(), rigAssetId: draft.rigAssetId, clips: draft.clips.map(toSaved),
        tags: current?.tags ?? [], notes: current?.notes ?? "",
      }));
      setDraft((d) => ({ ...d, id: assembly.id, changed: false }));
      return assembly.id;
    },
  };
}
export type CharacterSetState = ReturnType<typeof useCharacterSet>;

export default function CharacterSetPanel({ set, library, motions, busy, onBake, onDeliver }: {
  set: CharacterSetState;
  library: ProductionAsset[];
  motions: ProductionAsset[];
  busy: boolean;
  onBake: () => void;
  onDeliver?: (assetId: string) => void;
}) {
  const t = useT();
  const sections = useSections("motion");
  const { draft } = set;
  const byId = (id: string | undefined) => library.find((a) => a.id === id);
  const rigs = library.filter((a) => a.category === "rigged_char" || a.category === "character_anim")
    .sort((a, b) => Number(b.category === "rigged_char") - Number(a.category === "rigged_char"));
  const taken = (role: Role, except: string) => role !== "action" && draft.clips.some((c) => c.role === role && c.uid !== except);
  const source = (c: DraftClip) => (c.saved.presetId ? c.saved.presetId : motionTitle(byId(c.saved.assetId)?.name ?? ""));

  const missing = !draft.name.trim() ? t("先给角色起一个名字")
    : !byId(draft.rigAssetId) ? t("先选择一个绑好骨骼的模型")
      : !draft.clips.length ? t("再从下方菜单添加动作")
        : draft.clips.some((c) => !source(c)) ? t("有动作已从素材库删除，请移除它")
          : draft.clips.some((c) => !c.role) ? t("请为每段动作选择用途")
            : draft.clips.some((c) => (c.role === "action" || c.role === "plain") && !c.name.trim()) ? t("请给其他动作起名字")
              : draft.clips.some((c) => c.role !== "plain") && !draft.clips.some((c) => c.role === "idle") ? t("还缺一段待机动作，角色停下时要播放它")
                : "";

  return (
    <>
      <div className="scroll insp-scroll" role="tabpanel">
        <Section id="character-set" title={t("角色动作集")} collapsed={sections.collapsed("character-set")} onToggle={() => sections.toggle("character-set")}>
          <p className="section-note">{t("把多段动作合成到一个角色上。交付到 Godot 或 Unity 后，打开 play 场景就能用键盘控制它。")}</p>
          {set.sets.length > 0 && (
            <Prop label={t("动作集")}>
              <Select className="fill" label={t("打开动作集")} value={draft.id ?? ""} onChange={(id) => {
                if (!draft.changed || !draft.clips.length || window.confirm(t("当前动作集的改动还没有合成，切换后会丢失。继续吗？"))) set.open(id);
              }}
                options={[{ value: "", label: t("新的动作集") }, ...set.sets.map((s) => ({ value: s.id, label: s.name }))]} />
            </Prop>
          )}
          <Prop label={t("名称")}>
            <label className="input fill">
              <input type="text" aria-label={t("角色名称")} placeholder={t("角色名称")} maxLength={120} value={draft.name} onChange={(e) => set.edit({ name: e.target.value })} />
            </label>
          </Prop>
          <Prop label={t("角色")}>
            <Select className="fill" label={t("选择角色模型")} value={byId(draft.rigAssetId) ? draft.rigAssetId : ""} onChange={(rigAssetId) => set.edit({ rigAssetId })}
              options={[{ value: "", label: t("选择角色…") }, ...rigs.map((a) => ({ value: a.id, label: motionTitle(a.name) }))]} />
          </Prop>
          <Prop label={t("添加")}>
            <Select className="fill" label={t("添加动作到动作集")} value="" display={t("＋ 添加动作…")}
              onChange={(id) => { const found = motions.find((a) => a.id === id); if (found) set.add(found); }}
              options={[{ value: "", label: t("＋ 添加动作…") }, ...motions.map((a) => ({ value: a.id, label: motionTitle(a.name) }))]} />
          </Prop>
          <div className="mo-seq">
            {draft.clips.map((c) => (
              <div key={c.uid} className="mo-seq-item mo-set-item">
                <div className="row">
                  <span className="name" title={source(c)}>{source(c) || t("已删除的动作")}</span>
                  <span className="trail">
                    <button type="button" className="ibtn cmp" aria-label={t("移除")} title={t("移除")} onClick={() => set.remove(c.uid)}>
                      <Trash2 className="i sm" />
                    </button>
                  </span>
                </div>
                <div className="mo-set-fields">
                  <Select className="fill" label={t("用途")} value={c.role} onChange={(role) => set.patch(c.uid, { role: role as RoleChoice })}
                    options={[
                      { value: "", label: t("选择用途…") },
                      ...ROLES.filter((r) => !taken(r, c.uid)).map((r) => ({ value: r, label: roleLabel(r) })),
                      { value: "plain", label: t("只打包，不参与切换") },
                    ]} />
                  {(c.role === "action" || c.role === "plain") && (
                    <label className="input fill">
                      <input type="text" aria-label={t("动作名字")} title={t("引擎里用这个名字触发它")} placeholder={t("动作名字")} value={c.name} onChange={(e) => set.patch(c.uid, { name: e.target.value })} />
                    </label>
                  )}
                  {(c.role === "walk" || c.role === "run") && (
                    <label className="input fill mo-set-speed" title={t("留空时按脚步自动测量，让脚不打滑")}>
                      <input type="number" aria-label={t("移动速度")} placeholder={t("自动")} min={0} step={0.1} value={c.speed} onChange={(e) => set.patch(c.uid, { speed: e.target.value })} />
                      <span className="u">m/s</span>
                    </label>
                  )}
                </div>
              </div>
            ))}
          </div>
          {missing && <p className="section-note" role="status">{missing}</p>}
        </Section>
      </div>
      <div className="plate-foot mo-insp-foot">
        {set.baked && onDeliver && (
          <button type="button" className="btn btn-quiet has-icon" onClick={() => onDeliver(set.baked!)}>
            <PackageCheck className="i" />{t("去交付")}
          </button>
        )}
        <button type="button" className="btn btn-secondary has-icon" disabled={!!missing || busy} onClick={onBake}>
          <UserRoundCheck className="i" />{t("合成角色")}
        </button>
      </div>
    </>
  );
}
