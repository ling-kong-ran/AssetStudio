import { useEffect, useMemo, useState } from "react";
import {
  Box,
  Building2,
  Loader2,
  Mountain,
  RotateCcw,
  Sliders,
  Sparkles,
  Sword,
  Trees,
} from "lucide-react";
import { apiJson, errorCode, post } from "./coreApi";
import { formatFixed, t, tc, tcName, useT } from "./i18n";
import { presetErrorText, promptAccountLogin } from "./presets";

export interface ProceduralParamField {
  key: string;
  label: string;
  type: "number" | "integer" | "color";
  min?: number;
  max?: number;
  step?: number;
  default: number | string;
  unit?: string;
}

export interface BuiltinModelPreset {
  id: string;
  name: string;
  category: string;
  group?: string;
  storeCategory: string;
  tags: string[];
  description: string;
  credit?: string;
  paramSchema: ProceduralParamField[];
}

const MODEL_CATEGORIES = ["全部", "建筑类", "植物类", "场景类", "武器类"] as const; // i18n-ignore: category keys compared with preset category

function categoryLabel(cat: string): string {
  return cat === "全部" ? t("全部") : tc(cat);
}

/** A parameter's unit after its value: "×" stays attached, a translated word unit ("面" → "faces") gets a space. */
function unitText(unit: string | undefined): string {
  const shown = tc(unit);
  return shown !== (unit ?? "") && /^[a-z]/i.test(shown) ? " " + shown : shown;
}

function categoryIcon(cat: string) {
  if (cat === "建筑类") return <Building2 size={12} />;
  if (cat === "植物类") return <Trees size={12} />;
  if (cat === "场景类") return <Mountain size={12} />;
  if (cat === "武器类") return <Sword size={12} />;
  return <Box size={12} />;
}

export default function ProceduralModelDrawer({
  selectedAssetId,
  selectedAssetName,
  onGenerated,
}: {
  selectedAssetId?: string | null;
  selectedAssetName?: string | null;
  onGenerated?: (asset: { id: string; name: string }) => void;
}) {
  const t = useT();
  const [mode, setMode] = useState<"builtin" | "current">("builtin");
  const [presets, setPresets] = useState<BuiltinModelPreset[]>([]);
  const [loading, setLoading] = useState(true);
  const [category, setCategory] = useState<string>("全部"); // i18n-ignore: category key
  const [selectedId, setSelectedId] = useState<string>("");
  const [params, setParams] = useState<Record<string, number | string>>({});
  const [customName, setCustomName] = useState("");
  const [generating, setGenerating] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const res = await apiJson<{ presets: BuiltinModelPreset[] }>("/production/models/presets");
        if (!alive) return;
        const list = res.presets ?? [];
        setPresets(list);
        if (list.length > 0) {
          selectPreset(list[0]);
        }
      } catch (err) {
        if (alive) setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  function selectPreset(p: BuiltinModelPreset) {
    setSelectedId(p.id);
    const defaults: Record<string, number | string> = {};
    for (const f of p.paramSchema ?? []) {
      defaults[f.key] = f.default;
    }
    setParams(defaults);
    setCustomName("");
    setMsg(null);
  }

  const filtered = useMemo(
    () => (category === "全部" ? presets : presets.filter((p) => (p.category || p.group) === category)),
    [presets, category],
  );
  const current = useMemo(
    () => presets.find((p) => p.id === selectedId) ?? filtered[0] ?? null,
    [presets, selectedId, filtered],
  );

  const activeSchema = current?.paramSchema ?? presets[0]?.paramSchema ?? [];

  function resetParams() {
    const defaults: Record<string, number | string> = {};
    for (const f of activeSchema) {
      defaults[f.key] = f.default;
    }
    setParams(defaults);
    setMsg(null);
  }

  async function handleGenerate() {
    if (generating) return;
    if (mode === "current" && !selectedAssetId) {
      setMsg({ ok: false, text: t("请先在右侧资产库选中一个 3D 模型") });
      return;
    }
    if (mode === "builtin" && !current) return;

    setGenerating(true);
    setMsg(null);
    try {
      const endpoint =
        mode === "current"
          ? `/production/models/assets/${encodeURIComponent(selectedAssetId!)}/variant`
          : `/production/models/presets/${encodeURIComponent(current!.id)}/generate`;
      const res = await apiJson<{ ok: boolean; asset: { id: string; name: string } }>(
        endpoint,
        post({
          params,
          name: customName.trim() || undefined,
        }),
      );
      window.dispatchEvent(new CustomEvent("studio-assets-changed"));
      onGenerated?.(res.asset);
      setMsg({ ok: true, text: t("已生成 PBR 变体「{name}」并载入预览", { name: res.asset.name }) });
    } catch (err) {
      const msg = presetErrorText(err);
      setMsg({ ok: false, text: msg });
      const code = errorCode(err);
      if (code === "AUTH_REQUIRED" || code === "LICENCE_EXPIRED") {
        promptAccountLogin(msg);
      }
    } finally {
      setGenerating(false);
    }
  }

  return (
    <div className="as-proc-panel">
      <div className="as-proc-head">
        <div className="as-proc-title">
          <Sliders size={14} />
          <strong>{t("PBR 精品库 & 参数化变体（{count} 套 CC0 扫描级）", { count: presets.length || 16 })}</strong>
        </div>
        <span className="as-proc-hint">{t("完整保留 1K/2K Albedo/法线/粗糙度贴图 · 非破坏调色/形变/LOD")}</span>
      </div>

      <div className="as-proc-cats">
        <button
          type="button"
          className={`as-chip-btn ${mode === "builtin" ? "active" : ""}`}
          onClick={() => setMode("builtin")}
        >
          {t("内置 Poly Haven 扫描库")}
        </button>
        <button
          type="button"
          className={`as-chip-btn ${mode === "current" ? "active" : ""}`}
          disabled={!selectedAssetId}
          onClick={() => setMode("current")}
          title={selectedAssetName ? t("基于「{name}」调节 PBR 变体", { name: tcName(selectedAssetName) }) : t("请先选中一个 3D 模型")}
        >
          {t("调节当前选中模型")}
        </button>
      </div>

      {mode === "builtin" && (
        <div className="as-proc-cats">
          {MODEL_CATEGORIES.map((c) => (
            <button
              key={c}
              type="button"
              className={`as-chip-btn ${category === c ? "active" : ""}`}
              onClick={() => setCategory(c)}
            >
              {categoryIcon(c)} {categoryLabel(c)}
            </button>
          ))}
        </div>
      )}

      {loading ? (
        <div className="as-empty-mini">{t("加载 Poly Haven CC0 PBR 精品库…")}</div>
      ) : (
        <div className="as-proc-grid-wrap">
          {mode === "builtin" && (
            <div className="as-proc-preset-list">
              {filtered.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`as-proc-item ${current?.id === p.id ? "active" : ""}`}
                  onClick={() => selectPreset(p)}
                >
                  <div className="as-proc-item-top">
                    <strong>{tc(p.name)}</strong>
                    <span>{tc(p.category || p.group)}</span>
                  </div>
                  <p>{tc(p.description)}</p>
                </button>
              ))}
            </div>
          )}

          <div className="as-proc-params">
            <div className="as-proc-params-head">
              <strong>
                {mode === "current"
                  ? t("当前模型：{name}", { name: tcName(selectedAssetName) || t("未选择") })
                  : t("{name} · PBR 参数调节", { name: tc(current?.name) })}
              </strong>
              <div className="as-proc-mini-actions">
                <button type="button" className="as-mini-btn" onClick={resetParams} title={t("恢复原版 PBR 参数")}>
                  <RotateCcw size={12} /> {t("重置原版")}
                </button>
              </div>
            </div>

            <div className="as-proc-fields">
              {activeSchema.map((field) => {
                const val = params[field.key] ?? field.default;
                if (field.type === "color") {
                  return (
                    <label key={field.key} className="as-proc-field color">
                      <span>{tc(field.label)}</span>
                      <div className="as-color-pair">
                        <input
                          type="color"
                          value={String(val)}
                          onChange={(e) => setParams((prev) => ({ ...prev, [field.key]: e.target.value }))}
                        />
                        <code>{String(val)}</code>
                      </div>
                    </label>
                  );
                }
                const num = Number(val);
                return (
                  <label key={field.key} className="as-proc-field">
                    <div className="as-proc-field-top">
                      <span>{tc(field.label)}</span>
                      <strong>
                        {Number.isFinite(num)
                          ? field.key === "targetTris" && num === 0
                            ? t("保持原模")
                            : field.type === "integer"
                              ? Math.round(num)
                              : formatFixed(num, 2)
                          : ""}
                        {field.key === "targetTris" && num === 0 ? "" : unitText(field.unit)}
                      </strong>
                    </div>
                    <input
                      type="range"
                      min={field.min ?? 0}
                      max={field.max ?? 1}
                      step={field.step ?? (field.type === "integer" ? 1 : 0.05)}
                      value={Number.isFinite(num) ? num : 0}
                      onChange={(e) =>
                        setParams((prev) => ({
                          ...prev,
                          [field.key]:
                            field.type === "integer" ? parseInt(e.target.value, 10) : parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                );
              })}
            </div>

            <label className="as-field as-proc-name">
              <span>{t("自定义变体名称（可选）")}</span>
              <input
                type="text"
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                placeholder={mode === "current" ? t("自动命名 PBR 变体") : t("{name}（自动命名）", { name: tc(current?.name) || t("模型") })}
              />
            </label>

            {msg && <div className={`as-status-box ${msg.ok ? "ok" : "err"}`}>{msg.text}</div>}

            <button
              type="button"
              className="btn-primary as-proc-gen-btn"
              disabled={generating}
              onClick={handleGenerate}
            >
              {generating ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
              {generating
                ? t("Blender 正在编译保留 2K 贴图的 PBR 变体…")
                : mode === "current"
                  ? t("生成当前模型的 PBR 变体")
                  : t("生成 / 载入该写实 PBR 模型")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
