import { useState, type ChangeEvent, type DragEvent } from "react";
import { Loader2, Upload } from "lucide-react";
import { t, useT } from "../i18n";
import { uploadAsset } from "../coreApi";
import { messageOf, type useProduction } from "../useProduction";
import { PlateHead } from "../shell/Plate";

type Production = ReturnType<typeof useProduction>;

export const MODEL_IMPORT_ACCEPT = ".glb,.gltf,.fbx,.obj,.stl,.ply,.usd,.usda,.usdc,.usdz,.dae,.blend";

/** Local 3D model import state (supports GLB directly and auto-converts FBX/OBJ/STL/PLY/USD/DAE/BLEND via Blender). */
export function useModelImport(prod: Production, onImported: (assetId: string) => void) {
  const [importing, setImporting] = useState(false);

  async function importFile(file: File | null | undefined) {
    if (!file || importing) return;
    setImporting(true);
    prod.setError("");
    try {
      const created = await uploadAsset(file, "local");
      prod.setNotice(t("已导入模型：{name}", { name: created.name }));
      onImported(created.id);
      await prod.refresh(created.id);
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setImporting(false);
    }
  }

  async function handleUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    await importFile(file);
  }

  return { importing, importFile, handleUpload };
}

/** The 导入 drawer: pick or drop any local 3D model file directly into the project library. */
export default function ImportDrawer({ imp, onClose }: { imp: ReturnType<typeof useModelImport>; onClose: () => void }) {
  const t = useT();
  const [dragOver, setDragOver] = useState(false);

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) void imp.importFile(file);
  }

  return (
    <>
      <PlateHead title={t("导入本地模型")} onClose={onClose} closeLabel={t("收起左侧面板")} />
      <div
        className="drawer-body drawer-form"
        onDragOver={(e) => {
          if (e.dataTransfer?.types?.includes("Files")) {
            e.preventDefault();
            setDragOver(true);
          }
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <div className={"drawer-card" + (dragOver ? " is-attention" : "")}>
          <label className="btn btn-secondary has-icon block drawer-file">
            {imp.importing ? <Loader2 className="i spin" /> : <Upload className="i" />}
            {imp.importing ? t("正在导入并转换…") : t("选择或拖入 3D 模型文件")}
            <input type="file" accept={MODEL_IMPORT_ACCEPT} disabled={imp.importing} onChange={imp.handleUpload} />
          </label>
          <p className="drawer-note">
            {t("支持 GLB、GLTF、FBX、OBJ、STL、PLY、USD / USDZ、DAE、BLEND。")}
          </p>
          <p className="drawer-note">
            {t("GLB 直接入库；其余格式会通过本机 Blender 自动转为 GLB，保留骨骼与材质。")}
          </p>
        </div>
      </div>
    </>
  );
}
