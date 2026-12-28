import { apiJson } from "../coreApi";
import { isObject } from "../commandBus";
import { t } from "../i18n";
import { getEffectiveProjectId } from "../projects";

/** Read the GLB's own playback data before placing a new actor. */
export async function initialPlayback(assetId: string, clipIndex = 0) {
  const path = `/production/motion/playback/${encodeURIComponent(assetId)}?clipIndex=${clipIndex}`;
  const data = await apiJson<{ loop: boolean; hasMesh: boolean }>(path);
  if (typeof data?.loop !== "boolean" || typeof data?.hasMesh !== "boolean") throw new Error(t("读取动作循环信息失败。"));
  return data;
}

/** A binding can finish after the workshop closed or another document was opened. */
export function sceneDestination(documentId: string) {
  return { projectId: getEffectiveProjectId(), documentId };
}

export function checkDestination(destination: ReturnType<typeof sceneDestination>, current: string) {
  if (!destination.documentId || destination.documentId !== current || destination.projectId !== getEffectiveProjectId()) {
    throw new Error(t("场景或项目已切换，未添加角色。素材仍在库中，请在目标场景重新添加。"));
  }
}

/** Read only an explicit operation saved together with the job that made this asset. */
export function placement(after: unknown, documentId: string) {
  if (!isObject(after) || after.kind !== "addActor" || typeof after.projectId !== "string" ||
    typeof after.documentId !== "string" || typeof after.name !== "string" || !after.name || typeof after.open !== "boolean") {
    throw new Error(t("绑定成品已保存。后续操作记录有误，无法自动加入场景，请从 3D 模型库添加。"));
  }
  checkDestination({ projectId: after.projectId, documentId: after.documentId }, documentId);
  return { name: after.name, open: after.open };
}
