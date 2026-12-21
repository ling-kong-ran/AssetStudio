import { FolderInput } from "lucide-react";
import type { ContextMenuEntry } from "./ContextMenu";
import { t } from "./i18n";
import {
  getProjectsSnapshot,
  moveItemsToProject,
  type ProjectItemKind,
} from "./projects";

/**
 * Builds the "移动到项目" submenu entry for any library item's context menu.
 * Returns null if projects haven't loaded yet.
 */
export function buildMoveToProjectEntry(
  kind: ProjectItemKind,
  ids: string[],
  currentProjectId?: string | null,
  callbacks?: {
    onMoved?: (targetProjectName: string, count: number) => void;
    onError?: (msg: string) => void;
  },
): ContextMenuEntry | null {
  const snap = getProjectsSnapshot();
  const activeProjects = snap.projects.filter((p) => !p.archived);
  if (activeProjects.length === 0 || ids.length === 0) return null;

  const isMulti = ids.length > 1;
  return {
    type: "submenu",
    label: isMulti ? t("移动到项目 ({n})", { n: ids.length }) : t("移动到项目"),
    icon: <FolderInput size={13} />,
    items: activeProjects.map((proj) => {
      const sameOwner = !isMulti && Boolean(currentProjectId) && currentProjectId === proj.id;
      return {
        label: proj.name,
        checked: sameOwner,
        disabled: sameOwner,
        onClick: () => {
          void moveItemsToProject(proj.id, kind, ids)
            .then((res) => callbacks?.onMoved?.(proj.name, res.count))
            .catch((err) =>
              callbacks?.onError?.(err instanceof Error ? err.message : t("移动失败")),
            );
        },
      };
    }),
  };
}
