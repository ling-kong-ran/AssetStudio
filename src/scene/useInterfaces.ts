import { useCallback, useEffect, useMemo, useState } from "react";
import { apiBytes, apiJson } from "../coreApi";
import { t } from "../i18n";
import type { SceneUi } from "../types";
import { loadFonts } from "../uivector/fonts";
import { useUiFormat, type UiDocument, type UiState } from "../uivector/model";
import { fileRoute, usePictures } from "../uivector/pictures";
import { filesOf, withoutBoard, type InterfaceSource } from "./picture/interfaces";

const NOTHING = { fonts: [], pictures: [] };

/** What went wrong with these files. When others are asked for it is of no interest any more. */
function useRefused(files: string): [string[], (message: string) => void] {
  const [refused, setRefused] = useState<{ files: string; said: string[] }>({ files, said: [] });
  const say = useCallback((message: string) => setRefused((last) => ({ files, said: [...new Set([...(last.files === files ? last.said : []), message])] })), [files]);
  return [useMemo(() => (refused.files === files ? refused.said : []), [refused, files]), say];
}

/** The interfaces that a scene shows, as they are in their projects now. */
export function useInterfaces(rows: SceneUi[]): { source: InterfaceSource | null; pending: boolean; problems: string[] } {
  const key = [...new Set(rows.map(({ projectId }) => projectId))].sort().join("\n");
  const { format, error } = useUiFormat();
  const [documents, setDocuments] = useState<{ of: string; found: Record<string, UiDocument>; problems: string[] }>({ of: "", found: {}, problems: [] });
  const [again, setAgain] = useState(0);
  useEffect(() => {
    const changed = () => setAgain((n) => n + 1);
    window.addEventListener("studio-ui-changed", changed);
    return () => window.removeEventListener("studio-ui-changed", changed);
  }, []);
  useEffect(() => {
    let live = true;
    const ids = key ? key.split("\n") : [];
    void Promise.all(ids.map((id) => apiJson<UiState>(`/ui/state?projectId=${encodeURIComponent(id)}`).then(
      ({ document }) => ({ id, document, problem: "" }),
      (reason) => ({ id, document: null, problem: reason instanceof Error ? reason.message : String(reason) }),
    ))).then((all) => {
      if (!live) return;
      setDocuments({ of: key, found: Object.fromEntries(all.flatMap(({ id, document }) => (document ? [[id, document]] : []))), problems: all.flatMap(({ problem }) => problem || []) });
    });
    return () => { live = false; };
  }, [key, again]);

  const files = useMemo(() => (rows.length ? filesOf(rows, documents.found) : NOTHING), [rows, documents]);
  const [picturesRefused, pictureFailed] = useRefused(files.pictures.join(" "));
  const pictures = usePictures(files.pictures.map(fileRoute), pictureFailed);
  // Texts that shrink measure themselves, so they are drawn when their letters are there.
  const fonts = files.fonts.join(" ");
  const [fontsRefused, fontFailed] = useRefused(fonts);
  const [lettered, setLettered] = useState<string | null>(null);
  useEffect(() => {
    if (!format || !key) return;
    let live = true;
    loadFonts(format.faces, fonts ? fonts.split(" ") : [], (file) => apiBytes(fileRoute(file)))
      .catch((reason) => fontFailed(t("字体没有载入，画面上的文字用系统字体显示：{reason}", { reason: reason instanceof Error ? reason.message : String(reason) })))
      .finally(() => live && setLettered(fonts));
    return () => { live = false; };
  }, [format, key, fonts, fontFailed]);

  const picture = useCallback((id: string) => pictures[fileRoute(id)], [pictures]);
  const ready = !!format && documents.of === key && lettered === fonts;
  const source = useMemo(() => (key && ready ? { documents: documents.found, icons: format!.icons, picture } : null), [key, ready, documents, format, picture]);
  const problems = useMemo(() => {
    if (!key) return [];
    const missing = documents.of === key && !documents.problems.length ? withoutBoard(rows, documents.found).map(({ artboardId }) => t("场景里的界面 {id} 不在它的界面工程里", { id: artboardId })) : [];
    return [...(error ? [error] : []), ...documents.problems, ...missing, ...picturesRefused, ...fontsRefused];
  }, [key, rows, documents, error, picturesRefused, fontsRefused]);
  return { source, pending: !!key && !problems.length && (!ready || files.pictures.some((id) => !picture(id))), problems };
}
