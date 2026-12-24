import { memo, useMemo } from "react";
import type { SceneUi } from "../../types";
import { familyOf } from "../../uivector/fonts";
import type { UiDocument, UiIcons } from "../../uivector/model";
import NodeView from "../../uivector/NodeView";
import { expand, walk } from "../../uivector/tree";

/** What the interfaces of a scene are drawn from. */
export interface InterfaceSource {
  /** By the project of the row. */
  documents: Record<string, UiDocument>;
  icons: UiIcons;
  /** Address of a picture of a document; undefined when it is not there. */
  picture: (id: string) => string | undefined;
}

const boardOf = (row: SceneUi, documents: InterfaceSource["documents"]) => documents[row.projectId]?.artboards.find(({ id }) => id === row.artboardId);

/** The rows that are seen at a frame, the uppermost last. */
export const interfacesAt = (rows: readonly SceneUi[], frame: number, documents: InterfaceSource["documents"]) =>
  rows.filter((row) => frame >= row.from && frame < row.to && boardOf(row, documents)).sort((a, b) => a.order - b.order);

/** Rows whose artboard is not there. */
export const withoutBoard = (rows: readonly SceneUi[], documents: InterfaceSource["documents"]) => rows.filter((row) => !boardOf(row, documents));

/** Fonts and pictures that must be there before the interfaces are drawn. */
export function filesOf(rows: readonly SceneUi[], documents: InterfaceSource["documents"]) {
  const used = [...new Set(rows.map(({ projectId }) => projectId))].flatMap((id) => documents[id] ?? []);
  const nodes = rows.flatMap((row) => {
    const board = boardOf(row, documents);
    return board ? [...walk(expand(documents[row.projectId], board.root))] : [];
  });
  return {
    fonts: [...new Set(used.flatMap(({ fonts }) => Object.values(fonts).map(({ file }) => file)))].sort(),
    pictures: [...new Set(nodes.flatMap(({ asset }) => asset ?? []))].sort(),
  };
}

/** How a game shows a screen: as large as its artboard fits into the picture, what is left over goes to the parts that fill. */
function pageOf(board: { width: number; height: number }, width: number, height: number) {
  const scale = Math.min(width / board.width, height / board.height);
  return { scale, width: width / scale, height: height / scale };
}

const Board = memo(function Board({ document, artboard, icons, picture, width, height }: Omit<InterfaceSource, "documents"> & { document: UiDocument; artboard: string; width: number; height: number }) {
  const board = document.artboards.find(({ id }) => id === artboard)!, page = pageOf(board, width, height);
  const tree = useMemo(() => expand(document, board.root), [document, board]);
  return (
    <div data-interface={artboard} style={{ position: "absolute", left: 0, top: 0, width: page.width, height: page.height, overflow: "hidden", transform: `scale(${page.scale})`, transformOrigin: "0 0" }}>
      <NodeView node={tree} env={{ document, icons, picture, family: familyOf(document.fonts) }} />
    </div>
  );
});

/** The interfaces of a scene over a picture of this size at a frame. */
export function Interfaces({ rows, frame, width, height, source: { documents, ...source } }: { rows: readonly SceneUi[]; frame: number; width: number; height: number; source: InterfaceSource }) {
  return interfacesAt(rows, frame, documents).map((row) => (
    <Board key={row.id} {...source} document={documents[row.projectId]} artboard={row.artboardId} width={width} height={height} />
  ));
}
