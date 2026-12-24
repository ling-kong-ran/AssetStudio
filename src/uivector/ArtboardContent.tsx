import { memo, useMemo } from "react";
import { ImageOff } from "lucide-react";
import { familyOf } from "./fonts";
import type { UiArtboard, UiDocument, UiIcons } from "./model";
import NodeView, { type NodeEnv } from "./NodeView";
import { expand } from "./tree";

/** What is drawn from beside the artboard itself. */
const SHARED = ["colors", "numbers", "fonts", "textStyles", "texts", "components"] as const;
interface Props {
  document: UiDocument;
  artboard: UiArtboard;
  icons: UiIcons;
  picture: (id: string) => string | undefined;
  locale?: string;
  /** States some controls are shown in, by id. */
  states?: NodeEnv["states"];
}

/** One artboard on the canvas, drawn again only when something on it is different. */
export default memo(function ArtboardContent({ document, artboard, ...rest }: Props) {
  const tree = useMemo(() => expand(document, artboard.root), [document, artboard]);
  const env: NodeEnv = {
    document, ...rest, family: familyOf(document.fonts),
    missing: (node) => <span className="uiv-missing"><ImageOff className="i" /><span>{node.shows}</span></span>,
  };
  return <NodeView node={tree} env={env} />;
}, ({ document: before, ...a }, { document: now, ...b }) =>
  SHARED.every((name) => before[name] === now[name]) && (Object.keys(b) as (keyof typeof b)[]).every((name) => a[name] === b[name]) && Object.keys(a).length === Object.keys(b).length);
