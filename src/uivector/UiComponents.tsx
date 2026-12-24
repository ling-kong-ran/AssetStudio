import { useLayoutEffect, useRef, useState } from "react";
import { Copy, PenLine, Trash2 } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { Words } from "../shell/FormatFields";
import { PlateHead } from "../shell/Plate";
import { familyOf } from "./fonts";
import { close, NodeIcon } from "./UiDrawers";
import { kindLabel } from "./labels";
import type { UiDocument, UiIcons, UiNode } from "./model";
import NodeView from "./NodeView";
import { PARTS, type PartKind } from "./parts";
import { expand } from "./tree";

const ROOM = { width: 88, height: 52 };
/** A component as it is drawn on an artboard, made small. */
function Thumb({ document, node, icons, picture }: { document: UiDocument; node: UiNode; icons: UiIcons; picture: (id: string) => string | undefined }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [scale, setScale] = useState(1);
  useLayoutEffect(() => {
    const at = ref.current?.firstElementChild as HTMLElement | null;
    if (at) setScale(Math.min(1, ROOM.width / Math.max(1, at.offsetWidth), ROOM.height / Math.max(1, at.offsetHeight)));
  });
  return (
    <span className="uiv-thumb" aria-hidden="true">
      <span ref={ref} style={{ scale: String(scale) }}><NodeView node={{ ...node, hidden: undefined }} ink="#808080" env={{ document, icons, picture, family: familyOf(document.fonts) }} /></span>
    </span>
  );
}

/** Components of the document, and the plain parts everything is made of. */
export function ComponentsDrawer({ document, icons, picture, sample, uses, opened, busy, target, onAdd, onUse, onOpen, onRename, onDuplicate, onRemove, onClose }: {
  document: UiDocument | null;
  icons: UiIcons;
  picture: (id: string) => string | undefined;
  /** One of its instances, which has the texts and pictures the component itself may leave open. */
  sample: (component: string) => UiNode | undefined;
  /** How often a component stands on an artboard. */
  uses: (component: string) => number;
  opened?: string;
  busy: boolean;
  target: string;
  onAdd: (kind: PartKind) => void;
  onUse: (component: string) => void;
  onOpen: (component: string) => void;
  onRename: (component: string, name: string) => void;
  onDuplicate: (component: string) => void;
  /** Why it is still there, null when it is gone. */
  onRemove: (component: string) => Promise<string | null>;
  onClose: () => void;
}) {
  const t = useT();
  const components = document?.components ?? [];
  const [said, setSaid] = useState<{ id: string; words: string } | null>(null);
  const remove = async (id: string) => {
    const words = await onRemove(id);
    setSaid(words ? { id, words } : null);
  };
  return (
    <>
      <PlateHead title={t("组件")} count={formatNumber(components.length)} onClose={onClose} closeLabel={close(t)} />
      <div className="drawer-body">
        <div className="drawer-block-title">{t("这份界面稿的组件")}</div>
        {!components.length && <p className="drawer-note">{t("选中一块面板或控件，在右侧点「做成组件」。改组件时，用到它的地方一起变。")}</p>}
        {document && components.map((one) => {
          const count = uses(one.id);
          return (
            <div key={one.id} className={"uiv-component" + (opened === one.id ? " is-open" : "")} data-component={one.id}>
              <button type="button" className="uiv-component-use" disabled={busy} title={t("插入到「{name}」", { name: target })} aria-label={t("插入组件 {name}", { name: one.name })} onClick={() => onUse(one.id)}>
                <Thumb document={document} node={sample(one.id) ?? expand(document, one.root)} icons={icons} picture={picture} />
              </button>
              <div className="uiv-component-text">
                <Words late value={one.name} spec={{ type: "text", most: 80 }} label={t("组件 {name} 的名称", { name: one.name })} onChange={(name) => onRename(one.id, name as string)} />
                <div className="drawer-row">
                  <span className="uiv-uses">{t("用了 {n} 处", { n: count })}</span>
                  <span className="btn-group">
                    <button type="button" className="ibtn cmp" disabled={busy || !count} title={count ? t("编辑组件") : t("先把它插入画板，再在画板上编辑")} aria-label={t("编辑组件 {name}", { name: one.name })} onClick={() => onOpen(one.id)}><PenLine className="i sm" /></button>
                    <button type="button" className="ibtn cmp" disabled={busy} title={t("复制组件")} aria-label={t("复制组件 {name}", { name: one.name })} onClick={() => onDuplicate(one.id)}><Copy className="i sm" /></button>
                    <button type="button" className="ibtn cmp is-danger" disabled={busy} title={t("删除组件")} aria-label={t("删除组件 {name}", { name: one.name })} onClick={() => void remove(one.id)}><Trash2 className="i sm" /></button>
                  </span>
                </div>
                {said?.id === one.id && <p className="ff-said" role="alert">{said.words}</p>}
              </div>
            </div>
          );
        })}
        <div className="drawer-block-title">{t("基础部件")}</div>
        <div className="cards uiv-prims">
          {PARTS.map((kind) => (
            <button key={kind} type="button" className="card uiv-prim" disabled={busy} onClick={() => onAdd(kind)}>
              <span className="glyph"><NodeIcon type={kind} /></span>
              <span className="title">{kindLabel(kind)}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="drawer-foot">{t("点一下插入到「{name}」", { name: target })}</div>
    </>
  );
}
