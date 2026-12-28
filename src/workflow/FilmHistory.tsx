import { useEffect, useRef, useState } from "react";
import { Download, Film } from "lucide-react";
import { useT } from "../i18n";
import { Select } from "../shell/Plate";
import { messageOf } from "../useProduction";
import { saveRunFile } from "./Shown";
import { Modal } from "./ui";
import { workflowApi } from "./api";
import VideoReview from "./VideoReview";
import type { RunScreenings } from "./types";

/** Reopen the actual films in the running or finished workflow, without resuming a gate or editing its notes. */
function Films({ id, close }: { id: string; close: () => void }) {
  const t = useT();
  const [archive, set] = useState<RunScreenings>();
  const [which, select] = useState(0);
  const [version, change] = useState<number>();
  const [failure, fail] = useState("");
  const [saving, save] = useState("");
  const position = useRef(0);
  useEffect(() => {
    let live = true;
    workflowApi.screenings(id).then(result => { if (live) set(result); })
      .catch(error => { if (live) fail(messageOf(error)); });
    return () => { live = false; };
  }, [id]);

  const group = archive?.groups[which];
  const film = group?.versions.find(v => v.data.clip.version === (version ?? group.current)) ?? group?.versions.at(-1);
  const warnings = archive?.warnings.map(text => <div role="alert" key={text} className="bad">{text}</div>);
  if (!archive || !group || !film) return <Modal label={t("回看审片记录")} onClose={close}>
    {warnings}
    {failure ? <div className="bad" role="alert">{failure}</div> :
      <p role="status">{archive ? t("这次制作没有保存原速视频") : t("读取中…")}</p>}
  </Modal>;
  const { clip } = film.data;
  const controls = <div className="wf-film-history">
    {archive.groups.length > 1 && <Select label={t("审片对象")} value={String(which)}
      options={archive.groups.map((part, index) => ({ value: String(index), label: part.component ?? part.versions[0].subject }))}
      title={group.title} onChange={value => { select(Number(value)); change(undefined); save(""); position.current = 0; }} />}
    <div className="wf-film-editions">
      <Select label={t("审片版本")} value={String(clip.version)}
        options={group.versions.map(({ data }) => ({ value: String(data.clip.version),
          label: data.clip.version === group.current ? t("第 {n} 版 · 当前", { n: data.clip.version }) : t("第 {n} 版", { n: data.clip.version }) }))}
        onChange={value => { change(Number(value)); save(""); }} />
      <button type="button" className="ibtn" aria-label={t("保存原速视频")} title={t("保存原速视频")} onClick={() => {
        save("");
        saveRunFile(group.id, clip.src, `review-v${clip.version}.webm`).catch(error => save(messageOf(error)));
      }}><Download className="i" /></button>
    </div>
    <span className="wf-fine">{film.subject} · {clip.count} F · {clip.fps} fps</span>
    {warnings}
    {saving && <div role="alert" className="bad">{saving}</div>}
  </div>;
  return <VideoReview key={group.id + "/" + group.node + "/" + clip.src} request={{ runId: group.id, items: film.items, data: film.data }}
    component={group.node === "component_preview" && group.component ? group.component : undefined}
    canTrial={group.current === clip.version && !!group.canTrial}
    start={{frame: position.current}} onClose={close} history={{ film, controls, position: frame => { position.current = frame; } }} />;
}

export function FilmHistory({ id }: { id: string }) {
  const [open, show] = useState(false);
  const t = useT();
  return <>
    <button type="button" className="ibtn cmp" aria-haspopup="dialog" aria-label={t("回看审片记录")} title={t("回看审片记录")}
      onClick={() => show(true)}><Film className="i" /></button>
    {open && <Films id={id} close={() => show(false)} />}
  </>;
}
