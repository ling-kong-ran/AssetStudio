import { useState } from "react";
import { formatList, t, useT, type Translate } from "../i18n";
import { saidIn } from "./fields";
import { needLabel } from "./needs";
import { Popover } from "./Popover";
import type { PackageFront, PaidWorkflow } from "./types";

/** The label of a step of a package. */
export function stepLabel(front: PackageFront, id: string): string {
  const step = Object.values(front.graphs).flatMap((graph) => graph.steps).find((one) => one.id === id);
  return step ? saidIn(step.label) : id;
}

/** When the credits come back and from when on no longer. `steps`: the labels of those that our server works out first. */
export function refundRule(steps: string[], t: Translate): string {
  if (!steps.length) return t("导出之前结束会退回点数，之后不退。");
  return steps.length === 1 ? t("「{step}」开始之前结束会退回点数，之后不退。", { step: steps[0] })
    : t("下面任何一步开始之前结束会退回点数，之后不退：{steps}。", { steps: formatList(steps, "disjunction") });
}

/** What one start costs, what it covers, and when it comes back: read before the start. */
export function priceRule({ price, front }: PaidWorkflow, t: Translate): string {
  return t("每次制作 {price} 点，到导出为止；中途重试、重画不另收。{rule}", { price, rule: refundRule(front.cloud.first.map((id) => stepLabel(front, id)), t) });
}

/** What a workflow sends to our server, step by step: in words, and each value with what it is worked out from. */
export function SentList({ front }: { front: PackageFront }) {
  const t = useT();
  const from = (source: string) => {
    const field = source.startsWith("input.") ? front.input[source.slice("input.".length)] : null;
    return field ? saidIn(field.label) : stepLabel(front, source);
  };
  return (
    <ul className="wf-sent">
      {Object.entries(front.cloud.steps).map(([id, step]) => (
        <li key={id}>
          <b>{stepLabel(front, id)}</b>
          <p>{saidIn(step.sends)}</p>
          <dl>
            {Object.entries(step.values).map(([name, sources]) => (
              <div key={name}><dt className="mono">{name}</dt><dd>{sources.length ? t("来自：{names}", { names: formatList(sources.map(from)) }) : t("固定的值")}</dd></div>
            ))}
          </dl>
        </li>
      ))}
    </ul>
  );
}

/** Opens what is sent to our server in a small panel. */
export function SentButton({ front }: { front: PackageFront }) {
  const t = useT();
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  if (!Object.keys(front.cloud.steps).length) return null;
  return (
    <>
      <button type="button" className="btn btn-quiet" data-sent aria-haspopup="dialog" aria-expanded={!!anchor}
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget.getBoundingClientRect())}>{t("发送到服务器的内容")}</button>
      {anchor && (
        <Popover keep="[data-sent]" anchor={anchor} onClose={() => setAnchor(null)} label={t("发送到服务器的内容")}>
          <div className="wf-pop-head">{t("发送到服务器的内容")}</div>
          <p>{t("只发送这里列出的内容，其他的都留在这台电脑上。")}</p>
          <SentList front={front} />
        </Popover>
      )}
    </>
  );
}

const SYSTEMS: Record<string, string> = { windows: "Windows", macos: "macOS", linux: "Linux" }; // i18n-ignore: names of systems
const CHIPS: Record<string, string> = { x64: "x64", arm64: "ARM64" };
/** "windows-x64" as a person reads it. */
const platformName = (platform: string): string => {
  const [system, chip] = platform.split("-");
  return `${SYSTEMS[system] ?? system} ${CHIPS[chip] ?? chip}`;
};

/** What the scripts of a package may do beyond computing, by the modules of core_daemon/script_check.py (`GUARDED`) they name. */
const REACHES: Array<[() => string, string[]]> = [
  [() => t("启动程序"), ["subprocess", "multiprocessing", "concurrent", "pty"]],
  [() => t("连接网络"), ["asyncio", "ftplib", "http", "imaplib", "poplib", "selectors", "smtplib", "socket", "socketserver", "ssl", "urllib", "xmlrpc"]],
  [() => t("打开浏览器"), ["webbrowser"]],
  [() => t("直接使用操作系统的功能"), ["ctypes", "mmap", "os", "signal"]],
];
/** In words, each once. A module the page does not know is named. */
const reaches = (modules: string[]): string[] => [
  ...REACHES.filter(([, names]) => names.some((name) => modules.includes(name))).map(([say]) => say()),
  ...modules.filter((name) => !REACHES.some(([, names]) => names.includes(name))).map((name) => t("使用 Python 模块 {name}", { name })),
];

/** Of a paid workflow in the flow chart, before a run: price, rule, what is sent, and what this computer needs for it. */
export function PaidFacts({ paid }: { paid: PaidWorkflow }) {
  const t = useT();
  const { front } = paid;
  // What is needed whatever is chosen on the form, and beside it what only some of the choices need.
  const every = front.needs.map((one) => one.needs.map((group) => group.join()));
  const groups = [...new Map(front.needs.flatMap((one) => one.needs).map((group) => [group.join(), group])).values()]
    // Whoever has the one has the other as well: "a dialogue model" beside "a dialogue model or an agent program".
    .filter((group, _, all) => !all.some((other) => other.length < group.length && other.every((name) => group.includes(name)) && every.every((one) => !one.includes(group.join()) || one.includes(other.join()))));
  const always = groups.filter((group) => every.every((one) => one.includes(group.join())));
  const some = groups.filter((group) => !always.includes(group));
  const rows: Array<[string, string]> = [];
  if (always.length) rows.push([t("需要准备"), formatList(always.map(needLabel))]);
  if (some.length) rows.push([t("按表单的选择还需要"), formatList(some.map(needLabel))]);
  if (front.modules.length) rows.push([t("它的脚本会"), formatList(reaches(front.modules))]);
  if (front.platforms.length) rows.push([t("支持的电脑"), formatList(front.platforms.map(platformName))]);
  return (
    <section className="wf-paid" aria-label={t("价格和说明")}>
      <div className="wf-paid-price"><b>{t("{price} 点", { price: paid.price })}</b><span className="fill">{priceRule(paid, t)}</span><SentButton front={front} /></div>
      {rows.length > 0 && <dl>{rows.map(([name, text]) => <div key={name}><dt>{name}</dt><dd>{text}</dd></div>)}</dl>}
    </section>
  );
}
