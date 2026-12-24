import { t } from "../i18n";
import type { FieldSpecs, FieldValues } from "../shell/FormatFields";
import type { SoundFormat, SoundLayer } from "./model";

/** What the fields of a sound design are called in the interface. A name that means something else in one place has an
 * entry with its owner: `noise.slope`. tests/sounds.spec.ts holds these tables against the format. */
const FIELDS: Record<string, () => string> = {
  seconds: () => t("时长"),
  loop: () => t("循环播放"),
  loudness: () => t("响度"),
  marks: () => t("关键时刻"),
  vary: () => t("每条变体的差异"),
  space: () => t("空间混响"),
  t: () => t("时刻"),
  name: () => t("名称"),
  shows: () => t("听到什么"),
  onset: () => t("此刻有声音响起"),
  pitch: () => t("音高"),
  gain: () => t("音量"),
  time: () => t("时间"),
  tilt: () => t("明暗"),
  "space.seconds": () => t("余响时间"),
  damping: () => t("高频吸收"),
  early: () => t("首次反射"),
  amount: () => t("混响量"),
  repeat: () => t("重复回声"),
  every: () => t("间隔"),
  fall: () => t("每次减弱"),
  start: () => t("开始"),
  attack: () => t("渐入"),
  source: () => t("声源"),
  slope: () => t("高频多少"),
  harmonics: () => t("泛音"),
  odd: () => t("只有奇数泛音"),
  partials: () => t("逐个泛音"),
  ratio: () => t("音高倍数"),
  fade: () => t("消失时间"),
  fm: () => t("调频"),
  index: () => t("调频深度"),
  spread: () => t("多声部"),
  voices: () => t("声部数"),
  cents: () => t("失谐"),
  events: () => t("逐次敲击"),
  "hits.rate": () => t("每秒次数"),
  uneven: () => t("不均匀"),
  strike: () => t("接触时间"),
  modes: () => t("振动音"),
  freq: () => t("频率"),
  ring: () => t("余音时间"),
  bend: () => t("音高滑动"),
  noise: () => t("噪声部分"),
  scatter: () => t("每次的差异"),
  spot: () => t("敲击位置"),
  clip: () => t("录音"),
  from: () => t("录音起点"),
  to: () => t("录音终点"),
  speed: () => t("播放速度"),
  reverse: () => t("倒放"),
  "clip.repeat": () => t("接续重复"),
  resonances: () => t("共鸣"),
  q: () => t("窄度"),
  filters: () => t("滤波"),
  type: () => t("类型"),
  drive: () => t("过载"),
  moves: () => t("起伏"),
  rate: () => t("每秒来回"),
  shape: () => t("形状"),
  filter: () => t("滤波频率"),
  pan: () => t("左右位置"),
  together: () => t("同步分组"),
  width: () => t("宽度"),
  send: () => t("进入混响"),
};
const HINTS: Record<string, () => string> = {
  seconds: () => t("只响一次的声音到这里之后，余音会自己散去。"),
  loop: () => t("结尾会无缝接回开头。"),
  loudness: () => t("最响的 0.4 秒有多响，循环的声音按整段算。几十毫秒的短促声音很难超过 -24。"),
  vary: () => t("同一个声音反复播放时，每条变体最多偏离多少。"),
  tilt: () => t("整个声音更亮或更闷。"),
  damping: () => t("高于这个频率的回声很快消失：软墙和空气约 2000，裸石约 8000。"),
  early: () => t("到最近的墙来回需要多久，每米约 3 毫秒。"),
  amount: () => t("0 只有原声，0.15 像在室内，1 只有回声。"),
  slope: () => t("0 是平直的嘶声，-3 像水流，-6 是低沉的隆隆声。"),
  "harmonics.slope": () => t("泛音减弱得多快：-6 像蜂鸣，-12 柔和，-24 接近纯音。"),
  index: () => t("0 没有变化，1 更暖，5 刺耳。"),
  uneven: () => t("0 像机器，0.1 像手，1 完全随机，2 一阵一阵。"),
  strike: () => t("0.05 像钢碰玻璃，0.5 像木头，3 像拳头。越长越闷。"),
  bend: () => t("余音里音高滑动多少。"),
  spot: () => t("每次像敲在不同的位置。"),
  speed: () => t("像磁带一样：2 倍时音高翻倍，长度减半。"),
  q: () => t("越大越窄：1 很宽，5 像喉咙，30 像口哨。"),
  drive: () => t("声音更密、更粗、更亮，让低音在小喇叭上也听得见。"),
  together: () => t("写同一个词的随机起伏会一起动。"),
  width: () => t("0 是一个点，适合放进 3D 场景；1 包围听者。"),
  gain: () => t("0 时各层听起来差不多响。"),
};
const OPTIONS: Record<string, () => string> = {
  noise: () => t("噪声"),
  tone: () => t("音调"),
  hits: () => t("敲击"),
  clip: () => t("录音"),
  low: () => t("低通"),
  high: () => t("高通"),
  band: () => t("带通"),
  peak: () => t("峰值"),
  shelf: () => t("高频搁架"),
  sine: () => t("平滑来回"),
  random: () => t("随机"),
  square: () => t("两端跳变"),
  ramp: () => t("升到顶再落下"),
};
const named = (table: Record<string, () => string>, owner: string, name: string) => (table[`${owner}.${name}`] ?? table[name])?.();
export const soundField = (owner: string, name: string) => named(FIELDS, owner, name) ?? name;
export const soundHint = (owner: string, name: string) => (owner === "layers" || name !== "gain" ? named(HINTS, owner, name) : undefined);
export const soundOption = (name: string) => OPTIONS[name]?.() ?? name;

/** The values with which a field changes nothing: what it begins with when a person adds it. */
const NEUTRAL: Record<string, unknown> = {
  "layers.start": 0, "layers.attack": 0, "layers.drive": 0, "layers.pan": 0, "layers.width": 0, "layers.send": 1,
  "vary.pitch": 0, "vary.gain": 0, "vary.time": 0, "vary.tilt": 0,
  "scatter.gain": 0, "scatter.pitch": 0, "scatter.spot": 0, "scatter.time": 0,
  "moves.pitch": 0, "moves.filter": 0, "moves.gain": 0, "moves.pan": 0,
  "hits.uneven": 0, "hits.bend": 0, "events.gain": 0, "events.pitch": 0, "clip.speed": 1, "filters.q": 0.7, "filters.gain": 0,
};
export const neutral = (owner: string, name: string): unknown => NEUTRAL[`${owner}.${name}`];

/** Fields that exclude or need each other, as the check of the daemon has them. */
export function fits(format: SoundFormat, layer: SoundLayer | undefined, owner: string, name: string, values: FieldValues): boolean {
  const has = (field: string) => values[field] !== undefined;
  const lone: Record<string, string> = { "hits.events": "rate", "hits.rate": "events", "tone.harmonics": "partials", "tone.partials": "harmonics" };
  const other = lone[`${owner}.${name}`];
  if (other) return !has(other);
  if (owner === "hits" && name === "uneven") return has("rate");
  if (owner === "scatter" && name === "time") return !!layer?.source.events;
  if (owner === "filters" && name === "gain") return format.withGain.includes(values.type as string);
  if (owner === "moves" && name === "pitch") return !!layer && format.pitched.includes(layer.source.type);
  if (owner === "moves" && name === "filter") return !!layer && !!(layer.resonances || layer.filters);
  if (owner === "moves" && name === "together") return values.shape === "random";
  return true;
}

/** A plain layer to begin with, of one kind of source. Everything in it is on show and to be changed. */
export function plainLayer(source: string, format: SoundFormat, name: string, loop: boolean): SoundLayer {
  const begin: Record<string, FieldValues> = {
    noise: { slope: 0 },
    tone: { pitch: 440 },
    hits: { events: [{ t: 0 }], strike: 0.5, modes: [{ freq: 440, gain: 0, ring: 0.3 }] },
  };
  return { name, gain: loop ? 0 : [[0, 0], [1, format.silent]], source: { type: source, ...begin[source] } };
}
export const PLAIN = ["noise", "tone", "hits"];

/** Whether a source has all it needs to sound; what is still open is not rendered. */
export function complete(source: SoundLayer["source"]): boolean {
  if (source.type !== "hits") return true;
  return (source.events !== undefined) !== (source.rate !== undefined) && (source.modes !== undefined || source.noise !== undefined);
}
/** A layer after a change of the form: a filter has a gain when its type has one, and only then. */
export function settled(format: SoundFormat, layer: SoundLayer): SoundLayer {
  const filters = layer.filters as FieldValues[] | undefined;
  if (!filters) return layer;
  return {
    ...layer,
    filters: filters.map(({ gain, ...rest }) => (format.withGain.includes(rest.type as string) ? { ...rest, gain: gain ?? neutral("filters", "gain") } : rest)),
  };
}
export const layerSpecs = (format: SoundFormat): FieldSpecs => format.fields.layers.fields!;
