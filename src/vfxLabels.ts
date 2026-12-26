import { t } from "./i18n";
import type { VfxField, VfxFields, VfxFormat } from "./vfxFormat";

/**
 * What the fields of the effect format are called in the interface. A name that means something else inside one
 * structure has an entry with its owner: `cells.count`, `area.disc.inner`. tests/backend/vfx/test_vfx_labels.py holds this
 * table against the format.
 */
const FIELDS: Record<string, () => string> = {
  radius: () => t("半径"),
  color: () => t("颜色"),
  seed: () => t("随机种子"),
  frames: () => t("时长"),
  loop: () => t("循环"),
  repeats: () => t("预览播放次数"),
  fade: () => t("淡入淡出"),
  travel: () => t("推进速度"),
  phase: () => t("阶段"),
  marker: () => t("触发点"),
  start: () => t("起始"),
  length: () => t("持续"),
  position: () => t("位置"),
  rotation: () => t("旋转"),
  scale: () => t("缩放"),
  follow: () => t("跟随图层"),
  repeat: () => t("重复排布"),
  count: () => t("数量"),
  layout: () => t("排列"),
  extent: () => t("排列范围"),
  stagger: () => t("依次错开"),
  vary: () => t("随机差异"),
  outward: () => t("朝向外侧"),
  release: () => t("释放时段"),
  source: () => t("由其他粒子触发"),
  layer: () => t("来源图层"),
  on: () => t("触发时机"),
  area: () => t("出生范围"),
  shell: () => t("只在表面"),
  "area.disc.inner": () => t("空心半径"),
  "mask.disc.inner": () => t("实心半径"),
  size: () => t("尺寸"),
  "particles.size": () => t("出生大小"),
  end: () => t("终点"),
  direction: () => t("发射方向"),
  spread: () => t("扩散角"),
  speed: () => t("初速度"),
  life: () => t("寿命"),
  gravity: () => t("重力"),
  drag: () => t("空气阻力"),
  grow: () => t("大小变化"),
  draw: () => t("粒子形态"),
  turn: () => t("自转速度"),
  "point.turn": () => t("绕位置转动"),
  arm: () => t("到转动中心的距离"),
  aspect: () => t("长宽比"),
  smear: () => t("运动拉长"),
  shape: () => t("形体"),
  detail: () => t("细节强度"),
  "shape.chunk.detail": () => t("棱面细分"),
  rough: () => t("轮廓起伏"),
  stretch: () => t("三轴比例"),
  taper: () => t("收尖"),
  profile: () => t("侧面轮廓"),
  sweep: () => t("环绕角度"),
  twist: () => t("扭转"),
  sides: () => t("边数"),
  smooth: () => t("平滑"),
  path: () => t("路径"),
  heldBy: () => t("由外部点带动"),
  width: () => t("宽度"),
  tile: () => t("单张图案长度"),
  "shape.tube.width": () => t("直径"),
  "mask.ring.width": () => t("线宽"),
  "mask.cells.width": () => t("缝隙宽度"),
  outline: () => t("轮廓点"),
  thickness: () => t("厚度"),
  bevel: () => t("倒角程度"),
  asset: () => t("模型编号"),
  spin: () => t("翻滚速度"),
  "vortex.spin": () => t("环绕速度"),
  collide: () => t("地面碰撞"),
  bounce: () => t("弹起"),
  friction: () => t("摩擦"),
  turbulence: () => t("湍流"),
  "turbulence.scale": () => t("涡流大小"),
  strength: () => t("强度"),
  "shake.strength": () => t("晃动幅度"),
  vortex: () => t("旋涡"),
  pull: () => t("向心力"),
  wind: () => t("风"),
  attached: () => t("随图层移动"),
  trail: () => t("粒子拖尾"),
  "trail.length": () => t("拖尾时长"),
  look: () => t("外观"),
  blend: () => t("混合方式"),
  colorBy: () => t("颜色随"),
  glow: () => t("亮度"),
  opacity: () => t("不透明度"),
  mask: () => t("图案"),
  softness: () => t("边缘柔和"),
  variation: () => t("长短差异"),
  core: () => t("中心大小"),
  head: () => t("前端圆度"),
  tail: () => t("尾端收细"),
  hollow: () => t("镂空"),
  roundness: () => t("边的弧度"),
  irregular: () => t("不规则"),
  invert: () => t("只画缝隙"),
  lumps: () => t("团块密度"),
  ragged: () => t("边缘破碎"),
  ends: () => t("两端渐隐"),
  texture: () => t("贴图"),
  grid: () => t("序列帧列与行"),
  cycles: () => t("播放遍数"),
  noise: () => t("流动细节"),
  type: () => t("类型"),
  "noise.scale": () => t("重复密度"),
  flow: () => t("流动速度"),
  amount: () => t("明暗强度"),
  warp: () => t("扭曲强度"),
  erode: () => t("溶解"),
  reveal: () => t("显现"),
  edge: () => t("溶解边缘柔和"),
  rim: () => t("轮廓光"),
  roughness: () => t("粗糙度"),
  metallic: () => t("金属度"),
  points: () => t("经过的点"),
  rise: () => t("上升高度"),
  shrink: () => t("半径收缩"),
  jitter: () => t("抖动幅度"),
  branches: () => t("分支数"),
  hold: () => t("每次保持"),
  seconds: () => t("回溯时长"),
  facing: () => t("朝向"),
  relief: () => t("起伏高度"),
  field: () => t("气体分布"),
  play: () => t("播放进度"),
  top: () => t("顶部宽度"),
  falloff: () => t("向上变淡"),
  "simulated.seconds": () => t("录像时长"),
  steady: () => t("持续流动并循环"),
  "simulated.source": () => t("气源"),
  "source.sphere.inner": () => t("空心半径"),
  "source.disc.inner": () => t("空心半径"),
  height: () => t("气源高度"),
  open: () => t("气源开启占比"),
  patches: () => t("气源疏密"),
  grain: () => t("疏密颗粒大小"),
  velocity: () => t("喷出速度"),
  "simulated.outward": () => t("向外速度"),
  swell: () => t("膨胀"),
  "simulated.life": () => t("消散时间"),
  lift: () => t("上升力"),
  "turbulence.size": () => t("涡流大小"),
  heavy: () => t("比空气重"),
  cohesion: () => t("内聚"),
  detailScale: () => t("细节密度"),
  drift: () => t("细节飘动"),
  emission: () => t("发光气体"),
  scattering: () => t("受光气体"),
  density: () => t("浓度"),
  intensity: () => t("光强"),
  range: () => t("照射距离"),
  "shake.range": () => t("影响距离"),
  flicker: () => t("闪烁幅度"),
  flickerRate: () => t("闪烁频率"),
  shadows: () => t("投射阴影"),
  roll: () => t("倾斜角度"),
  rate: () => t("晃动频率"),
};

const OPTIONS: Record<string, () => string> = {
  "layout.line": () => t("直线"),
  "layout.ring": () => t("环形"),
  "layout.scatter": () => t("散布"),
  "on.land": () => t("落地时"),
  "on.death": () => t("消失时"),
  "area.point": () => t("一点"),
  "area.sphere": () => t("球形"),
  "area.disc": () => t("圆盘"),
  "area.box": () => t("方盒"),
  "area.line": () => t("线段"),
  "direction.axis": () => t("沿自身竖轴"),
  "direction.outward": () => t("由中心向外"),
  "direction.random": () => t("随机"),
  "draw.sprite": () => t("朝向镜头的图案"),
  "draw.streak": () => t("沿运动拉长的图案"),
  "draw.solid": () => t("立体形体"),
  "shape.chunk": () => t("多面块"),
  "shape.revolve": () => t("旋转体"),
  "shape.tube": () => t("管"),
  "shape.plate": () => t("平板"),
  "shape.asset": () => t("素材库模型"),
  "blend.add": () => t("发光叠加"),
  "blend.mix": () => t("覆盖"),
  "blend.lit": () => t("受场景光照"),
  "blend.refract": () => t("扭曲背景"),
  "colorBy.life": () => t("时间"),
  "colorBy.value": () => t("图案明暗"),
  "colorBy.along": () => t("沿形状"),
  "mask.disc": () => t("圆"),
  "mask.ring": () => t("圆环"),
  "mask.rays": () => t("放射线"),
  "mask.streak": () => t("条形"),
  "mask.polygon": () => t("多边形"),
  "mask.cells": () => t("网格"),
  "mask.puff": () => t("团状"),
  "mask.band": () => t("带状"),
  "mask.full": () => t("铺满"),
  "mask.image": () => t("贴图"),
  "type.clouds": () => t("云絮"),
  "type.cells": () => t("网格"),
  "type.streaks": () => t("条纹"),
  "type.veins": () => t("脉络"),
  "path.points": () => t("自定义点"),
  "path.arc": () => t("弧线"),
  "path.bolt": () => t("跳动折线"),
  "path.wake": () => t("自身运动轨迹"),
  "facing.camera": () => t("始终朝向镜头"),
  "facing.flat": () => t("平放"),
  "field.simulated": () => t("按参数模拟"),
  "source.sphere": () => t("球形"),
  "source.disc": () => t("圆盘"),
  "field.ellipsoid": () => t("椭球"),
  "field.column": () => t("柱"),
  "field.slab": () => t("平铺层"),
  "field.torus": () => t("环"),
};

const EASES: Record<string, () => string> = {
  linear: () => t("匀速"),
  in: () => t("渐快"),
  out: () => t("渐慢"),
  smooth: () => t("平滑"),
  hold: () => t("停住再跳"),
};

const KINDS: Record<string, () => string> = {
  particles: () => t("粒子"),
  ribbon: () => t("条带"),
  surface: () => t("平面"),
  mesh: () => t("形体"),
  volume: () => t("体积"),
  light: () => t("灯光"),
  shake: () => t("震屏"),
};

const UNITS: Record<string, () => string> = {
  m: () => "m",
  s: () => "s",
  deg: () => "°",
  "m/s": () => "m/s",
  "m/s2": () => "m/s²",
  "deg/s": () => "°/s",
  "repeats/s": () => "/s",
  "1/s": () => "/s",
  frames: () => t("帧"),
};

/** `owner` is the way to the field without layer and list numbers, for example `look.mask.disc`. */
export function fieldLabel(owner: string, name: string): string {
  const parts = [...owner.split("."), name];
  for (let from = 0; from < parts.length; from++) {
    const label = FIELDS[parts.slice(from).join(".")];
    if (label) return label();
  }
  return name;
}
export const optionLabel = (field: string, option: string) => OPTIONS[`${field}.${option}`]?.() ?? option;
export const easeLabel = (ease: string) => EASES[ease]?.() ?? ease;
export const kindLabel = (kind: string) => KINDS[kind]?.() ?? kind;
export const unitLabel = (unit: string | undefined) => (unit ? (UNITS[unit]?.() ?? unit) : "");

/** A path of the checker (`layers[2].look.mask.count`) in the words of the interface. */
export function problemPlace(path: string, layers: readonly { name: string }[]): string {
  const steps = path.replace(/\[(\d+)\]/g, ".$1").split(".");
  const owner: string[] = [];
  const words: string[] = [];
  let at = 0;
  if (steps[0] === "layers" && layers[Number(steps[1])]) {
    words.push(layers[Number(steps[1])].name);
    at = 2;
  } else if (steps[0] === "design" || steps[0] === "graph") at = 1;
  for (const step of steps.slice(at)) {
    if (/^\d+$/.test(step)) words.push(`#${Number(step) + 1}`);
    else {
      words.push(fieldLabel(owner.join("."), step));
      owner.push(step);
    }
  }
  return words.join(" › ");
}

export type { VfxField, VfxFields, VfxFormat };
