import { flushSync } from "react-dom";
import { createRoot } from "react-dom/client";
import type { SceneUi } from "../../types";
import { loadFonts } from "../../uivector/fonts";
import type { UiDocument, UiIcons } from "../../uivector/model";
import { bytes, fill, freshCanvas, gas, type Things } from "../../vfx/pageFiles";
import { filesOf, Interfaces } from "./interfaces";
import { loadSet, type BuiltSet } from "./set";
import type { ShotCamera } from "./shots";
import { createStills } from "./stills";

/** What the interfaces of a scene are drawn from; `files`: ids of the pictures and fonts that are there, below /files/. */
interface Over {
  rows: SceneUi[];
  documents: Record<string, UiDocument>;
  icons: UiIcons;
  files: string[];
  faces: Record<string, string>;
}
interface Opened extends Things {
  set: { about: BuiltSet; glb: string; sky: string };
  fps: number;
  over: Over | null;
}

interface Size {
  frame: number;
  width: number;
  height: number;
}

/** Lays the interfaces of a frame over a canvas of that size, and waits until everything is on the screen. */
async function covering(canvas: HTMLCanvasElement, over: Over | null) {
  const layer = Object.assign(document.body.appendChild(document.createElement("div")), { style: "position:absolute;left:0;top:0;overflow:hidden" }), root = createRoot(layer);
  if (over) {
    const { fonts, pictures } = filesOf(over.rows, over.documents), there = new Set(over.files);
    await loadFonts(over.faces, fonts.filter((file) => there.has(file)), (file) => bytes(`/files/${file}`));
    await Promise.all(pictures.filter((id) => there.has(id)).map((id) => Object.assign(new Image(), { src: `/files/${id}` }).decode()));
  }
  const picture = (id: string) => (over!.files.includes(id) ? `/files/${id}` : undefined);
  return async ({ frame, width, height }: Size) => {
    for (const element of [canvas, layer]) Object.assign(element.style, { width: `${width}px`, height: `${height}px` });
    flushSync(() => root.render(over && <Interfaces rows={over.rows} frame={frame} width={width} height={height} source={{ documents: over.documents, icons: over.icons, picture }} />));
    await Promise.all([...layer.querySelectorAll("img")].map((image) => image.decode()));
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
  };
}

/** The page behind `scene` in core_daemon/vfx/stage.py: a scene in its set, one moment after the other, for a screenshot. */
export async function open({ set: { about, glb, sky }, fps, over, ...things }: Opened) {
  const canvas = freshCanvas();
  const stills = createStills(canvas, gas, await loadSet(about, await bytes(glb), await bytes(sky)), fps);
  await fill(stills, things);
  const cover = await covering(canvas, over);
  return {
    async show(shot: Size & { camera: ShotCamera; layers?: number }) {
      stills.take(shot.frame, shot.camera, shot.width, shot.height, shot.layers);
      await cover(shot);
    },
    cost: () => stills.picture.cost,
    /** `around` of picture.ts as the bytes of its numbers. */
    around(height: number) {
      const data = new Uint8Array(stills.picture.around(height).buffer);
      let text = "";
      for (let i = 0; i < data.length; i += 0x8000) text += String.fromCharCode(...data.subarray(i, i + 0x8000));
      return btoa(text);
    },
    dispose: () => stills.dispose(),
  };
}

/** The page behind `covered` in core_daemon/vfx/stage.py: the interfaces over a picture that the view of the app has taken. */
export async function openPicture({ picture, over }: { picture: string; over: Over }) {
  const canvas = freshCanvas(), taken = await createImageBitmap(new Blob([await bytes(picture)], { type: "image/png" }));
  Object.assign(canvas, { width: taken.width, height: taken.height });
  canvas.getContext("2d")!.drawImage(taken, 0, 0);
  return { show: await covering(canvas, over), dispose: () => taken.close() };
}
