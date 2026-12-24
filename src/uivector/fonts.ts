/** The fonts of interface documents in a page: the canvas and the pages without a window register them the same way. */
export const DEFAULT_FAMILY = "Studio Interface";
/** The weights each face of the default font stands for. */
const RANGE: Record<string, string> = { 400: "1 449", 500: "450 549", 600: "550 1000" };

const known = new Map<string, Promise<unknown>>();
function face(family: string, key: string, source: () => Promise<ArrayBuffer>, weight?: string): Promise<unknown> {
  const name = `${family} ${key}`;
  if (!known.has(name)) {
    known.set(name, source().then((data) => new FontFace(family, data, weight ? { weight } : {}).load()).then((made) => document.fonts.add(made)).catch((error) => {
      known.delete(name);
      throw error;
    }));
  }
  return known.get(name)!;
}

const own = (file: string) => `ui-${file.replace(".", "-")}`;

/** Registers the default font and the files of a document's fonts. */
export function loadFonts(faces: Record<string, string>, files: string[], read: (file: string) => Promise<ArrayBuffer>): Promise<unknown> {
  return Promise.all([
    ...Object.entries(faces).map(([weight, file]) => face(DEFAULT_FAMILY, weight, () => read(file), RANGE[weight])),
    ...files.map((file) => face(own(file), file, () => read(file))),
  ]);
}

export const familyOf = (fonts: Record<string, { file: string }>) => (font?: string) =>
  `${font ? `"${own(fonts[font].file)}", ` : ""}"${DEFAULT_FAMILY}", sans-serif`;
