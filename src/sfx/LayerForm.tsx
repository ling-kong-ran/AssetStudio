import { useState } from "react";
import { useT } from "../i18n";
import { Select, type SelectOption } from "../shell/Plate";
import FormatFields, { type EditorProps, type FieldForm, type FieldSpecs, type FieldValues } from "../shell/FormatFields";
import { LayerGlyph } from "./LayerDesk";
import { complete, fits, layerSpecs, neutral, settled, soundField, soundHint, soundOption } from "./labels";
import type { SoundDesign, SoundFormat, SoundLayer } from "./model";

/** A recording a layer can play: its name in the design, what it is called, and how long it is when that is known. */
export interface Recording extends SelectOption { seconds?: number }

const without = (values: FieldValues, name: string): FieldValues => Object.fromEntries(Object.entries(values).filter(([key]) => key !== name));
const put = (values: FieldValues, name: string, next: unknown) => (next === undefined ? without(values, name) : { ...values, [name]: next });

function formOf(format: SoundFormat, layer: SoundLayer | undefined, editors: FieldForm["editors"]): FieldForm {
  return {
    label: soundField, hint: soundHint, option: soundOption, begin: neutral, editors,
    fits: (owner, name, values) => fits(format, layer, owner, name, values),
  };
}

/** What makes the sound of a layer. It stays the kind it is: another kind is another layer. What still lacks something is
 * kept here and does not reach the design; it goes when the source it belongs to is another one, as after an undo. */
function Source({ value, spec, form, said, onChange, recordings }: EditorProps & { recordings: Recording[] }) {
  const t = useT();
  const source = value as SoundLayer["source"];
  const [open, setOpen] = useState<{ of: SoundLayer["source"]; all: SoundLayer["source"] } | null>(null);
  const draft = open?.of === source ? open.all : null, shown = draft ?? source;
  const change = (name: string, next: unknown) => {
    const all = put(shown, name, next) as SoundLayer["source"];
    if (name === "clip") {
      // Another recording is taken whole.
      const { seconds } = recordings.find((one) => one.value === next)!;
      all.from = 0;
      if (seconds !== undefined) all.to = seconds;
    }
    const ready = complete(all);
    setOpen(ready ? null : { of: source, all });
    if (ready) onChange(all);
  };
  return (
    <div className="ff-group">
      <p className="sfx-kind"><LayerGlyph source={source.type} />{soundOption(source.type)}</p>
      <FormatFields form={form} owner={source.type} specs={(spec.options as Record<string, FieldSpecs>)[source.type]} values={shown} said={said} onChange={change} />
      {draft && <p className="section-note" role="status">{t("还缺：逐次敲击或每秒次数选一个，振动音或噪声部分至少有一个。补上后才会发声。")}</p>}
    </div>
  );
}

/** The fields of one layer. */
export function LayerForm({ format, layer, recordings, said, onChange }: { format: SoundFormat; layer: SoundLayer; recordings: Recording[]; said: Record<string, string>; onChange: (layer: SoundLayer) => void }) {
  const form = formOf(format, layer, {
    variant: (props) => <Source {...props} recordings={recordings} />,
    clip: ({ value, label, onChange: pick }) => <Select className="fill" label={label} value={value as string} options={recordings} onChange={pick} />,
  });
  return <FormatFields form={form} owner="layers" specs={layerSpecs(format)} values={layer} said={said} onChange={(name, next) => onChange(settled(format, put(layer, name, next) as SoundLayer))} />;
}

/** The fields of the sound as a whole. */
export function SoundForm({ format, design, said, onChange }: { format: SoundFormat; design: SoundDesign; said: Record<string, string>; onChange: (design: SoundDesign) => void }) {
  return <FormatFields form={formOf(format, undefined, undefined)} owner="design" specs={without(format.fields, "layers") as FieldSpecs} values={design} said={said} onChange={(name, next) => onChange(put(design, name, next) as SoundDesign)} />;
}

