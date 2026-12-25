import { AlertCircle } from "lucide-react";
import { useT } from "../i18n";

export type ReferenceForm = "path" | "base64";

/** Which inputs of the picture tool of an MCP channel take what, by their names; null is what nobody has said. `size`: one input for a
 *  text like 2048x1024, two for the width and the height, none for a tool that takes no size. */
export interface ToolInputs {
  description: string | null;
  size: string[] | null;
  references: string | null;
  form: ReferenceForm | null;
}

/** A tool of the server: what the types of its inputs settle, and what there is to choose from. */
export interface ToolReading {
  name: string;
  settled: ToolInputs;
  descriptions: string[];
  sizes: string[];
  numbers: string[];
  references: string[];
  forms: Record<string, ReferenceForm>;
}

export const NO_TOOL_INPUTS: ToolInputs = { description: null, size: null, references: null, form: null };

interface Option {
  value: string;
  label: string;
}

/** `settled`: what stands there when the person chooses nothing. */
function Choice({ label, value, settled, options, onChange }: {
  label: string;
  value: string;
  settled?: string;
  options: Option[];
  onChange: (value: string) => void;
}) {
  const t = useT();
  return (
    <label className="as-field">
      <span>{label}</span>
      <select value={value} disabled={options.length === 0} onChange={(e) => onChange(e.target.value)}>
        <option value="">{settled === undefined ? t("请选择") : t("{input}（按类型已确定）", { input: settled })}</option>
        {options.map((option) => (
          <option key={option.value} value={option.value}>{option.label}</option>
        ))}
      </select>
    </label>
  );
}

/** The names to choose from, with the one that is chosen even when the tool does not have it: the test says so. */
function named(names: string[], settled: string | null | undefined, chosen: string | null | undefined): Option[] {
  const all = chosen && !names.includes(chosen) ? [...names, chosen] : names;
  return all.filter((name) => name !== settled || name === chosen).map((name) => ({ value: name, label: name }));
}

/** What the inputs of the chosen tool take. `tool` is null while its server has not told. */
export default function ToolInputFields({ name, tool, reading, problem, value, onChange }: {
  name: string;
  tool: ToolReading | null;
  reading: boolean;
  problem: string;
  value: ToolInputs;
  onChange: (value: ToolInputs) => void;
}) {
  const t = useT();
  const settled = tool?.settled ?? NO_TOOL_INPUTS;
  const forms: Record<ReferenceForm, string> = { path: t("文件路径"), base64: t("图片数据（Base64）") };
  const said = Object.values(value).some((part) => part !== null);

  // An input can have any name, so the names are told apart from the other two answers by a sign in front.
  const [first, second] = value.size ?? [];
  const size = value.size === null ? "" : value.size.length === 2 ? "sides" : value.size.length === 0 ? "none" : `=${first}`;
  const sizes = named(tool?.sizes ?? [], settled.size?.[0], value.size?.length === 1 ? first : null).map((o) => ({ ...o, value: `=${o.value}` }));
  if ((tool?.numbers.length ?? 0) > 1 || size === "sides") sizes.push({ value: "sides", label: t("宽度和高度分开填") });
  if (sizes.length > 0 || size === "none") {
    if (settled.size?.length !== 0 || size === "none") sizes.push({ value: "none", label: t("这个工具不收尺寸") });
  }

  const references = value.references ?? settled.references;
  const form = references ? tool?.forms[references] : undefined;

  return (
    <>
      {problem ? (
        <div className="as-status-box err">
          <AlertCircle size={15} />
          <span>{t("没有读到这个工具的输入项：{reason}", { reason: problem })}</span>
        </div>
      ) : (
        <p className="sw-row-help">
          {tool
            ? t("工具「{name}」的哪个输入项收什么：按类型能确定的已经填好，其余的请按工具的说明选。", { name })
            : reading
              ? t("正在读取工具的输入项…")
              : t("点「一键获取模型列表」并选好工具后，在这里选它的哪个输入项收什么。")}
        </p>
      )}
      {(tool || said) && (
        <div className="as-field-grid-2">
          <Choice
            label={t("画面描述填到")}
            value={value.description ?? ""}
            settled={settled.description ?? undefined}
            options={named(tool?.descriptions ?? [], settled.description, value.description)}
            onChange={(picked) => onChange({ ...value, description: picked || null })}
          />
          <Choice
            label={t("尺寸填到")}
            value={size}
            settled={settled.size === null ? undefined : settled.size[0] ?? t("不传尺寸")}
            options={sizes}
            onChange={(picked) => onChange({
              ...value,
              size: picked === "" ? null : picked === "none" ? [] : picked === "sides" ? ["", ""] : [picked.slice(1)],
            })}
          />
          {size === "sides" && (
            <>
              <Choice
                label={t("宽度填到")}
                value={first}
                options={named(tool?.numbers ?? [], null, first)}
                onChange={(picked) => onChange({ ...value, size: [picked, second] })}
              />
              <Choice
                label={t("高度填到")}
                value={second}
                options={named(tool?.numbers ?? [], null, second)}
                onChange={(picked) => onChange({ ...value, size: [first, picked] })}
              />
            </>
          )}
          <Choice
            label={t("参考图填到")}
            value={value.references ?? ""}
            settled={settled.references ?? (tool && tool.references.length === 0 ? t("不收参考图") : undefined)}
            options={named(tool?.references ?? [], settled.references, value.references)}
            onChange={(picked) => onChange({ ...value, references: picked || null, form: picked ? value.form : null })}
          />
          {references && (
            <Choice
              label={t("参考图的传法")}
              value={value.form ?? ""}
              settled={form && forms[form]}
              options={(Object.keys(forms) as ReferenceForm[])
                .filter((one) => one !== form || one === value.form)
                .map((one) => ({ value: one, label: forms[one] }))}
              onChange={(picked) => onChange({ ...value, form: (picked || null) as ReferenceForm | null })}
            />
          )}
        </div>
      )}
    </>
  );
}
