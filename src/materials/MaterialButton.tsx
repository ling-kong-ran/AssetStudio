import { lazy, Suspense, useState } from "react";
import { Palette } from "lucide-react";
import { useT } from "../i18n";

const MaterialCenter = lazy(() => import("./MaterialCenter"));

export interface MaterialsProps {
  model?: { id: string; name: string; bytes: ArrayBuffer; select: (id: string) => void };
  onPick?: (file: File, name: string) => Promise<void>;
}

export default function MaterialButton({ iconOnly, disabled, ...props }: MaterialsProps & { iconOnly?: boolean; disabled?: boolean }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  return <>
    <button type="button" disabled={disabled} className={iconOnly ? "ibtn" : "btn btn-quiet has-icon mc-launch"}
      onClick={() => setOpen(true)} aria-label={t("材质中心")} title={t("材质中心")}>
      <Palette className="i" />{!iconOnly && <span>{t("材质中心")}</span>}
    </button>
    {open && <Suspense fallback={<span className="spinner sm is-spinning" />}>
      <MaterialCenter {...props} key={props.model?.id} close={() => setOpen(false)} />
    </Suspense>}
  </>;
}
