import { useCallback, useEffect, useState } from "react";
import { apiJson } from "../coreApi";
import type { CommercialStatus } from "../settings/commercialTypes";
import { messageOf } from "../useProduction";

/** The credits of the account, null while they are not known or nobody is signed in. Read while `wanted`: at first, after a login or a
 *  payment (`studio-presets-changed`), and when the person comes back to the window, because credits are bought in the browser. */
export function useCredits(wanted: boolean): { credits: number | null; error: string; read: () => void } {
  const [found, setFound] = useState<{ credits: number | null; error: string }>({ credits: null, error: "" });
  const read = useCallback(() => {
    void apiJson<CommercialStatus>("/production/commercial/status").then(
      (status) => setFound({ credits: status.account.signedIn ? status.credits : null, error: "" }),
      (err) => setFound({ credits: null, error: messageOf(err) }));
  }, []);
  useEffect(() => {
    if (!wanted) return;
    read();
    window.addEventListener("studio-presets-changed", read);
    window.addEventListener("focus", read);
    return () => { window.removeEventListener("studio-presets-changed", read); window.removeEventListener("focus", read); };
  }, [wanted, read]);
  return { ...found, read };
}
