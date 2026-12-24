import { errorCode, errorPayload } from "../coreApi";
import { t } from "../i18n";

/**
 * Sends an export request. When the package cannot hold everything in the scene (an engine without a player for effects,
 * sounds that are still missing, interfaces), the daemon refuses and lists it; only the person's yes sends the request
 * again with that list. `null`: the person said no.
 */
export async function askWhatToLeaveOut<T>(send: (agreed: { leaveOut?: unknown }) => Promise<T>): Promise<T | null> {
  try {
    return await send({});
  } catch (err) {
    if (errorCode(err) !== "SCENE_INCOMPLETE" || !(err instanceof Error)) throw err;
    if (!window.confirm(err.message + "\n\n" + t("不带这些内容，照样导出吗？"))) return null;
    return send({ leaveOut: errorPayload(err)?.leaveOut });
  }
}
