import { useState } from "react";
import AiKeyModal, { type AiKeysResponse } from "../AiKeyModal";
import { useT } from "../i18n";
import { PaneHead } from "./shared";
import FlowChannel from "./FlowChannel";

export default function AiPane({
  activeLlmLabel,
  activeCliLabel,
  focusProviderId,
  onClose,
  onChanged,
}: {
  activeLlmLabel?: string | null;
  activeCliLabel?: string | null;
  focusProviderId?: string;
  onClose: () => void;
  onChanged?: (res: AiKeysResponse) => void;
}) {
  const t = useT();
  const [revision, setRevision] = useState(0);
  const stateParts = [
    activeCliLabel ? t("本地 Agent：{name}", { name: activeCliLabel }) : "",
    activeLlmLabel ? t("默认对话：{name}", { name: activeLlmLabel }) : "",
  ].filter(Boolean);
  return (
    <div className="sw-pane">
      <PaneHead
        title={t("AI 模型与密钥")}
        state={stateParts.length > 0 ? stateParts.join(" · ") : undefined}
      />
      <div className="sw-pane-body sw-ai-pane-body">
        <FlowChannel revision={revision} />
        <AiKeyModal
          open
          embedded
          focusProviderId={focusProviderId}
          onClose={onClose}
          onChanged={res=>{setRevision(n=>n+1);onChanged?.(res);}}
        />
      </div>
    </div>
  );
}
