import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { commands } from "@/bindings";
import { useVoiceStore } from "@/stores/voiceStore";
import { Button } from "../ui/Button";

interface CorrectionPromptProps {
  /** Takes the user to the training panel. Never starts training itself.
   * Leave out when there is no training panel to go to. */
  onTrainNow?: () => void;
}

/** Offers to train again once enough corrections are waiting. */
export const CorrectionPrompt: React.FC<CorrectionPromptProps> = ({
  onTrainNow,
}) => {
  const { t } = useTranslation();
  const overview = useVoiceStore((s) => s.overview);
  const refreshOverview = useVoiceStore((s) => s.refreshOverview);
  const [snoozeFailed, setSnoozeFailed] = useState(false);

  if (!overview?.show_correction_prompt) return null;

  const later = async () => {
    setSnoozeFailed(false);
    try {
      const res = await commands.voiceSnoozeCorrectionPrompt();
      if (res.status === "error") {
        console.error("Failed to snooze the correction prompt:", res.error);
        setSnoozeFailed(true);
        return;
      }
    } catch (e) {
      console.error("Failed to snooze the correction prompt:", e);
      setSnoozeFailed(true);
      return;
    }
    await refreshOverview();
  };

  return (
    <div
      role="region"
      aria-label={t("voice.corrections.promptLabel")}
      className="bg-background border border-line rounded-lg p-4 flex items-center justify-between gap-4"
    >
      <div className="space-y-1">
        <p className="text-sm">
          {t("voice.corrections.prompt", {
            count: overview.counts.untrained_corrections,
          })}
        </p>
        {snoozeFailed && (
          <p className="text-sm text-warning" role="alert">
            {t("voice.corrections.snoozeFailed")}
          </p>
        )}
      </div>
      <div className="flex items-center gap-2 shrink-0">
        <Button size="sm" variant="secondary" onClick={() => void later()}>
          {t("voice.corrections.later")}
        </Button>
        {onTrainNow && (
          <Button size="sm" onClick={onTrainNow}>
            {t("voice.corrections.trainNow")}
          </Button>
        )}
      </div>
    </div>
  );
};
