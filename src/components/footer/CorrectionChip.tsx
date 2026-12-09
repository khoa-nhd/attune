import React, { useEffect } from "react";
import { useTranslation } from "react-i18next";
import { useVoiceStore } from "@/stores/voiceStore";

interface CorrectionChipProps {
  onShowVoice: () => void;
}

/** Appears when enough corrections are waiting; opens the Voice section. */
const CorrectionChip: React.FC<CorrectionChipProps> = ({ onShowVoice }) => {
  const { t } = useTranslation();
  const show = useVoiceStore((s) => s.overview?.show_correction_prompt);
  const refreshOverview = useVoiceStore((s) => s.refreshOverview);

  useEffect(() => {
    void refreshOverview();
  }, [refreshOverview]);

  if (!show) return null;
  return (
    <button
      type="button"
      onClick={onShowVoice}
      className="shrink-0 cursor-pointer whitespace-nowrap rounded-sm text-logo-primary transition-colors hover:text-text focus:outline-none focus-visible:ring-1 focus-visible:ring-logo-primary"
    >
      {t("voice.corrections.chip")}
    </button>
  );
};

export default CorrectionChip;
