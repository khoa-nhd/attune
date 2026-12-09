import React from "react";
import { useTranslation } from "react-i18next";

export type ModelStatus = "using" | "kept" | "installed" | "notInstalled";

interface ScoreCardProps {
  before: number;
  base: number;
  after: number;
  status: ModelStatus | null;
}

const pct = (n: number) => `${n.toFixed(1)}%`;

export const ScoreCard: React.FC<ScoreCardProps> = ({
  before,
  base,
  after,
  status,
}) => {
  const { t } = useTranslation();
  const cells: { label: string; value: number; strong?: boolean }[] = [
    { label: t("voice.training.score.before"), value: before },
    { label: t("voice.training.score.base"), value: base },
    { label: t("voice.training.score.after"), value: after, strong: true },
  ];
  return (
    <div className="p-4 space-y-3">
      <div className="grid grid-cols-3 gap-3 text-center">
        {cells.map((c) => (
          <div key={c.label} className="space-y-1">
            <p className="text-xs text-ink-3">{c.label}</p>
            <p
              className={`text-xl ${c.strong ? "font-semibold" : "font-medium"}`}
            >
              {pct(c.value)}
            </p>
          </div>
        ))}
      </div>
      {status && (
        <p className="text-sm text-center">
          {t(`voice.training.result.${status}`)}
        </p>
      )}
    </div>
  );
};
