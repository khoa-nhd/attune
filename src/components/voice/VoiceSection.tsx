import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Lock } from "lucide-react";
import { commands, type PendingSentence } from "@/bindings";
import { useVoiceStore } from "@/stores/voiceStore";
import { SettingsGroup } from "../ui/SettingsGroup";
import { Button } from "../ui/Button";
import { ReadingSession } from "./ReadingSession";
import { CorrectionPrompt } from "./CorrectionPrompt";
import { TrainingPanel } from "./TrainingPanel";
import { PackList } from "./PackList";
import { PackCreator } from "./PackCreator";
import { PackLibrary } from "./PackLibrary";
import { packErrorMessage } from "./packErrors";

export const VoiceSection: React.FC = () => {
  const { t } = useTranslation();
  const overview = useVoiceStore((s) => s.overview);
  const loadError = useVoiceStore((s) => s.loadError);
  const refreshOverview = useVoiceStore((s) => s.refreshOverview);
  const [sentences, setSentences] = useState<PendingSentence[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const trainingRef = useRef<HTMLDivElement>(null);
  const scrollToTraining = () =>
    trainingRef.current?.scrollIntoView?.({ behavior: "smooth" });

  useEffect(() => {
    void refreshOverview();
  }, [refreshOverview]);

  const startGeneral = async () => {
    setError(null);
    const res = await commands.voiceNextGeneralBatch();
    if (res.status === "error") {
      setError(t("voice.errors.unknown", { error: res.error }));
      return;
    }
    if (res.data.length === 0) {
      setError(t("voice.status.nothingLeft"));
      return;
    }
    setSentences(
      res.data.map((s) => ({
        sentence_id: s.id,
        text: s.text,
        source: { kind: "general" },
        split: s.test ? "test" : "train",
      })),
    );
  };

  const readPack = async (id: string) => {
    setError(null);
    const res = await commands.voicePackSentences(id);
    if (res.status === "error") {
      setError(packErrorMessage(t, res.error));
      return;
    }
    if (res.data.length === 0) {
      setError(t("voice.packs.nothingToRead"));
      return;
    }
    setSentences(res.data);
  };

  const finish = () => {
    setSentences(null);
    void refreshOverview();
  };

  if (sentences) {
    return (
      <div className="max-w-3xl w-full mx-auto space-y-6">
        <ReadingSession sentences={sentences} onFinished={finish} />
      </div>
    );
  }

  if (!overview) {
    if (!loadError) return null;
    return (
      <div className="max-w-3xl w-full mx-auto space-y-4 text-center">
        <p className="text-sm text-warning" role="alert">
          {t("voice.status.loadFailed")}
        </p>
        <Button onClick={() => void refreshOverview()}>
          {t("voice.status.retry")}
        </Button>
      </div>
    );
  }

  const { counts } = overview;
  const isEmpty =
    counts.train === 0 &&
    counts.test === 0 &&
    counts.untrained_corrections === 0;

  return (
    <div className="max-w-3xl w-full mx-auto space-y-6">
      {isEmpty ? (
        <div className="bg-background border border-line rounded-lg p-6 space-y-4 text-center">
          <h2 className="text-xl font-medium">{t("voice.welcome.title")}</h2>
          <p className="text-sm text-ink-3">{t("voice.welcome.body")}</p>
          <Button onClick={startGeneral}>{t("voice.welcome.start")}</Button>
        </div>
      ) : (
        <SettingsGroup title={t("voice.status.title")}>
          <div className="p-4 flex items-center justify-between gap-4">
            <p className="text-sm">
              {t("voice.status.counts", {
                train: counts.train,
                test: counts.test,
              })}
            </p>
            <Button onClick={startGeneral} size="sm">
              {overview.general_done
                ? t("voice.status.readMore")
                : t("voice.status.continue")}
            </Button>
          </div>
        </SettingsGroup>
      )}
      <CorrectionPrompt onTrainNow={isEmpty ? undefined : scrollToTraining} />
      {!isEmpty && (
        <div ref={trainingRef}>
          <TrainingPanel onRecordMore={startGeneral} />
        </div>
      )}
      {error && (
        <p className="text-sm text-warning" role="alert">
          {error}
        </p>
      )}
      <SettingsGroup title={t("voice.packs.title")}>
        {overview.general_done ? (
          <div className="divide-y divide-line">
            <PackList
              packs={overview.packs}
              onChanged={() => void refreshOverview()}
              onRead={(id) => void readPack(id)}
            />
            <PackCreator onInstalled={() => void refreshOverview()} />
            <PackLibrary onInstalled={() => void refreshOverview()} />
          </div>
        ) : (
          <div className="p-4 flex items-center gap-2 text-sm text-ink-3">
            <Lock size={16} className="shrink-0" />
            <p>{t("voice.packs.locked")}</p>
          </div>
        )}
      </SettingsGroup>
    </div>
  );
};
