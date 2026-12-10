import React from "react";
import { useTranslation } from "react-i18next";
import { ChevronLeft, ChevronRight, Mic, Play, Square } from "lucide-react";
import type { QualityIssue } from "@/bindings";
import { Button } from "../ui/Button";

export type CardStatus =
  | "idle"
  | "recording"
  | "processing"
  | "reject"
  | "confirm";

interface SentenceCardProps {
  text: string;
  /** 1-based position of this sentence. */
  position: number;
  total: number;
  status: CardStatus;
  issue?: QualityIssue;
  transcript?: string;
  /** Translated error message for the last failed action. */
  error?: string | null;
  canPlay: boolean;
  /** This sentence already has a saved take; recording again replaces it. */
  alreadyRecorded: boolean;
  canBack: boolean;
  canNext: boolean;
  onBack: () => void;
  onNext: () => void;
  onRecord: () => void;
  onStop: () => void;
  onRetry: () => void;
  onKeep: () => void;
  onPlay: () => void;
}

export const SentenceCard: React.FC<SentenceCardProps> = ({
  text,
  position,
  total,
  status,
  issue,
  transcript,
  error,
  canPlay,
  alreadyRecorded,
  canBack,
  canNext,
  onBack,
  onNext,
  onRecord,
  onStop,
  onRetry,
  onKeep,
  onPlay,
}) => {
  const { t } = useTranslation();
  const percent = Math.round((position / total) * 100);

  return (
    <div className="bg-background border border-line rounded-lg p-6 space-y-6">
      <div className="space-y-2">
        <p className="text-sm text-ink-3">
          {t("voice.session.progress", { current: position, total })}
        </p>
        <div
          className="h-1.5 w-full rounded-full bg-line overflow-hidden"
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={total}
          aria-valuenow={position}
        >
          <div
            className="h-full bg-logo-primary transition-all"
            style={{ width: `${percent}%` }}
          />
        </div>
      </div>

      <p className="text-2xl font-medium leading-relaxed text-center py-4">
        {text}
      </p>

      {alreadyRecorded && status === "idle" && (
        <p className="text-sm text-center text-ink-3">
          {t("voice.session.alreadyRecorded")}
        </p>
      )}

      {status === "reject" && issue && (
        <p className="text-sm text-center text-warning" role="alert">
          {t(`voice.issues.${issue}`)}
        </p>
      )}
      {status === "confirm" && (
        <div className="text-sm text-center space-y-1" role="alert">
          <p>{t("voice.session.weHeard", { transcript })}</p>
          {issue && <p className="text-ink-3">{t(`voice.issues.${issue}`)}</p>}
        </div>
      )}
      {error && (
        <p className="text-sm text-center text-warning" role="alert">
          {error}
        </p>
      )}
      {status === "processing" && (
        <p className="text-sm text-center text-ink-3">
          {t("voice.session.processing")}
        </p>
      )}

      <div className="flex items-center justify-center gap-3">
        {(status === "idle" || status === "recording") &&
          (status === "idle" ? (
            <Button onClick={onRecord} size="lg" className="gap-2 flex">
              <Mic size={18} />
              {t("voice.session.record")}
            </Button>
          ) : (
            <Button
              onClick={onStop}
              size="lg"
              variant="danger"
              className="gap-2 flex"
            >
              <Square size={18} />
              {t("voice.session.stop")}
            </Button>
          ))}
        {status === "reject" && (
          <Button onClick={onRetry} size="lg">
            {t("voice.session.readAgain")}
          </Button>
        )}
        {status === "confirm" && (
          <>
            <Button onClick={onKeep} size="lg">
              {t("voice.session.keep")}
            </Button>
            <Button onClick={onRetry} size="lg" variant="secondary">
              {t("voice.session.readAgain")}
            </Button>
          </>
        )}
        {canPlay && status !== "recording" && status !== "processing" && (
          <Button
            onClick={onPlay}
            variant="ghost"
            size="lg"
            className="gap-2 flex"
          >
            <Play size={16} />
            {alreadyRecorded
              ? t("voice.session.playThis")
              : t("voice.session.playLast")}
          </Button>
        )}
      </div>
      {(status === "idle" || status === "recording") && (
        <p className="text-xs text-center text-ink-3">
          {t("voice.session.spaceHint")}
        </p>
      )}
      <div className="flex items-center justify-between">
        <Button
          onClick={onBack}
          disabled={!canBack}
          variant="ghost"
          size="sm"
          className="gap-1 flex"
        >
          <ChevronLeft size={16} />
          {t("voice.session.back")}
        </Button>
        <Button
          onClick={onNext}
          disabled={!canNext}
          variant="ghost"
          size="sm"
          className="gap-1 flex"
        >
          {t("voice.session.next")}
          <ChevronRight size={16} />
        </Button>
      </div>
    </div>
  );
};
