import React, { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { convertFileSrc } from "@tauri-apps/api/core";
import {
  commands,
  type PendingSentence,
  type QualityIssue,
  type SentenceResult,
} from "@/bindings";
import { Button } from "../ui/Button";
import { SentenceCard, type CardStatus } from "./SentenceCard";

interface ReadingSessionProps {
  sentences: PendingSentence[];
  onFinished: () => void;
}

const KNOWN_ERRORS = [
  "already_recording",
  "no_model",
  "no_audio",
  "voice_unavailable",
  "not_found",
];

// Space toggles recording unless the user is typing or on a control that
// already handles Space itself.
const isTypingTarget = (target: EventTarget | null) => {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    ["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A"].includes(target.tagName)
  );
};

export const ReadingSession: React.FC<ReadingSessionProps> = ({
  sentences,
  onFinished,
}) => {
  const { t } = useTranslation();
  const [index, setIndex] = useState(0);
  const [status, setStatus] = useState<CardStatus>("idle");
  const [issue, setIssue] = useState<QualityIssue | undefined>();
  const [result, setResult] = useState<SentenceResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastSampleId, setLastSampleId] = useState<string | null>(null);
  // The saved sample of each sentence read in this session, so the user can
  // go back and replace one they got wrong.
  const [recorded, setRecorded] = useState<(string | null)[]>(() =>
    sentences.map(() => null),
  );
  const [finished, setFinished] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  // True while the backend may hold a take for us (recording, transcribing or
  // awaiting Keep/Read again), so leaving the section must cancel it.
  const needsCancelRef = useRef(false);
  // Blocks a second start/stop while one command is in flight.
  const busyRef = useRef(false);
  const mountedRef = useRef(true);

  const errorMessage = useCallback(
    (code: string) =>
      KNOWN_ERRORS.includes(code)
        ? t(`voice.errors.${code}`)
        : t("voice.errors.unknown", { error: code }),
    [t],
  );

  // Leaving mid-take must not leave the microphone open or a clip pending.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      audioRef.current?.pause();
      if (needsCancelRef.current) {
        needsCancelRef.current = false;
        void commands.voiceCancelSentence();
      }
    };
  }, []);

  /** Moves to sentence `target`, or to the finished screen past the end. */
  const goTo = (target: number) => {
    setResult(null);
    setIssue(undefined);
    setError(null);
    setStatus("idle");
    if (target >= sentences.length) {
      setFinished(true);
    } else {
      setFinished(false);
      setIndex(Math.max(0, target));
    }
  };

  const advance = (sampleId: string | null | undefined) => {
    needsCancelRef.current = false;
    if (sampleId) {
      setLastSampleId(sampleId);
      // A re-read replaces the sentence's earlier take.
      const previous = recorded[index];
      if (previous && previous !== sampleId) {
        void commands.voiceDiscardSample(previous).then((res) => {
          if (res.status === "error" && res.error !== "not_found") {
            console.warn("Couldn't remove the replaced take:", res.error);
          }
        });
      }
      setRecorded((all) => all.map((id, i) => (i === index ? sampleId : id)));
    }
    goTo(index + 1);
  };

  // Moving between sentences is only safe when no take is in flight.
  const canNavigate = status === "idle" || status === "reject";
  const goBack = () => {
    if (canNavigate && !busyRef.current) goTo(index - 1);
  };
  const goNext = () => {
    if (canNavigate && !busyRef.current && recorded[index]) goTo(index + 1);
  };

  const record = async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    needsCancelRef.current = true;
    setError(null);
    try {
      const res = await commands.voiceStartSentence();
      if (!mountedRef.current) {
        // Left while the start was in flight: don't leave the mic open.
        if (res.status === "ok") void commands.voiceCancelSentence();
        return;
      }
      if (res.status === "ok") {
        setStatus("recording");
      } else {
        needsCancelRef.current = false;
        setError(errorMessage(res.error));
      }
    } catch (e) {
      needsCancelRef.current = false;
      if (mountedRef.current) setError(errorMessage(String(e)));
    } finally {
      busyRef.current = false;
    }
  };

  const stop = async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    setStatus("processing");
    try {
      const res = await commands.voiceStopSentence(sentences[index]);
      if (!mountedRef.current) {
        // Left while transcribing: the unmount cancel ran before the backend
        // held this clip, so discard it here.
        if (res.status === "ok" && res.data.pending_id) {
          void commands.voiceResolvePending(res.data.pending_id, false);
        }
        return;
      }
      if (res.status === "error") {
        needsCancelRef.current = false;
        setError(errorMessage(res.error));
        setStatus("idle");
        return;
      }
      const verdict = res.data.verdict;
      if (verdict.verdict === "accept") {
        advance(res.data.sample?.id);
      } else {
        // A reject saves nothing; a confirm clip waits for the user.
        needsCancelRef.current = verdict.verdict === "confirm";
        setResult(res.data);
        setIssue(verdict.issue);
        setStatus(verdict.verdict);
      }
    } catch (e) {
      needsCancelRef.current = false;
      if (mountedRef.current) {
        setError(errorMessage(String(e)));
        setStatus("idle");
      }
    } finally {
      busyRef.current = false;
    }
  };

  const resolveConfirm = async (keepClip: boolean) => {
    if (!result?.pending_id || busyRef.current) return;
    busyRef.current = true;
    setError(null);
    try {
      const res = await commands.voiceResolvePending(
        result.pending_id,
        keepClip,
      );
      if (res.status === "error") {
        // The clip is gone (not_found) or unusable: start the sentence over.
        needsCancelRef.current = false;
        setError(errorMessage(res.error));
        setResult(null);
        setIssue(undefined);
        setStatus("idle");
        return;
      }
      if (keepClip) {
        advance(res.data?.id);
      } else {
        needsCancelRef.current = false;
        setResult(null);
        setIssue(undefined);
        setStatus("idle");
      }
    } catch (e) {
      setError(errorMessage(String(e)));
    } finally {
      busyRef.current = false;
    }
  };

  const retry = async () => {
    setError(null);
    if (status === "confirm") {
      await resolveConfirm(false);
      return;
    }
    setResult(null);
    setIssue(undefined);
    setStatus("idle");
  };

  const keep = () => resolveConfirm(true);

  // The current sentence's own take if it has one, else the latest take.
  const playableId = recorded[index] ?? lastSampleId;

  const play = async () => {
    if (!playableId) return;
    const res = await commands.voiceSamplePath(playableId);
    if (res.status === "error") {
      setError(errorMessage(res.error));
      return;
    }
    audioRef.current?.pause();
    const audio = new Audio(convertFileSrc(res.data, "asset"));
    audioRef.current = audio;
    audio.play().catch((e) => console.warn("Playback failed:", e));
  };

  // Keep the latest handlers reachable from one stable key listener.
  const handlersRef = useRef({ record, stop });
  handlersRef.current = { record, stop };
  const statusRef = useRef(status);
  statusRef.current = status;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat || isTypingTarget(e.target)) return;
      if (statusRef.current === "idle") {
        e.preventDefault();
        void handlersRef.current.record();
      } else if (statusRef.current === "recording") {
        e.preventDefault();
        void handlersRef.current.stop();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  if (finished) {
    return (
      <div className="bg-background border border-line rounded-lg p-6 text-center space-y-4">
        <h2 className="text-xl font-medium">{t("voice.finished.title")}</h2>
        <p className="text-sm text-ink-3">
          {t("voice.finished.body", { count: sentences.length })}
        </p>
        <div className="flex justify-center gap-3">
          <Button
            variant="secondary"
            onClick={() => goTo(sentences.length - 1)}
          >
            {t("voice.finished.back")}
          </Button>
          <Button onClick={onFinished}>{t("voice.finished.continue")}</Button>
        </div>
      </div>
    );
  }

  return (
    <SentenceCard
      text={sentences[index].text}
      position={index + 1}
      total={sentences.length}
      status={status}
      issue={issue}
      transcript={result?.transcript}
      error={error}
      canPlay={playableId !== null}
      alreadyRecorded={recorded[index] !== null}
      canBack={canNavigate && index > 0}
      canNext={canNavigate && recorded[index] !== null}
      onBack={goBack}
      onNext={goNext}
      onRecord={record}
      onStop={stop}
      onRetry={retry}
      onKeep={keep}
      onPlay={play}
    />
  );
};
