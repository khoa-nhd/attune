import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { useVoiceStore } from "@/stores/voiceStore";
import { useSettingsStore } from "@/stores/settingsStore";
import { SettingsGroup } from "../ui/SettingsGroup";
import { Button } from "../ui/Button";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { commands, type GpuStatus } from "@/bindings";
import { ScoreCard, type ModelStatus } from "./ScoreCard";

const UV_INSTALL_WINDOWS =
  'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"';
const UV_INSTALL_UNIX = "curl -LsSf https://astral.sh/uv/install.sh | sh";
const LONG_ETA_S = 3 * 3600;

// Spec k per device: [base, small]. ETA = 120 s + audio * k (+ 600 s download).
const K_BASE_OVER_SMALL: Record<string, number> = {
  cuda: 0.06 / 0.15,
  mps: 0.25 / 0.6,
  cpu: 0.8 / 2.5,
};

/** Scales the probed small_en ETA to base_en; the fixed parts stay as they are. */
function lighterEta(device: string, etaS: number, needsDownload: boolean) {
  const fixed = 120 + (needsDownload ? 600 : 0);
  const ratio = K_BASE_OVER_SMALL[device] ?? 1;
  return Math.round(fixed + Math.max(etaS - fixed, 0) * ratio);
}

const KNOWN_ERRORS = [
  "no_model",
  "not_enough_samples",
  "training_running",
  "bad_tier",
  "out_of_memory",
  "base_model_download_failed",
  "convert_failed",
  "eval_failed",
  "uv_env_failed",
  "internal",
];

interface TrainingPanelProps {
  /** Takes the user to the reading session. */
  onRecordMore: () => void;
}

export const TrainingPanel: React.FC<TrainingPanelProps> = ({
  onRecordMore,
}) => {
  const { t } = useTranslation();
  const overview = useVoiceStore((s) => s.overview);
  const probe = useVoiceStore((s) => s.probe);
  const training = useVoiceStore((s) => s.training);
  const result = useVoiceStore((s) => s.result);
  const cancelling = useVoiceStore((s) => s.cancelling);
  const runProbe = useVoiceStore((s) => s.runProbe);
  const startTraining = useVoiceStore((s) => s.startTraining);
  const cancelTraining = useVoiceStore((s) => s.cancelTraining);
  const selectedModel = useSettingsStore((s) => s.settings?.selected_model);
  const [lighter, setLighter] = useState(false);
  const [gpu, setGpu] = useState<GpuStatus | null>(null);
  const [gpuUpdating, setGpuUpdating] = useState(false);

  const canTrain = overview?.can_train ?? false;
  const running = training.phase === "running";

  useEffect(() => {
    if (canTrain && !running && probe.status === "idle") void runProbe();
  }, [canTrain, running, probe.status, runProbe]);

  // The GPU choice is only offered when an NVIDIA card is present.
  useEffect(() => {
    if (!canTrain) return;
    let live = true;
    void commands.voiceGpuStatus().then((res) => {
      if (live && res.status === "ok") setGpu(res.data);
    });
    return () => {
      live = false;
    };
  }, [canTrain]);

  const setUseGpu = async (enabled: boolean) => {
    setGpuUpdating(true);
    try {
      const res = await commands.voiceSetUseGpu(enabled);
      if (res.status === "ok") {
        setGpu((g) => (g ? { ...g, use_gpu: enabled } : g));
        // The other torch build changes the device, ETA and download.
        void runProbe();
      }
    } finally {
      setGpuUpdating(false);
    }
  };

  if (!overview) return null;

  const { counts, last_training: last } = overview;
  const missing =
    Math.max(40 - counts.train, 0) + Math.max(10 - counts.test, 0);

  let status: ModelStatus | null = null;
  // `last_training` is only trusted for the line when it is this job's record.
  const lastIsThisJob =
    !!last &&
    !!result &&
    last.accuracy_before === result.accuracy_before &&
    last.accuracy_base === result.accuracy_base &&
    last.accuracy_after === result.accuracy_after;
  if (result && !lastIsThisJob) status = "notInstalled";
  else if (last) {
    if (!last.accepted) status = "kept";
    else if (last.model_id && last.model_id === selectedModel) status = "using";
    else status = "installed";
  }
  const scores = result ?? last;

  const isWindows = navigator.userAgent.includes("Windows");
  const installCommand = isWindows ? UV_INSTALL_WINDOWS : UV_INSTALL_UNIX;

  const renderBody = () => {
    if (running) {
      const stage = training.phase === "running" ? training : null;
      const pct = Math.round(stage?.pct ?? 0);
      return (
        <div className="p-4 space-y-3">
          <p className="text-sm">
            {t(`voice.training.stages.${stage?.stage ?? "setup"}`)}
          </p>
          <div
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={pct}
            className="h-2 w-full rounded-full bg-wash overflow-hidden"
          >
            <div
              className="h-full bg-background-ui transition-all"
              style={{ width: `${pct}%` }}
            />
          </div>
          <Button
            size="sm"
            variant="secondary"
            disabled={cancelling}
            onClick={() => void cancelTraining()}
          >
            {cancelling
              ? t("voice.training.cancelling")
              : t("voice.training.cancel")}
          </Button>
        </div>
      );
    }
    if (!canTrain) {
      return (
        <div className="p-4 flex items-center justify-between gap-4">
          <p className="text-sm">
            {t("voice.training.recordMore", { count: missing })}
          </p>
          <Button size="sm" onClick={onRecordMore}>
            {t("voice.training.recordMoreButton")}
          </Button>
        </div>
      );
    }
    if (probe.status === "error" && probe.code === "uv_missing") {
      return (
        <div className="p-4 space-y-3">
          <p className="text-sm">{t("voice.training.uvMissing")}</p>
          <code className="block text-xs bg-wash rounded p-2 break-all select-text">
            {installCommand}
          </code>
          <Button size="sm" onClick={() => void runProbe()}>
            {t("voice.training.checkAgain")}
          </Button>
        </div>
      );
    }
    if (probe.status === "error") {
      return (
        <div className="p-4 space-y-3">
          <p className="text-sm text-warning" role="alert">
            {t("voice.training.probeFailed")}
          </p>
          <Button size="sm" onClick={() => void runProbe()}>
            {t("voice.training.checkAgain")}
          </Button>
        </div>
      );
    }
    if (probe.status !== "ok") {
      // The first check also installs the training tools, which can take a while.
      return (
        <div className="p-4 space-y-1" role="status">
          <p className="text-sm">{t("voice.training.preparing")}</p>
          <p className="text-xs text-ink-3">
            {t("voice.training.preparingHint")}
          </p>
        </div>
      );
    }

    const p = probe.probe;
    if (p.tier === "vocab_only") {
      return (
        <p className="p-4 text-sm text-ink-3">
          {t("voice.training.vocabOnly")}
        </p>
      );
    }
    const tier = lighter ? "base_en" : p.tier;
    const etaS = lighter
      ? lighterEta(p.device, p.eta_s, p.needs_download)
      : p.eta_s;
    const minutes = Math.ceil(etaS / 60);
    const offerLighter =
      !lighter && p.eta_s > LONG_ETA_S && p.tier === "small_en";
    return (
      <div className="p-4 space-y-3">
        <p className="text-sm">
          {t("voice.training.device", { device: p.device })}
          {" · "}
          {t(`voice.training.tiers.${tier}`)}
        </p>
        <p className="text-sm text-ink-3">
          {t("voice.training.eta", { minutes })}
        </p>
        <div className="flex gap-2">
          <Button size="sm" onClick={() => void startTraining(tier)}>
            {t("voice.training.start")}
          </Button>
          {offerLighter && (
            <Button
              size="sm"
              variant="secondary"
              onClick={() => setLighter(true)}
            >
              {t("voice.training.useLighter")}
            </Button>
          )}
        </div>
      </div>
    );
  };

  return (
    <SettingsGroup title={t("voice.training.title")}>
      {scores && !running && (
        <ScoreCard
          before={scores.accuracy_before}
          base={scores.accuracy_base}
          after={scores.accuracy_after}
          status={status}
        />
      )}
      {training.phase === "error" && (
        <p className="p-4 text-sm text-warning" role="alert">
          {t(
            `voice.training.errors.${
              KNOWN_ERRORS.includes(training.code) ? training.code : "generic"
            }`,
          )}
        </p>
      )}
      {renderBody()}
      {gpu?.has_nvidia && canTrain && !running && (
        <ToggleSwitch
          checked={gpu.use_gpu}
          onChange={(enabled) => void setUseGpu(enabled)}
          disabled={probe.status === "loading"}
          isUpdating={gpuUpdating}
          label={t("voice.training.useGpu")}
          description={t("voice.training.useGpuHint")}
          descriptionMode="inline"
          grouped
        />
      )}
    </SettingsGroup>
  );
};
