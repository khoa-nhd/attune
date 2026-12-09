import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { commands, type Pack } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { Button } from "../ui/Button";
import { Input } from "../ui/Input";
import { Textarea } from "../ui/Textarea";
import {
  DEFAULT_GENERATOR_PROVIDER,
  PackGeneratorSettings,
} from "./PackGeneratorSettings";
import { packErrorMessage } from "./packErrors";

interface PackCreatorProps {
  onInstalled: () => void;
}

export const PackCreator: React.FC<PackCreatorProps> = ({ onInstalled }) => {
  const { t } = useTranslation();
  const { settings } = useSettings();
  const [topic, setTopic] = useState("");
  const [context, setContext] = useState("");
  const [preview, setPreview] = useState<Pack | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showSettings, setShowSettings] = useState(false);

  const providerId =
    settings?.pack_generator_provider_id ?? DEFAULT_GENERATOR_PROVIDER;
  const provider = settings?.post_process_providers?.find(
    (p) => p.id === providerId,
  );
  let providerName = provider?.label ?? providerId;
  if (providerId === DEFAULT_GENERATOR_PROVIDER) {
    let host = "";
    try {
      host = new URL(provider?.base_url ?? "").hostname;
    } catch {
      /* keep the label */
    }
    if (host === "localhost" || host === "127.0.0.1") {
      providerName = t("voice.packs.creator.local");
    } else if (host) {
      providerName = t("voice.packs.creator.providerHost", { host });
    }
  }

  const topicOk = topic.trim().length >= 2;

  const generate = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await commands.voiceGeneratePack({
        topic: topic.trim(),
        context: context.trim(),
      });
      if (res.status === "ok") setPreview(res.data);
      else setError(packErrorMessage(t, res.error));
    } catch (e) {
      setError(packErrorMessage(t, String(e)));
    } finally {
      setBusy(false);
    }
  };

  const install = async () => {
    if (!preview) return;
    setBusy(true);
    setError(null);
    try {
      const res = await commands.voiceInstallPack(preview);
      if (res.status === "ok") {
        setPreview(null);
        setTopic("");
        setContext("");
        onInstalled();
      } else {
        setError(packErrorMessage(t, res.error));
      }
    } catch (e) {
      setError(packErrorMessage(t, String(e)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="p-4 space-y-3">
        <h3 className="text-sm font-medium">
          {t("voice.packs.creator.title")}
        </h3>
        <div className="space-y-1">
          <label htmlFor="pack-topic" className="text-sm">
            {t("voice.packs.creator.topic")}
          </label>
          <Input
            id="pack-topic"
            className="w-full"
            maxLength={80}
            value={topic}
            placeholder={t("voice.packs.creator.topicPlaceholder")}
            onChange={(e) => setTopic(e.target.value)}
          />
        </div>
        <div className="space-y-1">
          <label htmlFor="pack-context" className="text-sm">
            {t("voice.packs.creator.context")}
          </label>
          <Textarea
            id="pack-context"
            className="w-full"
            maxLength={1500}
            value={context}
            placeholder={t("voice.packs.creator.contextPlaceholder")}
            onChange={(e) => setContext(e.target.value)}
          />
        </div>
        <div className="flex items-center justify-between gap-3 text-xs text-ink-3">
          <span>
            {t("voice.packs.creator.provider", { provider: providerName })}
          </span>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setShowSettings((v) => !v)}
          >
            {showSettings
              ? t("voice.packs.creator.hideProvider")
              : t("voice.packs.creator.changeProvider")}
          </Button>
        </div>
        {!preview && (
          <Button onClick={() => void generate()} disabled={!topicOk || busy}>
            {busy
              ? t("voice.packs.creator.generating")
              : t("voice.packs.creator.generate")}
          </Button>
        )}
        {error && (
          <p className="text-sm text-warning" role="alert">
            {error}
          </p>
        )}
      </div>
      {showSettings && <PackGeneratorSettings />}
      {preview && (
        <div className="p-4 space-y-3 border-t border-line">
          <h4 className="text-sm font-medium">{preview.title}</h4>
          <div>
            <p className="text-xs text-ink-3">
              {t("voice.packs.creator.terms")}
            </p>
            <p className="text-sm">{preview.terms.join(", ")}</p>
          </div>
          <div>
            <p className="text-xs text-ink-3">
              {t("voice.packs.creator.sentences", {
                count: preview.sentences.length,
              })}
            </p>
            <ul className="text-sm max-h-60 overflow-y-auto list-disc ps-5">
              {preview.sentences.map((s) => (
                <li key={s.id}>{s.text}</li>
              ))}
            </ul>
          </div>
          <div className="flex gap-2">
            <Button onClick={() => void install()} disabled={busy}>
              {t("voice.packs.creator.save")}
            </Button>
            <Button
              variant="secondary"
              onClick={() => void generate()}
              disabled={busy}
            >
              {t("voice.packs.creator.regenerate")}
            </Button>
          </div>
        </div>
      )}
    </div>
  );
};
