import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { Input } from "../ui/Input";
import { ProviderSelect } from "../settings/PostProcessingSettingsApi/ProviderSelect";
import { ApiKeyField } from "../settings/PostProcessingSettingsApi/ApiKeyField";

export const DEFAULT_GENERATOR_PROVIDER = "custom";
export const DEFAULT_GENERATOR_MODEL = "llama3.2:3b";
const MAX_MODEL_LENGTH = 200;

/** Which provider and model write AI packs. Keys are the post-processing ones. */
export const PackGeneratorSettings: React.FC = () => {
  const { t } = useTranslation();
  const { settings, refreshSettings, updatePostProcessApiKey } = useSettings();
  const providers = settings?.post_process_providers ?? [];
  const savedProvider =
    settings?.pack_generator_provider_id ?? DEFAULT_GENERATOR_PROVIDER;
  const savedModel = settings?.pack_generator_model ?? DEFAULT_GENERATOR_MODEL;
  const [providerId, setProviderId] = useState(savedProvider);
  const [model, setModel] = useState(savedModel);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => setProviderId(savedProvider), [savedProvider]);
  useEffect(() => setModel(savedModel), [savedModel]);

  // A provider is only saved together with a non-empty model.
  const save = async (nextProvider: string, nextModel: string) => {
    const trimmed = nextModel.trim();
    if (!trimmed) return;
    setError(null);
    try {
      const res = await commands.voiceSetPackGenerator(nextProvider, trimmed);
      if (res.status === "error") {
        setError(t("voice.packs.settings.saveFailed", { error: res.error }));
      }
    } catch (e) {
      setError(t("voice.packs.settings.saveFailed", { error: String(e) }));
    }
    await refreshSettings();
  };

  // The old model name rarely exists on another provider.
  const selectProvider = (id: string) => {
    const next =
      id === DEFAULT_GENERATOR_PROVIDER
        ? DEFAULT_GENERATOR_MODEL
        : (settings?.post_process_models?.[id]?.trim() ?? "");
    setProviderId(id);
    setModel(next);
    void save(id, next);
  };

  return (
    <div className="p-4 space-y-3 border-t border-line">
      <label className="flex items-center gap-3 text-sm">
        <span className="w-24 shrink-0">
          {t("voice.packs.settings.provider")}
        </span>
        <ProviderSelect
          options={providers.map((p) => ({ value: p.id, label: p.label }))}
          value={providerId}
          onChange={selectProvider}
        />
      </label>
      {providerId !== DEFAULT_GENERATOR_PROVIDER && (
        <div className="flex items-center gap-3 text-sm">
          <span className="w-24 shrink-0">
            {t("voice.packs.settings.apiKey")}
          </span>
          <ApiKeyField
            value={settings?.post_process_api_keys?.[providerId] ?? ""}
            onBlur={(v) => void updatePostProcessApiKey(providerId, v.trim())}
            disabled={false}
            placeholder={t("voice.packs.settings.apiKeyPlaceholder")}
          />
        </div>
      )}
      <label className="flex items-center gap-3 text-sm">
        <span className="w-24 shrink-0">{t("voice.packs.settings.model")}</span>
        <Input
          variant="compact"
          className="flex-1"
          maxLength={MAX_MODEL_LENGTH}
          value={model}
          onChange={(e) => setModel(e.target.value)}
          onBlur={() => {
            if (
              model.trim() &&
              (model.trim() !== savedModel || providerId !== savedProvider)
            ) {
              void save(providerId, model);
            }
          }}
        />
      </label>
      {!model.trim() && (
        <p className="text-xs text-warning">
          {t("voice.packs.settings.modelRequired")}
        </p>
      )}
      {error && (
        <p className="text-sm text-warning" role="alert">
          {error}
        </p>
      )}
      <p className="text-xs text-ink-3">{t("voice.packs.settings.privacy")}</p>
    </div>
  );
};
