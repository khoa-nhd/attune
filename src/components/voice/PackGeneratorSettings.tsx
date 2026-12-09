import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { Input } from "../ui/Input";
import { ProviderSelect } from "../settings/PostProcessingSettingsApi/ProviderSelect";
import { ApiKeyField } from "../settings/PostProcessingSettingsApi/ApiKeyField";

export const DEFAULT_GENERATOR_PROVIDER = "custom";
export const DEFAULT_GENERATOR_MODEL = "llama3.2:3b";

/** Which provider and model write AI packs. Keys are the post-processing ones. */
export const PackGeneratorSettings: React.FC = () => {
  const { t } = useTranslation();
  const { settings, refreshSettings, updatePostProcessApiKey } = useSettings();
  const providers = settings?.post_process_providers ?? [];
  const providerId =
    settings?.pack_generator_provider_id ?? DEFAULT_GENERATOR_PROVIDER;
  const savedModel = settings?.pack_generator_model ?? DEFAULT_GENERATOR_MODEL;
  const [model, setModel] = useState(savedModel);

  useEffect(() => setModel(savedModel), [savedModel]);

  const save = async (nextProvider: string, nextModel: string) => {
    const res = await commands.voiceSetPackGenerator(nextProvider, nextModel);
    if (res.status === "error") console.error(res.error);
    await refreshSettings();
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
          onChange={(id) => void save(id, model)}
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
          value={model}
          onChange={(e) => setModel(e.target.value)}
          onBlur={() => {
            if (model.trim() && model.trim() !== savedModel) {
              void save(providerId, model);
            }
          }}
        />
      </label>
      <p className="text-xs text-ink-3">{t("voice.packs.settings.privacy")}</p>
    </div>
  );
};
