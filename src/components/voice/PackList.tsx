import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { open, save } from "@tauri-apps/plugin-dialog";
import { commands, type PackSummary } from "@/bindings";
import { Button } from "../ui/Button";
import { Switch } from "../ui/Switch";
import { packErrorMessage } from "./packErrors";

interface PackListProps {
  packs: PackSummary[];
  onChanged: () => void;
  onRead: (id: string) => void;
}

export const PackList: React.FC<PackListProps> = ({
  packs,
  onChanged,
  onRead,
}) => {
  const { t } = useTranslation();
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);

  const run = async (
    action: () => Promise<{ status: string; error?: string }>,
  ) => {
    setError(null);
    try {
      const res = await action();
      if (res.status === "error")
        setError(packErrorMessage(t, res.error ?? ""));
    } catch (e) {
      setError(packErrorMessage(t, String(e)));
    }
    onChanged();
  };

  const exportPack = async (id: string) => {
    try {
      const dest = await save({
        defaultPath: `${id}.json`,
        filters: [{ name: "JSON", extensions: ["json"] }],
      });
      if (!dest) return;
      await run(() => commands.voiceExportPack(id, dest));
    } catch (e) {
      setError(packErrorMessage(t, String(e)));
    }
  };

  const importPack = async () => {
    try {
      const src = await open({
        multiple: false,
        filters: [{ name: "JSON", extensions: ["json"] }],
      });
      if (typeof src !== "string") return;
      await run(() => commands.voiceImportPack(src));
    } catch (e) {
      setError(packErrorMessage(t, String(e)));
    }
  };

  return (
    <div className="divide-y divide-line">
      {packs.length === 0 && (
        <p className="p-4 text-sm text-ink-3">{t("voice.packs.none")}</p>
      )}
      {packs.map((pack) => (
        <div key={pack.id} className="p-4 flex items-center gap-3">
          <Switch
            checked={pack.enabled}
            ariaLabel={t("voice.packs.enable", { title: pack.title })}
            onChange={(enabled) =>
              void run(() => commands.voiceSetPackEnabled(pack.id, enabled))
            }
          />
          <div className="flex-1 min-w-0">
            <p className="text-sm font-medium truncate">{pack.title}</p>
            <p className="text-xs text-ink-3">
              {t("voice.packs.recorded", {
                recorded: pack.recorded,
                total: pack.total,
              })}
            </p>
          </div>
          <Button size="sm" variant="secondary" onClick={() => onRead(pack.id)}>
            {t("voice.packs.read")}
          </Button>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => void exportPack(pack.id)}
          >
            {t("voice.packs.export")}
          </Button>
          {pack.source !== "preset" &&
            (confirming === pack.id ? (
              <span className="flex items-center gap-2 text-sm">
                {t("voice.packs.removeConfirm")}
                <Button
                  size="sm"
                  variant="danger-ghost"
                  onClick={() => {
                    setConfirming(null);
                    void run(() => commands.voiceRemovePack(pack.id));
                  }}
                >
                  {t("voice.packs.yes")}
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => setConfirming(null)}
                >
                  {t("voice.packs.no")}
                </Button>
              </span>
            ) : (
              <Button
                size="sm"
                variant="danger-ghost"
                onClick={() => setConfirming(pack.id)}
              >
                {t("voice.packs.remove")}
              </Button>
            ))}
        </div>
      ))}
      <div className="p-4 flex items-center gap-3">
        <Button size="sm" variant="secondary" onClick={() => void importPack()}>
          {t("voice.packs.import")}
        </Button>
        {error && (
          <p className="text-sm text-warning" role="alert">
            {error}
          </p>
        )}
      </div>
    </div>
  );
};
