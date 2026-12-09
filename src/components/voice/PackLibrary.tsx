import React, { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands, type LibraryEntry } from "@/bindings";
import { Button } from "../ui/Button";
import { packErrorMessage } from "./packErrors";

interface PackLibraryProps {
  onInstalled: () => void;
}

export const PackLibrary: React.FC<PackLibraryProps> = ({ onInstalled }) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [entries, setEntries] = useState<LibraryEntry[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [installing, setInstalling] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await commands.voiceLibraryIndex();
      if (res.status === "ok") setEntries(res.data);
      else setError(packErrorMessage(t, res.error));
    } catch (e) {
      setError(packErrorMessage(t, String(e)));
    } finally {
      setLoading(false);
    }
  }, [t]);

  useEffect(() => {
    if (open && entries === null && !loading && !error) void load();
  }, [open, entries, loading, error, load]);

  const install = async (id: string) => {
    setInstalling(id);
    setError(null);
    try {
      const res = await commands.voiceInstallFromLibrary(id);
      if (res.status === "ok") onInstalled();
      else setError(packErrorMessage(t, res.error));
    } catch (e) {
      setError(packErrorMessage(t, String(e)));
    } finally {
      setInstalling(null);
    }
  };

  if (!open) {
    return (
      <div className="p-4">
        <Button size="sm" variant="secondary" onClick={() => setOpen(true)}>
          {t("voice.packs.library.browse")}
        </Button>
      </div>
    );
  }

  return (
    <div className="p-4 space-y-3">
      <h3 className="text-sm font-medium">{t("voice.packs.library.title")}</h3>
      {loading && (
        <p className="text-sm text-ink-3">{t("voice.packs.library.loading")}</p>
      )}
      {error && (
        <div className="flex items-center gap-3">
          <p className="text-sm text-warning" role="alert">
            {error}
          </p>
          {entries === null && (
            <Button size="sm" variant="secondary" onClick={() => void load()}>
              {t("voice.packs.library.retry")}
            </Button>
          )}
        </div>
      )}
      {entries?.map((entry) => (
        <div key={entry.id} className="flex items-center gap-3">
          <div className="flex-1 min-w-0">
            <p className="text-sm font-medium">{entry.title}</p>
            <p className="text-xs text-ink-3">{entry.description}</p>
            <p className="text-xs text-ink-3">
              {[
                entry.terms_count != null &&
                  t("voice.packs.library.terms", { count: entry.terms_count }),
                entry.sentences_count != null &&
                  t("voice.packs.library.sentences", {
                    count: entry.sentences_count,
                  }),
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
          </div>
          <Button
            size="sm"
            disabled={installing !== null}
            onClick={() => void install(entry.id)}
          >
            {t("voice.packs.library.install")}
          </Button>
        </div>
      ))}
    </div>
  );
};
