import type { TFunction } from "i18next";

const KNOWN = [
  "bad_request",
  "provider_missing",
  "provider_auth",
  "model_not_found",
  "provider_error",
  "invalid_output",
  "pack_exists",
  "pack_not_found",
  "network",
  "too_large",
  "bad_index",
  "not_found",
  "hash_mismatch",
  "invalid_pack",
];

/** Turns a pack command error code into a translated message. */
export function packErrorMessage(t: TFunction, code: string): string {
  if (code.startsWith("provider_unreachable")) {
    const name = code.split(":")[1] ?? "";
    return name === "ollama"
      ? t("voice.packs.errors.provider_unreachable_ollama")
      : t("voice.packs.errors.provider_unreachable", { name });
  }
  return KNOWN.includes(code)
    ? t(`voice.packs.errors.${code}`)
    : t("voice.packs.errors.unknown", { error: code });
}
