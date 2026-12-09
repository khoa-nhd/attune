import { test, expect, type Page } from "@playwright/test";

interface MockOpts {
  /** Initial value of overview.show_correction_prompt. */
  prompt?: boolean;
  /** Error thrown by voice_save_correction. */
  saveError?: string;
  /** Error thrown by voice_snooze_correction_prompt. */
  snoozeError?: string;
  /** Overview counts are all zero with the prompt on (no training panel). */
  empty?: boolean;
}

async function mockTauri(page: Page, opts: MockOpts = {}) {
  await page.addInitScript((o) => {
    const w = window as any;
    w.__voiceArgs = [] as any[];
    w.__snoozed = false;
    const callbacks: Record<number, (e: any) => void> = {};
    const listeners: Record<string, number[]> = {};
    let cb = 0;
    const entry = {
      id: 5,
      file_name: "handy-5.wav",
      timestamp: 1700000000,
      saved: false,
      title: "Entry",
      transcription_text: "teh quick brown fox",
      post_processed_text: null,
      post_process_prompt: null,
      post_process_requested: false,
      source_name: null,
      language: null,
      language_source: null,
    };
    const handlers: Record<string, (args: any) => any> = {
      get_app_settings: () => ({
        onboarding_completed: true,
        selected_model: "mock",
        debug_mode: false,
        post_process_enabled: false,
        app_language: "en",
      }),
      get_default_settings: () => ({}),
      get_retired_models: () => [],
      get_available_models: () => [],
      get_active_notices: () => [],
      get_available_microphones: () => [],
      get_available_output_devices: () => [],
      get_history_entries: () => ({ entries: [entry], has_more: false }),
      voice_get_overview: () => ({
        counts: o.empty
          ? { train: 0, test: 0, untrained_corrections: 0 }
          : { train: 40, test: 10, untrained_corrections: 20 },
        general_done: true,
        can_train: false,
        packs: [],
        last_training: null,
        show_correction_prompt: !!o.prompt && !w.__snoozed,
      }),
      voice_save_correction: () => {
        if (o.saveError) throw o.saveError;
        return { id: "sample-1" };
      },
      voice_snooze_correction_prompt: () => {
        if (o.snoozeError) throw o.snoozeError;
        w.__snoozed = true;
        return null;
      },
      "plugin:event|listen": (a) => {
        (listeners[a.event] ??= []).push(a.handler);
        return a.handler;
      },
      "plugin:event|unlisten": () => null,
    };
    w.__TAURI_INTERNALS__ = {
      invoke: async (cmd: string, args: any) => {
        w.__voiceArgs.push({ cmd, args });
        const h = handlers[cmd];
        return h ? h(args) : null;
      },
      transformCallback: (f: (e: any) => void) => {
        callbacks[++cb] = f;
        return cb;
      },
      unregisterCallback: () => {},
      convertFileSrc: (p: string) => p,
      metadata: {
        currentWindow: { label: "main" },
        currentWebview: { label: "main", windowLabel: "main" },
      },
    };
    w.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener: () => {} };
    w.__TAURI_OS_PLUGIN_INTERNALS__ = {
      platform: "linux",
      family: "unix",
      os_type: "linux",
      version: "1",
      arch: "x86_64",
      eol: "\n",
    };
  }, opts);
}

const calls = (page: Page, cmd: string) =>
  page.evaluate(
    (c) => (window as any).__voiceArgs.filter((a: any) => a.cmd === c) as any[],
    cmd,
  );

async function openSection(page: Page, name: string) {
  await page.goto("/");
  await expect(
    page.getByText("General", { exact: true }).first(),
  ).toBeVisible();
  await page.getByText(name, { exact: true }).first().click();
}

test.describe("History corrections", () => {
  test("correcting an entry calls voice_save_correction", async ({ page }) => {
    await mockTauri(page);
    await openSection(page, "History");
    await page.getByRole("button", { name: "Correct", exact: true }).click();
    const field = page.getByRole("textbox", { name: "Corrected text" });
    await expect(field).toHaveValue("teh quick brown fox");
    await field.fill("the quick brown fox");
    await page.getByRole("button", { name: "Save correction" }).click();
    await expect(page.getByText("Saved as a training sample")).toBeVisible();
    const [saved] = await calls(page, "voice_save_correction");
    expect(saved.args).toEqual({
      historyId: 5,
      correctedText: "the quick brown fox",
    });
  });

  test("shows the deleted-recording message", async ({ page }) => {
    await mockTauri(page, { saveError: "audio_missing" });
    await openSection(page, "History");
    await page.getByRole("button", { name: "Correct", exact: true }).click();
    await page.getByRole("button", { name: "Save correction" }).click();
    await expect(
      page.getByText(
        "This recording was already deleted. Turn on recording retention to learn from corrections.",
      ),
    ).toBeVisible();
  });
});

test.describe("Correction errors", () => {
  for (const [code, text] of [
    ["training_running", "Training is running. Try again when it finishes."],
    ["audio_unreadable", "Couldn't read this recording's audio."],
  ] as const) {
    test(`${code} shows its message`, async ({ page }) => {
      await mockTauri(page, { saveError: code });
      await openSection(page, "History");
      await page.getByRole("button", { name: "Correct", exact: true }).click();
      await page.getByRole("button", { name: "Save correction" }).click();
      await expect(page.getByText(text)).toBeVisible();
    });
  }
});

test.describe("Correction prompt", () => {
  test("a failed snooze shows an error and keeps the banner", async ({
    page,
  }) => {
    await mockTauri(page, { prompt: true, snoozeError: "boom" });
    await openSection(page, "Voice");
    await page.getByRole("button", { name: "Later" }).click();
    await expect(page.getByText("Couldn't snooze the prompt.")).toBeVisible();
    await expect(
      page.getByText("You fixed 20 sentences. Train more with them?"),
    ).toBeVisible();
  });

  test("no Train now without a training panel", async ({ page }) => {
    await mockTauri(page, { prompt: true, empty: true });
    await openSection(page, "Voice");
    await expect(page.getByRole("button", { name: "Later" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Train now" })).toHaveCount(
      0,
    );
  });

  test("banner shows when the overview asks for it, Later snoozes", async ({
    page,
  }) => {
    await mockTauri(page, { prompt: true });
    await openSection(page, "Voice");
    await expect(
      page.getByText("You fixed 20 sentences. Train more with them?"),
    ).toBeVisible();
    await expect(page.getByRole("button", { name: "Train now" })).toBeVisible();
    await page.getByRole("button", { name: "Later" }).click();
    await expect(
      page.getByText("You fixed 20 sentences. Train more with them?"),
    ).toHaveCount(0);
    expect((await calls(page, "voice_snooze_correction_prompt")).length).toBe(
      1,
    );
    expect((await calls(page, "voice_start_training")).length).toBe(0);
  });

  test("no banner without the flag", async ({ page }) => {
    await mockTauri(page, { prompt: false });
    await openSection(page, "Voice");
    await expect(page.getByText("Your recordings")).toBeVisible();
    await expect(page.getByText(/You fixed/)).toHaveCount(0);
  });

  test("footer chip opens the Voice section", async ({ page }) => {
    await mockTauri(page, { prompt: true });
    await page.goto("/");
    await page
      .getByRole("button", { name: "Corrections ready to train" })
      .click();
    await expect(
      page.getByText("You fixed 20 sentences. Train more with them?"),
    ).toBeVisible();
  });
});
