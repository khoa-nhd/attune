import { test, expect, type Page } from "@playwright/test";

// Mocks the Tauri IPC layer, including events: window.__emit(name, payload)
// delivers to whatever the app listened for.
interface MockOpts {
  canTrain?: boolean;
  counts?: { train: number; test: number };
  probe?: any;
  probeError?: string;
  selectedModel?: string;
  lastTraining?: any;
  /** Overview returned once a `done`/`error` event was emitted. */
  afterDone?: any;
  startError?: string;
  /** Fail the first N start calls with `training_running`. */
  startRunningTimes?: number;
}

async function mockTauri(page: Page, opts: MockOpts = {}) {
  await page.addInitScript((o) => {
    const w = window as any;
    w.__voiceCalls = [] as string[];
    w.__voiceArgs = [] as any[];
    w.__finished = false;
    w.__probeOk = !o.probeError;
    let startCalls = 0;
    const callbacks: Record<number, (e: any) => void> = {};
    const listeners: Record<string, number[]> = {};
    let cb = 0;
    w.__emit = (name: string, payload: any) => {
      if (name === "voice-trainer-event" && payload.event !== "progress") {
        w.__finished = true;
      }
      (listeners[name] ?? []).forEach((id) =>
        callbacks[id]?.({ event: name, id, payload }),
      );
    };
    const counts = o.counts ?? { train: 40, test: 10 };
    const handlers: Record<string, (args: any) => any> = {
      get_app_settings: () => ({
        onboarding_completed: true,
        selected_model: o.selectedModel ?? "mock",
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
      voice_get_overview: () => ({
        counts: { ...counts, untrained_corrections: 0 },
        general_done: true,
        can_train: o.canTrain ?? true,
        packs: [],
        last_training:
          w.__finished && o.afterDone !== undefined
            ? o.afterDone
            : (o.lastTraining ?? null),
      }),
      voice_probe: () => {
        if (o.probeError && !w.__probeOk) throw o.probeError;
        return (
          o.probe ?? {
            device: "cpu",
            vram_gb: null,
            ram_gb: 16,
            tier: "small_en",
            eta_s: 14400,
            needs_download: true,
          }
        );
      },
      voice_start_training: () => {
        startCalls++;
        if (o.startRunningTimes && startCalls <= o.startRunningTimes)
          throw "training_running";
        if (o.startError) throw o.startError;
        return null;
      },
      voice_cancel_training: () => null,
      "plugin:event|listen": (a) => {
        (listeners[a.event] ??= []).push(a.handler);
        return a.handler;
      },
      "plugin:event|unlisten": () => null,
    };
    w.__TAURI_INTERNALS__ = {
      invoke: async (cmd: string, args: any) => {
        w.__voiceCalls.push(cmd);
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

const emit = (page: Page, payload: any) =>
  page.evaluate(
    (p) => (window as any).__emit("voice-trainer-event", p),
    payload,
  );

const done = {
  event: "done",
  gguf_path: "/x.gguf",
  base_model: "small_en",
  accuracy_before: 80.0,
  accuracy_base: 70.2,
  accuracy_after: 91.5,
};

const record = (
  accepted: boolean,
  model_id: string | null,
  scores: [number, number, number] = [80.0, 70.2, 91.5],
) => ({
  version: 1,
  model_id,
  base_model: "small_en",
  accuracy_before: scores[0],
  accuracy_base: scores[1],
  accuracy_after: scores[2],
  accepted,
  created_at: 1,
});

async function openVoice(page: Page) {
  await page.goto("/");
  await expect(
    page.getByText("General", { exact: true }).first(),
  ).toBeVisible();
  await page.getByText("Voice", { exact: true }).first().click();
}

test.describe("Voice training panel", () => {
  test("offers the lighter model, trains and shows the score card", async ({
    page,
  }) => {
    await mockTauri(page, {
      selectedModel: "attune-v1",
      afterDone: record(true, "attune-v1"),
    });
    await openVoice(page);

    await expect(page.getByText(/About ~240 min/)).toBeVisible();
    await page.getByRole("button", { name: /lighter model/i }).click();
    await expect(page.getByText(/About ~85 min/)).toBeVisible();
    await page.getByRole("button", { name: "Start training" }).click();
    const started = await page.evaluate(() =>
      (window as any).__voiceArgs.find(
        (c: any) => c.cmd === "voice_start_training",
      ),
    );
    expect(started.args).toEqual({ tier: "base_en" });

    await emit(page, {
      event: "progress",
      stage: "train",
      pct: 42,
      eta_s: 600,
      message: null,
    });
    await expect(page.getByRole("progressbar")).toHaveAttribute(
      "aria-valuenow",
      "42",
    );
    await page.getByRole("button", { name: "Cancel" }).click();
    await expect(
      page.getByRole("button", { name: "Cancelling..." }),
    ).toBeDisabled();
    expect(
      await page.evaluate(() =>
        (window as any).__voiceCalls.includes("voice_cancel_training"),
      ),
    ).toBe(true);

    await emit(page, done);
    await expect(page.getByText("80.0%")).toBeVisible();
    await expect(page.getByText("91.5%")).toBeVisible();
    await expect(page.getByText("Now using your voice model")).toBeVisible();
  });

  test("progress keeps updating while on another section", async ({ page }) => {
    await mockTauri(page);
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await page.getByText("General", { exact: true }).first().click();
    await emit(page, {
      event: "progress",
      stage: "convert",
      pct: 77,
      eta_s: null,
      message: null,
    });
    await page.getByText("Voice", { exact: true }).first().click();
    await expect(page.getByRole("progressbar")).toHaveAttribute(
      "aria-valuenow",
      "77",
    );
  });

  test("accepted but not selected points to Models", async ({ page }) => {
    await mockTauri(page, {
      selectedModel: "other",
      afterDone: record(true, "attune-v1"),
    });
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, done);
    await expect(page.getByText(/pick it in Models/i)).toBeVisible();
  });

  test("not accepted keeps the current model", async ({ page }) => {
    await mockTauri(page, { afterDone: record(false, null) });
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, done);
    await expect(page.getByText("Kept your current model")).toBeVisible();
  });

  test("last training shows on a later visit", async ({ page }) => {
    await mockTauri(page, {
      selectedModel: "attune-v1",
      lastTraining: record(true, "attune-v1"),
    });
    await openVoice(page);
    await expect(page.getByText("91.5%")).toBeVisible();
    await expect(page.getByText("Now using your voice model")).toBeVisible();
  });

  test("uv missing shows the install card and re-checks", async ({ page }) => {
    await mockTauri(page, { probeError: "uv_missing" });
    await openVoice(page);
    await expect(page.getByText(/astral.sh/)).toBeVisible();
    await page.evaluate(() => ((window as any).__probeOk = true));
    await page.getByRole("button", { name: "Check again" }).click();
    await expect(
      page.getByRole("button", { name: "Start training" }),
    ).toBeVisible();
  });

  test("vocab_only offers no training button", async ({ page }) => {
    await mockTauri(page, {
      probe: {
        device: "cpu",
        vram_gb: null,
        ram_gb: 4,
        tier: "vocab_only",
        eta_s: 0,
        needs_download: false,
      },
    });
    await openVoice(page);
    await expect(page.getByText(/word lists/i)).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Start training" }),
    ).toHaveCount(0);
  });

  test("not enough samples asks for more sentences", async ({ page }) => {
    await mockTauri(page, { canTrain: false, counts: { train: 3, test: 1 } });
    await openVoice(page);
    await expect(page.getByText("Record 46 more sentences")).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Start training" }),
    ).toHaveCount(0);
  });

  test("an error shows inline and a cancel is quiet", async ({ page }) => {
    await mockTauri(page);
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, { event: "error", code: "out_of_memory", message: "x" });
    await expect(page.getByRole("alert")).toContainText(/memory/i);

    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, { event: "error", code: "cancelled", message: "x" });
    await expect(page.getByRole("alert")).toHaveCount(0);
    await expect(
      page.getByRole("button", { name: "Start training" }),
    ).toBeVisible();
  });

  test("training_running right after a terminal event is retried once", async ({
    page,
  }) => {
    await mockTauri(page, { startRunningTimes: 1 });
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await expect(page.getByRole("button", { name: "Cancel" })).toBeVisible({
      timeout: 4000,
    });
    await expect
      .poll(
        () =>
          page.evaluate(
            () =>
              (window as any).__voiceCalls.filter(
                (c: string) => c === "voice_start_training",
              ).length,
          ),
        { timeout: 4000 },
      )
      .toBe(2);
    await expect(page.getByRole("alert")).toHaveCount(0);
  });

  test("done with a record from an older job shows a neutral line", async ({
    page,
  }) => {
    await mockTauri(page, {
      selectedModel: "old",
      afterDone: record(true, "old", [50, 40, 60]),
    });
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, done);
    await expect(page.getByText("91.5%")).toBeVisible();
    await expect(page.getByText(/new model was not installed/i)).toBeVisible();
    await expect(page.getByText("Now using your voice model")).toHaveCount(0);
    await expect(page.getByText("Installed: pick it in Models")).toHaveCount(0);
  });

  test("a later errored run drops the previous run's scores", async ({
    page,
  }) => {
    await mockTauri(page, {
      selectedModel: "old",
      lastTraining: record(true, "old", [50, 40, 60]),
      afterDone: record(true, "old", [50, 40, 60]),
    });
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, done);
    await expect(page.getByText("91.5%")).toBeVisible();
    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, { event: "error", code: "out_of_memory", message: "x" });
    await expect(page.getByRole("alert")).toBeVisible();
    await expect(page.getByText("91.5%")).toHaveCount(0);
    await expect(page.getByText("60.0%")).toBeVisible();
    await expect(page.getByText("Now using your voice model")).toBeVisible();
  });

  test("start answering uv_missing shows the install card", async ({
    page,
  }) => {
    await mockTauri(page, { startError: "uv_missing" });
    await openVoice(page);
    await page.getByRole("button", { name: "Start training" }).click();
    await expect(page.getByText(/astral.sh/)).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Check again" }),
    ).toBeVisible();
  });

  test("probe is not repeated after done or navigation", async ({ page }) => {
    await mockTauri(page, { afterDone: record(true, "mock") });
    await openVoice(page);
    await expect(
      page.getByRole("button", { name: "Start training" }),
    ).toBeVisible();
    await page.getByRole("button", { name: "Start training" }).click();
    await emit(page, done);
    await expect(page.getByText("91.5%")).toBeVisible();
    await page.getByText("General", { exact: true }).first().click();
    await page.getByText("Voice", { exact: true }).first().click();
    await expect(page.getByText("91.5%")).toBeVisible();
    const n = await page.evaluate(
      () =>
        (window as any).__voiceCalls.filter((c: string) => c === "voice_probe")
          .length,
    );
    expect(n).toBe(1);
  });
});
