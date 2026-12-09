import { test, expect, type Page } from "@playwright/test";

// Mocks the Tauri IPC layer so the real app renders in a plain browser.
// `voice_stop_sentence` answers from a script: Accept, Reject{silent}, Accept, Accept.
interface MockOpts {
  zeroCounts?: boolean;
  stopScript?: any[];
  failOverview?: boolean;
  /** Start/stop wait until the test calls window.__gates.start()/stop(). */
  gateStart?: boolean;
  gateStop?: boolean;
}

async function mockTauri(page: Page, opts: MockOpts = {}) {
  await page.addInitScript((o) => {
    const w = window as any;
    const stopScript: any[] = o.stopScript ?? [
      { verdict: { verdict: "accept" } },
      { verdict: { verdict: "reject", issue: "silent" } },
      { verdict: { verdict: "accept" } },
      { verdict: { verdict: "accept" } },
    ];
    const argsLog: any[] = [];
    w.__voiceArgs = argsLog;
    w.__gates = {};
    let stopCalls = 0;
    const calls: string[] = [];
    w.__voiceCalls = calls;
    const sentences = [1, 2, 3].map((n) => ({
      id: `g${n}`,
      text: `Mock sentence number ${n}`,
      tags: [],
      test: n === 1,
    }));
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
      voice_get_overview: () => {
        if (o.failOverview && !w.__overviewOk) throw "boom";
        return {
          counts: o.zeroCounts
            ? { train: 0, test: 0, untrained_corrections: 0 }
            : { train: 3, test: 1, untrained_corrections: 0 },
          general_done: false,
          can_train: false,
          packs: [],
          last_training: null,
        };
      },
      voice_next_general_batch: () => sentences,
      voice_start_sentence: () =>
        o.gateStart
          ? new Promise((resolve) => {
              w.__gates.start = () => resolve(null);
            })
          : null,
      voice_resolve_pending: (a) => ({ id: `kept-${a.pendingId}` }),
      voice_stop_sentence: async () => {
        if (o.gateStop) {
          await new Promise<void>((resolve) => {
            w.__gates.stop = resolve;
          });
        }
        const r = stopScript[stopCalls++];
        return {
          transcript: "",
          pending_id: null,
          sample: { id: `sample-${stopCalls}` },
          ...r,
        };
      },
      voice_sample_path: (a) => `/tmp/${a.sampleId}.wav`,
      voice_cancel_sentence: () => null,
      "plugin:event|listen": () => 1,
      "plugin:event|unlisten": () => null,
    };
    let cb = 0;
    w.__TAURI_INTERNALS__ = {
      invoke: async (cmd: string, args: any) => {
        calls.push(cmd);
        argsLog.push({ cmd, args });
        const h = handlers[cmd];
        return h ? h(args) : null;
      },
      transformCallback: () => ++cb,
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

test.describe("Voice training", () => {
  test("reads three sentences with a retry after a silent take", async ({
    page,
  }) => {
    await mockTauri(page, { zeroCounts: true });
    await page.goto("/");
    await expect(
      page.getByText("General", { exact: true }).first(),
    ).toBeVisible();
    await page.getByText("Voice", { exact: true }).first().click();

    await expect(page.getByText(/about 60 short sentences/i)).toBeVisible();
    await page.getByRole("button", { name: "Start reading" }).click();

    await expect(page.getByText("1 / 3")).toBeVisible();
    await expect(page.getByText("Mock sentence number 1")).toBeVisible();

    // Sentence 1: Accept -> next sentence.
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("2 / 3")).toBeVisible();

    // Sentence 2: Reject (silent) -> reason + Read again.
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(
      page.getByRole("button", { name: "Read again" }),
    ).toBeVisible();
    await expect(page.getByText(/didn.t hear anything/i)).toBeVisible();
    await expect(page.getByText("2 / 3")).toBeVisible();

    // Retry: Accept -> sentence 3.
    await page.getByRole("button", { name: "Read again" }).click();
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("3 / 3")).toBeVisible();

    // Last sentence: Accept -> finished view.
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("All done")).toBeVisible();
  });

  test("space bar toggles recording but not while typing", async ({ page }) => {
    await mockTauri(page, { zeroCounts: true });
    await page.goto("/");
    await expect(
      page.getByText("General", { exact: true }).first(),
    ).toBeVisible();
    await page.getByText("Voice", { exact: true }).first().click();
    await page.getByRole("button", { name: "Start reading" }).click();
    await expect(page.getByText("1 / 3")).toBeVisible();

    await page.locator("body").press("Space");
    await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
    await page.locator("body").press("Space");
    await expect(page.getByText("2 / 3")).toBeVisible();

    // An input swallows Space.
    await page.evaluate(() => {
      const input = document.createElement("input");
      input.id = "probe";
      document.body.appendChild(input);
      input.focus();
    });
    await page.keyboard.press("Space");
    await page.waitForTimeout(500);
    const starts = await page.evaluate(
      () =>
        (window as any).__voiceCalls.filter(
          (c: string) => c === "voice_start_sentence",
        ).length,
    );
    expect(starts).toBe(1); // only the first, body-level Space
  });

  test("two quick Space presses start only one recording", async ({ page }) => {
    await mockTauri(page, { zeroCounts: true, gateStart: true });
    await page.goto("/");
    await page.getByText("Voice", { exact: true }).first().click();
    await page.getByRole("button", { name: "Start reading" }).click();
    await expect(page.getByText("1 / 3")).toBeVisible();
    await page.locator("body").press("Space");
    await page.locator("body").press("Space");
    await page.evaluate(() => (window as any).__gates.start());
    await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
    const starts = await page.evaluate(
      () =>
        (window as any).__voiceCalls.filter(
          (c: string) => c === "voice_start_sentence",
        ).length,
    );
    expect(starts).toBe(1);
  });

  const confirmScript = [
    {
      verdict: { verdict: "confirm", issue: "mismatch" },
      transcript: "hello there",
      pending_id: "p1",
      sample: null,
    },
    { verdict: { verdict: "accept" } },
    { verdict: { verdict: "accept" } },
  ];

  test("confirm shows the transcript and Keep resolves and advances", async ({
    page,
  }) => {
    await mockTauri(page, { zeroCounts: true, stopScript: confirmScript });
    await page.goto("/");
    await page.getByText("Voice", { exact: true }).first().click();
    await page.getByRole("button", { name: "Start reading" }).click();
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("We heard: hello there")).toBeVisible();
    await page.getByRole("button", { name: "Keep" }).click();
    await expect(page.getByText("2 / 3")).toBeVisible();
    const resolved = await page.evaluate(() =>
      (window as any).__voiceArgs.find(
        (c: any) => c.cmd === "voice_resolve_pending",
      ),
    );
    expect(resolved.args).toEqual({ pendingId: "p1", keep: true });
  });

  test("leaving the section with a pending confirm cancels it", async ({
    page,
  }) => {
    await mockTauri(page, { zeroCounts: true, stopScript: confirmScript });
    await page.goto("/");
    await page.getByText("Voice", { exact: true }).first().click();
    await page.getByRole("button", { name: "Start reading" }).click();
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("We heard: hello there")).toBeVisible();
    await page.getByText("General", { exact: true }).first().click();
    await expect
      .poll(() =>
        page.evaluate(() =>
          (window as any).__voiceCalls.includes("voice_cancel_sentence"),
        ),
      )
      .toBe(true);
  });

  test("leaving while a stop is in flight resolves the confirm clip", async ({
    page,
  }) => {
    await mockTauri(page, {
      zeroCounts: true,
      gateStop: true,
      stopScript: [
        {
          verdict: { verdict: "confirm", issue: "mismatch" },
          transcript: "hi",
          pending_id: "p9",
          sample: null,
        },
      ],
    });
    await page.goto("/");
    await page.getByText("Voice", { exact: true }).first().click();
    await page.getByRole("button", { name: "Start reading" }).click();
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Checking your recording")).toBeVisible();
    await page.getByText("General", { exact: true }).first().click();
    await page.evaluate(() => (window as any).__gates.stop());
    await expect
      .poll(() =>
        page.evaluate(
          () =>
            (window as any).__voiceArgs.find(
              (c: any) => c.cmd === "voice_resolve_pending",
            )?.args,
        ),
      )
      .toEqual({ pendingId: "p9", keep: false });
  });

  test("double-clicking Keep resolves once", async ({ page }) => {
    await mockTauri(page, { zeroCounts: true, stopScript: confirmScript });
    await page.goto("/");
    await page.getByText("Voice", { exact: true }).first().click();
    await page.getByRole("button", { name: "Start reading" }).click();
    await page.getByRole("button", { name: "Record" }).click();
    await page.getByRole("button", { name: "Stop" }).click();
    await page.getByRole("button", { name: "Keep" }).dblclick();
    await expect(page.getByText("2 / 3")).toBeVisible();
    const n = await page.evaluate(
      () =>
        (window as any).__voiceCalls.filter(
          (c: string) => c === "voice_resolve_pending",
        ).length,
    );
    expect(n).toBe(1);
  });

  test("overview load failure shows Retry", async ({ page }) => {
    await mockTauri(page, { zeroCounts: true, failOverview: true });
    await page.goto("/");
    await page.getByText("Voice", { exact: true }).first().click();
    await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
    await page.evaluate(() => ((window as any).__overviewOk = true));
    await page.getByRole("button", { name: "Retry" }).click();
    await expect(page.getByText(/about 60 short sentences/i)).toBeVisible();
  });
});
