import { test, expect, type Page } from "@playwright/test";

interface MockOpts {
  generalDone?: boolean;
  generateError?: string;
  installError?: string;
  libraryError?: boolean;
  libraryInstallError?: string;
  dialogPath?: string | null;
  customBaseUrl?: string;
  setGeneratorError?: string;
}

const PACKS = [
  {
    id: "preset-web",
    title: "Web development",
    source: "preset",
    enabled: false,
    recorded: 2,
    total: 10,
  },
  {
    id: "my-k8s",
    title: "Kubernetes",
    source: "generated",
    enabled: true,
    recorded: 0,
    total: 12,
  },
];

async function mockTauri(page: Page, opts: MockOpts = {}) {
  await page.addInitScript(
    ({ o, packs }) => {
      const w = window as any;
      const argsLog: any[] = [];
      w.__voiceArgs = argsLog;
      const generated = {
        schema: 1,
        id: "kubernetes-ops",
        title: "Kubernetes ops",
        description: "",
        language: "en",
        terms: ["kubectl", "Helm"],
        sentences: Array.from({ length: 30 }, (_, i) => ({
          id: `s${i}`,
          text: `Generated sentence ${i + 1}`,
        })),
        source: "generated",
      };
      const gen = { provider: "custom", model: "llama3.2:3b" };
      const handlers: Record<string, (args: any) => any> = {
        voice_set_pack_generator: (a) => {
          if (o.setGeneratorError) throw o.setGeneratorError;
          gen.provider = a.providerId;
          gen.model = a.model;
          return null;
        },
        get_app_settings: () => ({
          onboarding_completed: true,
          selected_model: "mock",
          debug_mode: false,
          post_process_enabled: false,
          app_language: "en",
          pack_generator_provider_id: gen.provider,
          pack_generator_model: gen.model,
          post_process_providers: [
            {
              id: "custom",
              label: "Custom",
              base_url: o.customBaseUrl ?? "http://localhost:11434/v1",
            },
            { id: "groq", label: "Groq", base_url: "https://api.groq.com/v1" },
            {
              id: "openai",
              label: "OpenAI",
              base_url: "https://api.openai.com/v1",
            },
          ],
          post_process_api_keys: {},
          post_process_models: { openai: "gpt-4o-mini" },
        }),
        get_default_settings: () => ({}),
        get_retired_models: () => [],
        get_available_models: () => [],
        get_active_notices: () => [],
        get_available_microphones: () => [],
        get_available_output_devices: () => [],
        voice_get_overview: () => ({
          counts: { train: 3, test: 1, untrained_corrections: 0 },
          general_done: !!o.generalDone,
          can_train: false,
          packs,
          last_training: null,
        }),
        voice_set_pack_enabled: () => null,
        voice_remove_pack: () => null,
        voice_export_pack: () => null,
        voice_import_pack: () => generated,
        voice_generate_pack: () => {
          if (o.generateError) throw o.generateError;
          return generated;
        },
        voice_install_pack: () => {
          if (o.installError) throw o.installError;
          return null;
        },
        voice_pack_sentences: () => [
          {
            sentence_id: "s1",
            text: "Pack sentence one",
            source: { kind: "pack", pack_id: "my-k8s" },
            split: "train",
          },
        ],
        voice_library_index: () => {
          if (o.libraryError) throw "network";
          return [1, 2, 3, 4].map((n) => ({
            id: `lib-${n}`,
            title: `Library pack ${n}`,
            description: `Description ${n}`,
            terms_count: 5,
            sentences_count: 20,
            path: `p${n}.json`,
            sha256: "x",
          }));
        },
        voice_install_from_library: () => {
          if (o.libraryInstallError) throw o.libraryInstallError;
          return generated;
        },
        "plugin:dialog|save": () => o.dialogPath ?? null,
        "plugin:dialog|open": () => o.dialogPath ?? null,
        "plugin:event|listen": () => 1,
        "plugin:event|unlisten": () => null,
      };
      let cb = 0;
      w.__TAURI_INTERNALS__ = {
        invoke: async (cmd: string, args: any) => {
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
    },
    { o: opts, packs: PACKS },
  );
}

async function openVoice(page: Page) {
  await page.goto("/");
  await expect(
    page.getByText("General", { exact: true }).first(),
  ).toBeVisible();
  await page.getByText("Voice", { exact: true }).first().click();
}

const calls = (page: Page, cmd: string) =>
  page.evaluate(
    (c) => (window as any).__voiceArgs.filter((a: any) => a.cmd === c),
    cmd,
  );

async function generate(page: Page) {
  await page.getByLabel("Topic").fill("Kubernetes ops");
  await page.getByRole("button", { name: "Generate" }).click();
}

test.describe("Voice packs", () => {
  test("locked until the general reading is done", async ({ page }) => {
    await mockTauri(page, { generalDone: false });
    await openVoice(page);
    await expect(
      page.getByText("Finish the general reading first"),
    ).toBeVisible();
    await expect(page.getByRole("button", { name: "Generate" })).toHaveCount(0);
  });

  test("toggle calls voice_set_pack_enabled; presets have no Remove", async ({
    page,
  }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await expect(page.getByText("Recorded 2 / 10")).toBeVisible();
    await page.getByRole("checkbox", { name: "Web development" }).click({
      force: true,
    });
    const set = await calls(page, "voice_set_pack_enabled");
    expect(set[0].args).toEqual({ id: "preset-web", enabled: true });
    // Only the generated pack can be removed.
    await expect(page.getByRole("button", { name: "Remove" })).toHaveCount(1);
  });

  test("Remove asks first; No keeps the pack, Yes removes it", async ({
    page,
  }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await page.getByRole("button", { name: "Remove", exact: true }).click();
    await expect(page.getByText("Remove this pack?")).toBeVisible();
    expect(await calls(page, "voice_remove_pack")).toHaveLength(0);
    await page.getByRole("button", { name: "No", exact: true }).click();
    await expect(page.getByText("Remove this pack?")).toHaveCount(0);
    await page.getByRole("button", { name: "Remove", exact: true }).click();
    await page.getByRole("button", { name: "Yes" }).click();
    const rm = await calls(page, "voice_remove_pack");
    expect(rm[0].args).toEqual({ id: "my-k8s" });
  });

  test("a remote custom provider shows its host, not Ollama", async ({
    page,
  }) => {
    await mockTauri(page, {
      generalDone: true,
      customBaseUrl: "https://llm.example.com/v1",
    });
    await openVoice(page);
    await expect(page.getByText("llm.example.com")).toBeVisible();
    await expect(page.getByText("On this computer (Ollama)")).toHaveCount(0);
  });

  test("changing provider and model saves them; an empty model does not", async ({
    page,
  }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await page.getByRole("button", { name: "Change provider" }).click();
    await page.locator("button[aria-expanded]").click();
    await page.getByRole("button", { name: "OpenAI", exact: true }).click();
    // Switching fills the provider's configured model.
    await expect(page.getByLabel("Model")).toHaveValue("gpt-4o-mini");
    let set = await calls(page, "voice_set_pack_generator");
    expect(set).toHaveLength(1);
    expect(set[0].args).toEqual({ providerId: "openai", model: "gpt-4o-mini" });

    await page.getByLabel("Model").fill("gpt-4o");
    await page.getByLabel("Model").blur();
    set = await calls(page, "voice_set_pack_generator");
    expect(set).toHaveLength(2);
    expect(set[1].args).toEqual({ providerId: "openai", model: "gpt-4o" });

    await page.getByLabel("Model").fill("   ");
    await page.getByLabel("Model").blur();
    expect(await calls(page, "voice_set_pack_generator")).toHaveLength(2);
    await expect(page.getByText(/Enter a model name/)).toBeVisible();
  });

  test("a provider without a known model needs one typed first", async ({
    page,
  }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await page.getByRole("button", { name: "Change provider" }).click();
    await page.locator("button[aria-expanded]").click();
    await page.getByRole("button", { name: "Groq", exact: true }).click();
    await expect(page.getByLabel("Model")).toHaveValue("");
    await expect(page.getByText(/Enter a model name/)).toBeVisible();
    expect(await calls(page, "voice_set_pack_generator")).toHaveLength(0);
    await page.getByLabel("Model").fill("mixtral");
    await page.getByLabel("Model").blur();
    const set = await calls(page, "voice_set_pack_generator");
    expect(set[0].args).toEqual({ providerId: "groq", model: "mixtral" });
  });

  test("a failed settings save shows an inline error", async ({ page }) => {
    await mockTauri(page, {
      generalDone: true,
      setGeneratorError: "bad_request",
    });
    await openVoice(page);
    await page.getByRole("button", { name: "Change provider" }).click();
    await page.getByLabel("Model").fill("other");
    await page.getByLabel("Model").blur();
    await expect(
      page.getByRole("alert").filter({ hasText: /save/i }),
    ).toBeVisible();
  });

  test("generate shows a 30 sentence preview and Save installs", async ({
    page,
  }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await expect(page.getByText("On this computer (Ollama)")).toBeVisible();
    await generate(page);
    await expect(page.getByText("Generated sentence 30")).toBeVisible();
    await expect(page.getByText("kubectl")).toBeVisible();
    await page.getByRole("button", { name: "Save" }).click();
    const inst = await calls(page, "voice_install_pack");
    expect(inst).toHaveLength(1);
    expect(inst[0].args.pack.id).toBe("kubernetes-ops");
    await expect(page.getByText("Generated sentence 30")).toHaveCount(0);
  });

  test("unreachable Ollama shows how to set it up", async ({ page }) => {
    await mockTauri(page, {
      generalDone: true,
      generateError: "provider_unreachable:ollama",
    });
    await openVoice(page);
    await generate(page);
    await expect(page.getByText(/ollama pull llama3\.2:3b/)).toBeVisible();
  });

  test("auth and model errors are explained", async ({ page }) => {
    await mockTauri(page, {
      generalDone: true,
      generateError: "provider_auth",
    });
    await openVoice(page);
    await generate(page);
    await expect(page.getByText(/check the API key/i)).toBeVisible();
  });

  test("pack_exists on save offers Regenerate", async ({ page }) => {
    await mockTauri(page, { generalDone: true, installError: "pack_exists" });
    await openVoice(page);
    await generate(page);
    await page.getByRole("button", { name: "Save" }).click();
    await expect(page.getByText(/already installed/i)).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Regenerate" }),
    ).toBeVisible();
  });

  test("generator settings show the privacy note", async ({ page }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await page.getByRole("button", { name: "Change provider" }).click();
    await expect(
      page.getByText(
        "Only your topic and description are sent. Your voice never leaves this computer.",
      ),
    ).toBeVisible();
  });

  test("library lists 4 packs and installs one", async ({ page }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await page.getByRole("button", { name: "Browse library" }).click();
    await expect(page.getByText(/^Library pack \d$/)).toHaveCount(4);
    await page.getByRole("button", { name: "Install" }).first().click();
    const inst = await calls(page, "voice_install_from_library");
    expect(inst[0].args).toEqual({ id: "lib-1" });
  });

  test("library offline shows an error and retry", async ({ page }) => {
    await mockTauri(page, { generalDone: true, libraryError: true });
    await openVoice(page);
    await page.getByRole("button", { name: "Browse library" }).click();
    await expect(page.getByText(/Couldn.t reach the library/i)).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Retry" }).last(),
    ).toBeVisible();
  });

  test("library install of an existing pack says already installed", async ({
    page,
  }) => {
    await mockTauri(page, {
      generalDone: true,
      libraryInstallError: "pack_exists",
    });
    await openVoice(page);
    await page.getByRole("button", { name: "Browse library" }).click();
    await page.getByRole("button", { name: "Install" }).first().click();
    await expect(page.getByText(/already installed/i)).toBeVisible();
  });

  test("export and import use the file dialog", async ({ page }) => {
    await mockTauri(page, { generalDone: true, dialogPath: "/tmp/p.json" });
    await openVoice(page);
    await page.getByRole("button", { name: "Export" }).first().click();
    const exp = await calls(page, "voice_export_pack");
    expect(exp[0].args).toEqual({ id: "preset-web", dest: "/tmp/p.json" });
    await page.getByRole("button", { name: "Import" }).click();
    const imp = await calls(page, "voice_import_pack");
    expect(imp[0].args).toEqual({ src: "/tmp/p.json" });
  });

  test("Read opens a reading session with the pack sentences", async ({
    page,
  }) => {
    await mockTauri(page, { generalDone: true });
    await openVoice(page);
    await page
      .getByRole("button", { name: "Read", exact: true })
      .first()
      .click();
    await expect(page.getByText("Pack sentence one")).toBeVisible();
    const r = await calls(page, "voice_pack_sentences");
    expect(r[0].args).toEqual({ id: "preset-web" });
  });
});
