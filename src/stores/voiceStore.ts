import { create } from "zustand";
import {
  commands,
  events,
  type ProbeResult,
  type TrainResult,
  type TrainStage,
  type TrainerEvent,
  type VoiceOverview,
} from "@/bindings";

export type TrainingState =
  | { phase: "idle" }
  | { phase: "running"; stage: TrainStage; pct: number; etaS: number | null }
  | { phase: "error"; code: string };

export type ProbeState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ok"; probe: ProbeResult }
  | { status: "error"; code: string };

interface VoiceStore {
  overview: VoiceOverview | null;
  /** Set when the last refresh failed. */
  loadError: string | null;
  probe: ProbeState;
  training: TrainingState;
  /** Scores from the most recent `done` event in this session. */
  result: TrainResult | null;
  /** Cancel was requested; waiting for the terminal event. */
  cancelling: boolean;
  refreshOverview: () => Promise<void>;
  runProbe: () => Promise<void>;
  startTraining: (tier: string) => Promise<void>;
  cancelTraining: () => Promise<void>;
  /** Subscribes to `voice-trainer-event` once, for the app's lifetime. */
  initTrainer: () => void;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

let trainerListening = false;
let trainerListenPending = false;

export const useVoiceStore = create<VoiceStore>((set, get) => ({
  overview: null,
  loadError: null,
  probe: { status: "idle" },
  training: { phase: "idle" },
  result: null,
  cancelling: false,
  refreshOverview: async () => {
    try {
      const result = await commands.voiceGetOverview();
      if (result.status === "ok") {
        set({ overview: result.data, loadError: null });
      } else {
        console.error("Failed to load voice overview:", result.error);
        set({ loadError: result.error });
      }
    } catch (e) {
      console.error("Failed to load voice overview:", e);
      set({ loadError: String(e) });
    }
  },
  runProbe: async () => {
    if (get().probe.status === "loading") return;
    set({ probe: { status: "loading" } });
    try {
      const res = await commands.voiceProbe();
      set({
        probe:
          res.status === "ok"
            ? { status: "ok", probe: res.data }
            : { status: "error", code: res.error },
      });
    } catch (e) {
      set({ probe: { status: "error", code: String(e) } });
    }
  },
  startTraining: async (tier) => {
    set({
      training: { phase: "running", stage: "setup", pct: 0, etaS: null },
      result: null,
      cancelling: false,
    });
    const attempt = async (): Promise<string | null> => {
      try {
        const res = await commands.voiceStartTraining(tier);
        return res.status === "error" ? res.error : null;
      } catch (e) {
        return String(e);
      }
    };
    let error = await attempt();
    if (error === "training_running") {
      // The previous job's terminal event can arrive just before its slot frees.
      await sleep(1000);
      error = await attempt();
    }
    if (error === null) return;
    if (error === "uv_missing") {
      set({
        training: { phase: "idle" },
        probe: { status: "error", code: error },
      });
    } else {
      set({ training: { phase: "error", code: error } });
    }
  },
  cancelTraining: async () => {
    set({ cancelling: true });
    let error: string | null = null;
    try {
      const res = await commands.voiceCancelTraining();
      if (res.status === "error") error = res.error;
    } catch (e) {
      error = String(e);
    }
    if (error !== null) {
      console.error("Failed to cancel training:", error);
      set({ cancelling: false });
    }
  },
  initTrainer: () => {
    if (trainerListening || trainerListenPending) return;
    trainerListenPending = true;
    events.voiceTrainerEvent
      .listen(({ payload }) => {
        void handleTrainerEvent(payload);
      })
      .then(() => {
        trainerListening = true;
      })
      .catch((e) => {
        console.error("Failed to listen for trainer events:", e);
      })
      .finally(() => {
        trainerListenPending = false;
      });
  },
}));

async function handleTrainerEvent(ev: TrainerEvent) {
  const { refreshOverview } = useVoiceStore.getState();
  if (ev.event === "progress") {
    useVoiceStore.setState({
      training: {
        phase: "running",
        stage: ev.stage,
        pct: ev.pct,
        etaS: ev.eta_s,
      },
    });
  } else if (ev.event === "done") {
    // Re-read the saved record first so the result line matches the scores.
    await refreshOverview();
    useVoiceStore.setState({
      cancelling: false,
      result: {
        gguf_path: ev.gguf_path,
        base_model: ev.base_model,
        accuracy_before: ev.accuracy_before,
        accuracy_base: ev.accuracy_base,
        accuracy_after: ev.accuracy_after,
      },
      training: { phase: "idle" },
    });
  } else if (ev.event === "error") {
    await refreshOverview();
    useVoiceStore.setState({
      result: null,
      cancelling: false,
      training:
        ev.code === "cancelled"
          ? { phase: "idle" }
          : { phase: "error", code: ev.code },
    });
  }
}
