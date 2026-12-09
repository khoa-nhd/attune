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
  refreshOverview: () => Promise<void>;
  runProbe: () => Promise<void>;
  startTraining: (tier: string) => Promise<void>;
  cancelTraining: () => Promise<void>;
  /** Subscribes to `voice-trainer-event` once, for the app's lifetime. */
  initTrainer: () => void;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

let trainerListening = false;

export const useVoiceStore = create<VoiceStore>((set, get) => ({
  overview: null,
  loadError: null,
  probe: { status: "idle" },
  training: { phase: "idle" },
  result: null,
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
    set({ training: { phase: "running", stage: "setup", pct: 0, etaS: null } });
    let res = await commands.voiceStartTraining(tier);
    if (res.status === "error" && res.error === "training_running") {
      // The previous job's terminal event can arrive just before its slot frees.
      await sleep(1000);
      res = await commands.voiceStartTraining(tier);
    }
    if (res.status === "error") {
      set({ training: { phase: "error", code: res.error } });
    }
  },
  cancelTraining: async () => {
    await commands.voiceCancelTraining();
  },
  initTrainer: () => {
    if (trainerListening) return;
    trainerListening = true;
    void events.voiceTrainerEvent.listen(({ payload }) => {
      void handleTrainerEvent(payload);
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
      training:
        ev.code === "cancelled"
          ? { phase: "idle" }
          : { phase: "error", code: ev.code },
    });
  }
}
