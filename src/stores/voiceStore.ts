import { create } from "zustand";
import { commands, type VoiceOverview } from "@/bindings";

interface VoiceStore {
  overview: VoiceOverview | null;
  /** Set when the last refresh failed. */
  loadError: string | null;
  refreshOverview: () => Promise<void>;
}

export const useVoiceStore = create<VoiceStore>((set) => ({
  overview: null,
  loadError: null,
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
}));
