import { create } from "zustand";
import { commands, type VoiceOverview } from "@/bindings";

interface VoiceStore {
  overview: VoiceOverview | null;
  refreshOverview: () => Promise<void>;
}

export const useVoiceStore = create<VoiceStore>((set) => ({
  overview: null,
  refreshOverview: async () => {
    const result = await commands.voiceGetOverview();
    if (result.status === "ok") {
      set({ overview: result.data });
    } else {
      console.error("Failed to load voice overview:", result.error);
    }
  },
}));
