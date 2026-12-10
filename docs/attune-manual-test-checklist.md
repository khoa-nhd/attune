## Manual test checklist (for the user; needs mic and GUI; install the built installer yourself)
1. Fresh install -> welcome card -> read the 60 sentences.
   - [ ] Make one silent attempt: it is rejected and you are asked to re-read.
   - [ ] Make one mumbled attempt: a Confirm prompt shows the transcript; try both Keep and Read again.
   - [ ] Press the dictation shortcut while recording a training sentence: no dictation starts or pastes, training recording is unaffected.
2. Train, then close the app mid-training, then reopen.
   - [ ] No orphan python/uv process in Task Manager.
   - [ ] No candidate `attune-voice-v*.gguf` left half-written in the `models/` folder.
   - [ ] First run: uv missing shows the install card (try with and without uv).
3. Train again to the end.
   - [ ] Score card shows before/base/after; if after is better by 1.0 or more, dictation uses the new model; otherwise the old model stays.
   - [ ] OS notification appears when training ends.
4. Packs.
   - [ ] Install a library pack (sha256 checked).
   - [ ] Generate a pack with Ollama stopped (clear error) and then running (30 sentences, 20-60 terms).
   - [ ] Import a hand-edited broken pack: clear validation error, nothing installed.
   - [ ] Enable/disable a pack; its terms are added/removed for dictation.
5. Corrections.
   - [ ] Correct 20 history entries: prompt "Train with these 20?" appears.
   - [ ] Choose Later: prompt hidden and no training starts.
   - [ ] After Later, restart the app: the prompt stays hidden.
6. Extra for the build fix: after install, confirm `<install dir>\_up_\trainer\pyproject.toml` exists and there is no `.venv` in it.
7. [ ] After a training run, the trainer env exists under app data (`voice/trainer-env`) and NOT in the install dir.

