# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow semantic versioning; before 1.0 a minor version may change tool inputs. Reconnect MCP clients after an upgrade so that they read the new tool list. This file starts at 0.20. The repository starts at 0.27.0; earlier versions were developed privately.

## [Unreleased]

### Added

- The MIT License.

### Changed

- The README is now a short front page: install, settings and one connect command per client. The detailed tool documentation moved unchanged to `docs/reference.md`.

### Fixed

- Links and unusual names in a dataset, a snapshot or a saved form can no longer lead a read or write outside its folder. Captions, masks and Image Prep folders that are links are refused with a reason.
- The review pages drop a slow sender after a fixed time, finish saves that are under way before they close, and accept a host name in any case. Two processes can no longer save the same caption review at once.
- Missing, repeated or non-finite numbers no longer crash a comparison, a search or stopping advice, or pass as evidence.
- A run that trains for more than a week counts as running in the training status, the logs and stopping advice.
- A backup is removed again when a dataset step stops before it wrote anything.

### Performance

- Advice, plans and searches read each LoRA file and Profiler report once, not once per check. Large datasets, experiment pages and review pages need fewer file reads.

## [0.27.0] - 2026-12-24

### Added

- `plan_new_training` prepares the training of a folder that Fizgig has never trained, without the browser: it lists the picture folders in `FIZGIG_DATASETS` and builds a private setup from the model's defaults, a preset or a past run, without what belonged to that run's folder and person. `plan_training_start` takes it as `setup`. No saved form, selected model or selected folder in Fizgig changes. The optional `FIZGIG_OUTPUTS` adds places for the output, and `doctor` checks it. 62 tools.
- `will_run` shows when a run saves and previews, wherever a preview of settings or of a start has it.

### Changed

- The stop preview says that `saved_epoch` is the newest saved state, and that a save of the last moments may not show yet.

## [0.26.0] - 2026-12-24

### Added

- Installation from a pinned commit or a wheel, one settings file chosen explicitly, and `fizgig-mcp doctor`.
- `compare_runs`, which compares two LoRAs on matched evidence, and an expected `role` for each prompt of `plan_full_quality_test`.
- `review_dataset`, which ranks the pictures worth a look, and `get_stopping_advice` for a run.
- `plan_training_start`, `plan_training_pause`, `plan_training_resume` and `plan_training_stop`, each under a grant of its own (`train_start`, `train_pause`, `train_resume`, `train_stop`) and off by default. `run_experiment` sends the approved request once, and submitting the plan again only reads the result. 57 tools.
- `plan_hyperparameter_search`, `continue_search`, `cancel_search` and `get_search`: a bounded search over rank, alpha, learning rate and training length, one training at a time, under the new `search` grant together with `train_start`. It never picks a winner. 61 tools.
- `fizgig-mcp config CLIENT`, which prints tested connection settings for each MCP client.
- `fizgig-mcp evaluation export` and `evaluation check`: a file with the findings, scores and content hashes of one run for other tools, in a [documented format](docs/evaluation-file.md) that belongs to no trainer.
- A guide for Fizgig on another machine, over SSH.
- Continuous integration, tests of the packaged server, a release checklist and a draft entry for the MCP Registry.

### Changed

- One check decides whether the GPU is free before every GPU operation. A busy result keeps the plan usable.
- Every tool declares what it may change. Clients now get explicit destructive and idempotent hints.
- `get_training_status` still finds a run that has trained for more than a week, and gives no handle for a paused run that Fizgig's history does not identify clearly.
- `doctor` treats ComfyUI as configured by the same rule as the GPU check, so an address alone counts.
- Native Windows can start the server. Private reviews are refused there with a reason.
- Plans that change a picture, caption or mask warn in a folder that Curate froze.
- The start, resume and search previews say in `old_logs` how many of Fizgig's oldest training logs the approval can remove, or that this is unknown.

### Fixed

- `compare_runs` says how many identical copies it did not count (`identical_copies`), lists every reason for doubt about a dataset (`unverified_reasons`) and shows differing resolutions.
- `review_dataset` and the evaluation file use the first subject's trigger word for the training folder of a run with several subjects.
- A finished pause request no longer says that the run is still training. A refused `run_experiment` names the missing grant. A search that ended before any trial finished no longer asks to test finished trials, and `gpu_hours_used` stays known while a trial starts.
- A run whose output folder or files are gone is reported as that: by `list_runs` (new field `output_folder`), `list_checkpoints` (new `note` with an empty list), `compare_runs` and every other tool that takes a LoRA or reference photo, `get_stopping_advice` and `review_dataset`. A changed file still reads as changed.
- The resume preview no longer counts the one-time loading for every epoch left. The whole time is `unknown`, with the reason, and `steps_only` gives the training steps alone. A search's estimate for a longer trial is a range, for the same reason; its upper end, which budgets use, is unchanged.
- A training plan is no longer voided by a change to the prompt or dataset file that Fizgig itself rewrites at every start. A link in its place is refused.
- Names that differ only in case count as a clash when pictures are moved, and an excluded picture's mask is found as Fizgig finds it.
- On a disk that ignores case (macOS, Windows): a run that trains on the dataset is recognised when Fizgig reports the folder in another case, captions whose names differ in case are backed up and never saved over each other, and a removal with `caption_ext` `.TXT` is refused before it can fail midway.
- `review_dataset` reports `other_folders` for regularisation, edit and slider folders too, and `unknown` when the run's record does not say, also when the folder has detail crops that may have trained.
- A dataset change is refused while a run that is starting, training, paused or queued reads the folder as another subject, regularisation, edit or slider folder, not only as its training folder. `locked_by_training` follows the same rule and can be `unknown`, and `get_training_status` lists `other_datasets_locked`. Folders that the form still names but the run's mode does not read are left out, there and in the evaluation file.
- The second folder of a slider made from photo pairs is recognised under the name Fizgig's form saves.
- Dataset and settings records report what was really written, and a caption restore gives back the exact bytes.
- A call to an unknown tool says so, and no longer blames Fizgig.
- On Windows the dashboard hashed every snapshot again at each poll, because Python reports two different times for a path and its open file.
- Review pages and the dashboard restart their stall timer after each part of a response that was sent, within the limit for the whole transfer, so fewer slow downloads are cut off. They also start without a reverse lookup of the address they bind to.
- On Windows a `FIZGIG_PYTHON` that is not an `.exe` is reported as such, `fizgig-mcp config` shows a missing settings file's path without doubled backslashes, and a caption restore says that the MCP puts back the files whose bytes Fizgig would change.

## [0.25.0] - 2026-12-22

### Added

- `score_two_subjects` accepts the `experiment_id` of a full-quality test and averages by LoRA, scene and seed.
- `list_render_profiles` reads LoRA Manager trigger words with `loras`, and the record of a LoRA copy lists the words read back.
- Full-quality plans and records show ComfyUI's git commit.
- `inspect_dataset` lists the id of each picture, in pages.

### Changed

- A recaption is also refused while a Studio model is loaded, a LoRA extraction runs or this Fizgig works for another computer.

### Fixed

- A finished dataset record shows its final progress, and a complete removal of several pictures no longer reads `partial: true`.

## [0.24.0] - 2026-12-22

### Added

- `plan_picture_removal` and `plan_picture_restore` under the new `remove` grant.
- `plan_recaption` and `plan_caption_restore` under the new `recaption` grant. 50 tools.

## [0.23.2] - 2026-12-22

### Changed

- A paused run no longer blocks ComfyUI renders; the plan carries a warning. A loaded Studio model, a LoRA extraction and work for another computer now block, and `busy` names each reason.

## [0.23.1] - 2026-12-22

### Fixed

- ComfyUI renders wait for Image Prep, the Look Filter and AI captions.

## [0.23.0] - 2026-12-22

### Added

- Findings carry `meaning`, one plain line, and `next_test`, the cheapest useful test.

### Changed

- In pictures without a trigger, a similarity of 0.2 or less counts as no bleed, and one between 0.2 and the match line as traces.

## [0.22.0] - 2026-12-22

### Added

- Full-quality renders in ComfyUI: `list_render_profiles`, `plan_full_quality_test`, `get_full_quality_renders` and `plan_comfy_loras`, under the new `comfy` grant. 46 tools.

## [0.21.0] - 2026-12-22

### Added

- `get_mask_info` and `check_trigger_tokens`. 42 tools.
- `get_training_signals` classifies training-log events.

## [0.20.1] - 2026-12-22

### Fixed

- Sample prompts are read as Fizgig reads them: `#` lines are skipped and inline flags dropped, so prompt indices match the preview files.

## [0.20.0] - 2026-12-22

### Added

- `score_two_subjects` scores both people in couple pictures with Fizgig's own face models. 40 tools.
- `preview_quality` says whether training previews used a Turbo LoRA. Findings that rest on such previews ask for a full-quality check.
