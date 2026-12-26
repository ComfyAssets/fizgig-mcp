# The evaluation file, format 1

`evaluation.json` says what one training made of its dataset: findings about pictures, scores of checkpoints, and content hashes to recognise the files by. Any tool can read it. It belongs to no trainer, and neither Fizgig MCP nor a reader such as Curate needs the other.

Status: format 1 as Fizgig MCP writes it. [Choices still open](#choices-still-open) lists the details that may still change.

## Rules

1. **Unknown is not good.** `null`, and every `state` other than `measured`, means nobody knows. A reader shows it as "not measured".
2. **The content hash is the key.** All hashes are SHA-256 of whole files, in lower-case hex. File names and the `img-` and `ds-` handles of one installation are not in the file.
3. **Private things stay out.** No path, picture, caption, prompt, trigger word, person's name or model file name. Text from a LoRA file, a cache or saved settings is written only when it is a known public value, such as an optimizer Fizgig offers. Any other text becomes `null`.
4. **A finding is a proposal.** A person decides. The file never asks for a change to be made by itself.
5. **Untrusted input.** A reader limits the size, takes known fields only, and follows no path.

## Make one

```sh
fizgig-mcp evaluation export RUN [--to FOLDER] [--experiment ID]...
fizgig-mcp evaluation check FILE [--dataset FOLDER]...
```

`RUN` is the run handle (`run-…`) that `list_runs` shows, and nothing else is taken. Without `--to`, the file goes into `evaluations/<evaluation>/` in the instance folder under `FIZGIG_STATE`, and the command prints the path. A `FOLDER` you name must exist, be an absolute path without links, and lie outside every dataset. The export refuses a folder that a run in Fizgig's history or the current form names for training, has a `curate-snapshot.json` in it or above it, or holds pictures. It writes under a temporary name and then links the final name to the finished file, which fails when that name is taken. So it never replaces a file, also not one that appears meanwhile. It refuses a drive without hard links, and a result above the 32 MiB a reader accepts. `--experiment` adds the scores of a saved epoch comparison (`compare_epochs`, `plan_evaluation`). The export starts no scan, render or training.

`check` contacts nothing. It lists what was not measured, signals this version does not know and, with `--dataset`, findings whose files have changed. A check that ran but says nothing about some items is under `partly_measured`; one that says nothing about any item counts as not measured.

**Why a command and not a tool of the server.** The file can leave the MCP's own state folder. With a command, a folder comes from a person at this computer. With a tool it would come from a model, and an execution grant says which operation may run, not where a file may go. The command also works without an MCP client and adds no tool for clients to load.

## Fields

"Can be null" means the value may be unknown.

### Top level

| Field | Holds |
|---|---|
| `format` | `1`. See [versions](#versions) |
| `evaluation` | `eval-` and 32 hex digits, random. A second evaluation of the same run has another |
| `written_by` | `tool`, its `version`, and the time `at` (UTC, like all times here) |
| `can_measure` | What the tool can measure for this model family |
| `measured` | What this run really recorded |
| `datasets` | A list, because a training can use several folders |
| `datasets_complete` | Whether every folder the training read is listed. Can be null |
| `run` | The training |
| `checkpoints` | The checkpoints something in the file is about, not all there are |
| `findings`, `scores` | May be empty. Empty does not mean good: look at `measured` |

### `can_measure` and `measured`

Both list checks. `can_measure` has `check`, `available` (null: nobody has checked for this family) and `signals`, the finding names the check can give.

`measured` has `check`, `why` (can be null), `unknown_items` (`{dataset: [item]}`, the items a check says nothing about although it ran) and `state`:

| `state` | Meaning |
|---|---|
| `measured` | It ran. An item without a finding and not in `unknown_items` had nothing to report |
| `not_used` | The run did not use the feature, for example masks |
| `not_tied_to_run` | There is a record, but it may be another run's, so it is not used |
| `unknown` | Not recorded, not run or not readable |

| `check` | `signals` |
|---|---|
| `loss` | `excluded_by_trainer`, `loss_high_all_through`, `loss_high_early`, `loss_high_lately` |
| `caption_changes` | `caption_changed_in_run`: the trainer took over another caption. Read from the same log as `loss` |
| `captions` | `caption_missing`, `caption_empty`, `caption_not_utf8`, `caption_unusable` |
| `names` | `shared_name`: another file shares the picture's caption and mask |
| `trigger` | `trigger_missing` |
| `trigger_tokens` | `trigger_splits_badly` |
| `caption_review` | `caption_contradicts_picture`, only where a person confirmed it |
| `duplicates` | `identical_picture`, `near_duplicate` |
| `look` | `look_outlier` |
| `masks` | `no_mask` |
| `likeness` | None: it gives `scores`. It covers people only |

### `datasets`

| Field | Holds |
|---|---|
| `dataset` | `d1`, `d2`, … Other parts refer to it. Each has its own item numbers |
| `use` | `training` for the run's main folder. Others: `subject_2` to `subject_4`, `regularisation`, `edit_originals`, `edit_extras`, `slider_other_end` |
| `hashed_at` | When the files were hashed. The hashes prove the files of that moment only |
| `caption_extension` | `.txt` or `.caption`. Null for any other, and then the files cannot be checked again |
| `trained_on` | `these_files` only when a `curate-snapshot.json` dated before the training still matches every file and the file dates and logs show no change since. Otherwise `unknown` |
| `trained_on_why` | The reason in words |
| `curate` | Null without a `curate-snapshot.json`. See below |
| `items` | The pictures, each with its caption and mask |

An item has `item` (its number in this file, from 1), `curate_item` (its number in the snapshot, can be null), `changed_since_run_started` (can be null; `false` means nothing points to a change) and `files`. An item has exactly one `media` file and at most one `caption` and one `mask`. A file has `role` (`media`, `caption` or `mask`), `sha256` and `derived_from`, the hash of the original it was made from, null when not known.

`curate` has `state`, `snapshot` and `differences`:

| `state` | Meaning |
|---|---|
| `matches` | Every file is the one in the record. `snapshot` is the record's SHA-256, and items carry `curate_item` |
| `differs` | `differences` lists each file with its `problem` (`changed`, `missing`, `added`), `role` and `sha256`: the recorded hash, or today's for an added file. Everything else is as without a record |
| `not_covered` | The record lists clips or files in sub-folders, which Fizgig MCP does not read |
| `unreadable` | Damaged, or of a later format than 2 |

### `run` and `checkpoints`

`run` has `id` (the writing tool's own), `trainer` (`name`, `version`, `commit`, `changed_locally`), `family`, `state` (`running`, `paused`, `finished`, `stopped`, `failed`), `started_at`, `seed`, `epochs_done`, `epochs_planned`, `steps_done`, `steps_planned` and `settings`. Everything but `id` and the trainer's name can be null. `settings` are the ones the LoRA file itself records, not the form's. A null setting is not recorded, or is not a known public value.

A checkpoint has `checkpoint` (`c1`, …), `name` (for people, such as "epoch 20"), `sha256`, `epoch` and `step`. All but the first can be null. `name` is never the file's name, which often holds a person's name.

### `findings`

| Field | Holds |
|---|---|
| `id` | Stays the same inside this evaluation. Keep decisions under `evaluation` and `id` together |
| `about` | `scope` (`items` or `dataset`), `dataset`, `items`, and `compared_with`, for example the other copies of a duplicate |
| `signal` | A name from the table above |
| `meaning` | The finding in plain words |
| `strength` | The tool's own words and numbers. What they are compared with is in `compared_with`, where there is something |
| `evidence` | `count` and `unit`: how many epochs, samples or files it rests on |
| `against` | What speaks against it |
| `counterexamples` | How many other pictures have the same trait and still train well. Null when the loss was not measured |
| `proposal` | What a person could do |

| `proposal` | Meaning |
|---|---|
| `look_at` | Only look. A high loss alone never gives more than this |
| `change_caption` | Write or correct the caption |
| `leave_out` | Take it out of the next dataset. Given only for an exact copy |
| `add_mask` | Make a mask |
| `add_more_of` | Reserved. Fizgig MCP has nothing that supports it |
| `none` | Nothing to do, for example the copy to keep |

**A reader that does not know a `proposal` treats it as `look_at`.** One that does not know a `signal` shows `meaning` and says that it is unsupported.

### `scores`

One row is one measure of one `checkpoint`.

| Field | Holds |
|---|---|
| `measure`, `higher_is_better`, `unit` | `triggered_likeness`, `plain_likeness` (without the trigger word; lower is better) or `separation` |
| `value` | The mean. Null when a picture has no score, because the rest would describe other pictures than the next checkpoint's |
| `why` | Why there is no `value` |
| `pictures`, `without_score` | How many pictures it is about, and how many values are missing. A `separation` value takes two pictures |
| `spread` | `median`, `standard_deviation`, `min`, `max`. Can be null |
| `chosen_by_person` | `true` when only the pairs a person accepted are counted |
| `scorer` | `name` and `version`. `name` is null unless it is a scorer Fizgig is known to use. Fizgig records no version, so that is null. **Do not compare scores with different or unknown scorers** |
| `prompt_set` | A fixed prompt set by name and revision. Null for the person's own prompts |
| `render` | `previews`, `speed_addon` and `settings` |
| `samples` | Each test picture: `sha256`, `prompt` (`p1`, …; never its text), `seed`, `value`. For `separation` the value is null, because it belongs to a pair |

`previews` is `true` for a trainer's quick previews and for renders with a speed add-on (Turbo). Previews are left out when they were switched off for the run, because the pictures are then from other settings, and when two files of the same epoch exist, because they do not say which one made them. Previews can understate likeness and show bleed that full-quality renders do not. It is null when the record does not say how the pictures were rendered: treat that like a preview.

## Versions

`format` goes up when a reader of the old format would misunderstand the file. New optional fields, signals, checks and proposals do not change it, so a reader ignores fields it does not know. A reader refuses a later format before reading anything else, and says which format it found. There is no older format to migrate from yet.

## Stale evidence

Findings describe the files at `hashed_at`. Before showing them, compare hashes and sort the items into `matched`, `changed` (same picture, other caption or mask) and `not_matched`. A finding is stale as soon as one of its items is not `matched`. `fizgig-mcp evaluation check` does this.

## Examples

All made up, and run without Fizgig, a graphics card or pictures:

| File | Shows |
|---|---|
| [evaluation_fizgig.json](examples/evaluation_fizgig.json) | A Fizgig run with findings, a preview score and a score that is missing |
| [evaluation_ai_toolkit.py](examples/evaluation_ai_toolkit.py) and its [output](examples/evaluation_ai_toolkit.json) | An adapter for an invented AI Toolkit run folder. It is an example, not support for AI Toolkit: no real run was read |
| [evaluation_review.py](examples/evaluation_review.py) and its [output](examples/evaluation_review.json) | A reader: findings on its own items, accept, decline and undo, and the work for the next freeze |

A reader matches each item to one of its own by all three hashes first, and by the picture alone only for what is left. In the review example a decision is an entry in the reader's own list, and undo removes the newest one. The dataset is never touched. `look_at` never becomes work, and neither does a finding about a file that changed.

## Choices still open

These are easy to change until a reader exists:

- **`add_mask`** and the rule for unknown proposals are recent additions.
- **A checkpoint's `name`** is made from its epoch or step, not from its file name.
- **Item numbers** beside the hash, because two items can be the same picture byte for byte.
- **Checks** group the signals, so "not measured" can be said once for each group.
- **Prompt ids** are positions within one test. They cannot be matched between files, except through `prompt_set`.
- **`not_covered`** for snapshots of clips.
- **`trained_on`** trusts the file date of the record, because the record holds no time.

## Folders that Curate froze

Findings are offered for them like for any other folder. A plan of Fizgig MCP that would change a picture, caption or mask in a folder with a `curate-snapshot.json` carries a warning, because Curate then refuses the folder. It is not a lock.

## Limits of the Fizgig export

- `can_measure` and `measured` list only checks whose results the file can carry. Loss by epoch and training maps are not among them.
- Whether a model family offers the loss of each picture is read from the running Fizgig. MiniMax H3 offers it.
- Other folders the saved settings name are listed (`use`), but no check looks at them, so all their items are in `unknown_items`. `datasets_complete` is `false` when a folder is missing or unreadable, with sub-folders, and with Isolation, which also trains on pictures it composes. It is null when the settings do not say, or when the folder has detail crops, because no setting records whether they trained.
- The known public values are those of Fizgig 56dfb585. A model family, optimizer or scorer added later is written as `null` until this list grows.
- `derived_from` is always null. Fizgig's picture preparation links a result to its original by name only, and that was not checked against a real run.
- Scores of full-quality ComfyUI tests are not saved by Fizgig MCP, so they cannot be exported.
- A changed file that kept its old date cannot be seen.
