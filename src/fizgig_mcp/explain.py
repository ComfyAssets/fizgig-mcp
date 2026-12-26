"""Plain-language results: what a finding means and the cheapest next test. Pure text, no I/O.

Callers decide the kind and pass the numbers; thresholds arrive as facts from the module that owns
them, never as copies here. Wording rules (tests/test_explain.py checks them): short, no jargon,
no claim stronger than the evidence, and a next test that names a tool of this MCP or asks the
owner to look at what scores cannot judge (skin, hair, age).
"""

FULL_QUALITY_TEST = "full-quality test in ComfyUI (plan_full_quality_test)"
PREVIEW_ONLY = "Seen only in training previews, so not settled: "
CONFIRM_FIRST = f"Check this with a {FULL_QUALITY_TEST} before acting on it."

# kind: (what it means, the cheapest next test), filled with the caller's facts.
TEXT = {
    # Training previews (preview_quality.NOTES)
    "preview:turbo": (
        "These previews used a speed-up add-on (Turbo). They can make the person look less alike than they are and show a likeness leak that is not there at full quality.",
        f"Use previews only to pick which epochs to try, then run a {FULL_QUALITY_TEST}.",
    ),
    "preview:unknown": (
        "The saved settings do not say whether these previews used the speed-up add-on (Turbo), so their likeness and leaks may be misleading.",
        f"Pick a few epochs and run a {FULL_QUALITY_TEST}.",
    ),
    "preview:plain": (
        "These previews were set to render without the speed-up add-on (Turbo). They still repeat the same few prompts, so they say little about new scenes.",
        "Try new scenes with plan_trigger_test on the epoch you like.",
    ),
    "preview:off": (
        "Previews were switched off for this run, so any preview pictures come from other settings.",
        f"Ignore them and run a {FULL_QUALITY_TEST} on a few epochs.",
    ),
    # Training advisor: interpretation
    "finding:preview_rose_plain_higher": (
        "The person looked more alike as training went on, but in at least one test scene the picture without the trigger word matched them even more. The trigger word may not be in control.",
        "Compare both pictures of that scene with get_epoch_results, then run plan_trigger_test.",
    ),
    "finding:plain_higher": (
        "In at least one test scene the picture without the trigger word looked more like the person than the one with it. A cropped or extra face can also cause this.",
        "Look at both pictures of that scene with get_epoch_results before calling it a leak.",
    ),
    "finding:profile_vs_studio": (
        "The profile estimates what happens when parts of the LoRA are removed; the Studio comparison tried real settings. Trust the tried settings more. Neither says which caption caused a problem.",
        "Rank the tried settings with rank_variants.",
    ),
    "finding:no_cause": (
        "Nothing measured so far points to one cause in the training setup, so there is no reason to change it yet.",
        "Run plan_trigger_test on this checkpoint to see likeness, leaks and prompt following side by side.",
    ),
    # Training advisor: the one next check
    "check:stale_review": (
        "The pictures or records changed after someone judged them, so the old verdicts no longer count.",
        "Judge the current pictures again: comparison_grid or get_epoch_results shows them.",
    ),
    "check:disputed_review": (
        "Reviewers disagree or were unsure about some pictures, so those results cannot be used yet.",
        "Ask the owner to look at just those pictures and decide.",
    ),
    "check:flagged_pairs": (
        "Some pictures may show a cut-off face or a second person, which can throw the score off.",
        "Open both pictures of each flagged pair with get_epoch_results and leave out only the bad ones.",
    ),
    "check:unreviewed_rest": (
        "Part of the pictures has not been judged yet, and they could change the result.",
        "Judge only the remaining pictures, shown by comparison_grid or get_epoch_results.",
    ),
    "check:conflicting_scenes": (
        "The scores point in different directions from scene to scene, perhaps because of framing or the wrong face being measured.",
        "Look at the pictures with and without the trigger word using get_epoch_results or comparison_grid.",
    ),
    "check:raw_unreviewed": (
        "There are scores, but nobody has checked that the pictures behind them show the right person clearly.",
        "Look at the saved pictures with comparison_grid or get_epoch_results. This needs no new renders.",
    ),
    "check:gallery_offline": (
        "This was read from saved records only, so the reference photos may have changed since.",
        "Start Fizgig and run review_sample_prompts with advisor=true again.",
    ),
    "check:caption_files": (
        "Some training pictures have no usable caption file. That matters only if this run really read captions from those files.",
        "Check the training folder with inspect_dataset.",
    ),
    "check:caption_review_unverified": (
        "The caption verdicts you asked for do not match the current pictures and captions, so they were not used.",
        "Refresh the caption review, then run review_sample_prompts with caption_reviews=true again.",
    ),
    "check:caption_issue": (
        "A person confirmed the same caption mistake on more than one picture, so it is worth correcting before the next training.",
        "Preview the correction on a copy of the dataset with plan_caption_edit.",
    ),
    "check:references": (
        "Likeness needs three reference photos, and this run does not have exactly three selected.",
        "Pick three clear training photos in Fizgig's Samples gallery, then check them with training_baseline.",
    ),
    "check:trigger_coverage": (
        "Some captions do not contain the trigger word, which can weaken the link between the word and the person.",
        "Count the captions without it using inspect_dataset.",
    ),
    "check:prompts_missing": (
        "The run's record lacks its preview prompts or trigger word, so previews with and without the trigger cannot be told apart.",
        "Run plan_trigger_test, which makes its own pictures with and without the trigger word.",
    ),
    "check:no_matched_prompts": (
        "The previews with and without the trigger word show different scenes, so a score difference may come from the scene.",
        "Run plan_trigger_test, which uses the same scenes and seeds for both.",
    ),
    "check:carryover": (
        "The numbers improved, but that can happen while clothes or hair from the training photos creep into every picture.",
        "Compare the saved pictures with comparison_grid or get_epoch_results. This needs no new renders.",
    ),
    "check:no_trend": (
        "No two epochs have scored previews of the same prompt and seed, so progress during training cannot be read.",
        "Compare a few epochs on equal terms with compare_epochs.",
    ),
    "check:single_cell": (
        "The change over training may come from a single prompt or seed.",
        "Look at the scores per prompt and seed with review_sample_prompts, without advisor mode.",
    ),
    # Experiment summary
    "summary:mixed": (
        "Some reviewed tests went well and others did not, so this checkpoint is not a clear yes or no.",
        "Read the failed tests first, then repeat that situation with plan_trigger_test.",
    ),
    "summary:positive_on_reviewed_tests": (
        "Every reviewed test so far went well. That covers only the scenes and seeds that were tried.",
        'Try fresh scenes with plan_trigger_test and purpose="accept".',
    ),
    "summary:no_reviewed_gain": (
        "None of the reviewed tests showed an improvement on this checkpoint.",
        "Compare it with other epochs using compare_epochs.",
    ),
    "summary:insufficient_evidence": (
        "Not enough tests have been run and looked at to say whether this checkpoint is good.",
        "Look at any unresolved tests listed here first. If there are none, run plan_trigger_test.",
    ),
    "signal:profile": (
        "This estimates what each part of the LoRA does by removing it completely. Turning a part down halfway can behave differently.",
        "Get a testable suggestion from recommend_adjustments.",
    ),
    "signal:saved_profile": (
        "A saved profile exists, but it was not checked against the current report.",
        "With Fizgig running, check it with validate_profile.",
    ),
    "signal:training": (
        "This is how alike the training photos are to each other ({median:g} of 100 for a typical one). It is the yardstick for likeness, not a score of the LoRA.",
        "Compare the LoRA with it using plan_trigger_test.",
    ),
    "signal:previews": (
        "This is how much likeness changed over training in the previews with the trigger word. It does not show whether likeness leaks without the word.",
        "Check for leaks with plan_trigger_test.",
    ),
    "worked:royale": (
        "With the trigger word the pictures looked more like the person than without it, in the reviewed scenes only.",
        'Confirm on new scenes and seeds with plan_trigger_test and purpose="accept".',
    ),
    "worked:studio": (
        "This setting reduced the leak without the trigger word and kept likeness within the allowed loss, on every seed tried.",
        "Test it on a fresh scene with rank_variants and a follow_up budget.",
    ),
    "failed:royale_negative": (
        "Without the trigger word the pictures looked more like the person than with it, so likeness is leaking or the wrong face was measured.",
        "Try an earlier epoch with compare_epochs.",
    ),
    "failed:royale_tied": (
        "The trigger word made no measurable difference in these scenes.",
        "Try other epochs with compare_epochs.",
    ),
    "status:unreviewed": (
        "This test has scores, but nobody has looked at its pictures yet.",
        "Look at them with comparison_grid or get_epoch_results. This needs no new renders.",
    ),
    "status:review_required": (
        "Some pictures of this test need a look before its scores count.",
        "Open them with comparison_grid or get_epoch_results.",
    ),
    "status:inconclusive": (
        "The pictures were accepted, but some scores are missing, so there is no result.",
        "Check which scores are missing with get_epoch_results or score_experiment.",
    ),
    "status:excluded": (
        "A reviewer rejected every picture of this test, so it says nothing about the checkpoint.",
        "Test the checkpoint on other scenes with plan_trigger_test.",
    ),
    "status:incomplete": (
        "This test stopped before the end, so it is not used.",
        "See why it stopped with get_experiment before planning it again.",
    ),
    "status:unverified": (
        "The record of this test could not be verified, so it is not used.",
        "Look at the record with get_experiment.",
    ),
    "status:damaged": (
        "Saved pictures of this test are missing or damaged, so it is not used.",
        "Plan the epoch comparison again with compare_epochs.",
    ),
    "status:reference_mismatch": (
        "This test was scored against other reference photos than the ones used now, so its scores cannot be compared.",
        "Check the selected photos with training_baseline.",
    ),
    "status:confirmation_mismatch": (
        "This confirmation test no longer matches the test it was meant to confirm, so it is not used.",
        "Rank the original test again with rank_variants.",
    ),
    "status:diagnostic_only": (
        "This test only switched parts of the LoRA fully off to measure them. It did not try a usable setting.",
        "Try partial strengths with sweep_blocks.",
    ),
    "status:needs_second_seed": (
        "Only one usable seed supports this result, and a single seed can be luck.",
        "Repeat the setting on two seeds with sweep_blocks.",
    ),
    # Studio sweeps: evaluation.exclusion and experiment_summary.studio_tests give the reasons
    "sweep:improved": (
        "Without the trigger word the person showed through less ({bleed:+.1f} points), while likeness with it changed by {likeness:+.1f}. Points run to 100. This rests on scores, not on how the pictures look.",
        "Compare the pictures with comparison_grid, then use rank_variants with a follow_up budget for a fresh scene.",
    ),
    "sweep:no_net_gain": (
        "This setting reduced the leak ({bleed:+.1f} points) but cost at least as much likeness ({likeness:+.1f}), so nothing was gained overall.",
        "Try milder strengths with sweep_blocks.",
    ),
    "sweep:one_seed": (
        "The leak went down ({bleed:+.1f} points) and likeness changed by {likeness:+.1f}, but only one seed was tried, so it may be luck.",
        "Repeat this setting on two seeds with sweep_blocks.",
    ),
    "sweep:diagnostic": (
        "This version switches the chosen parts of the LoRA fully off. It shows what they do and is not meant as a setting to use.",
        "Try partial strengths with sweep_blocks.",
    ),
    "sweep:Unverified sweep": (
        "The test is unfinished, damaged or not scored on the three training photos, so its settings cannot be ranked.",
        "Read the warnings from score_experiment, then plan it again with sweep_blocks.",
    ),
    "sweep:Insufficient face evidence": (
        "A face could not be measured in at least one picture, so this setting has no fair score.",
        "Look at the pictures with comparison_grid. A clearer face or a second seed usually helps.",
    ),
    "sweep:Exceeded likeness loss limit": (
        "This setting made the person clearly less recognizable on at least one seed.",
        "Try milder strengths, closer to 1.0, with sweep_blocks.",
    ),
    "sweep:Bleed did not decrease on every seed": (
        "Without the trigger word the person still showed through as much as before on at least one seed.",
        "Get another suggestion from recommend_adjustments, or try an earlier epoch with compare_epochs.",
    ),
    "sweep:Separation did not improve on every seed": (
        "On at least one seed the setting cost as much likeness as it removed leak, so the trigger word gained no control.",
        "Try milder strengths with sweep_blocks.",
    ),
    "sweep:Below the planned minimum separation gain": (
        "The setting helped a little, but less than the minimum gain chosen for this test.",
        "Keep the original strengths, or get another suggestion from recommend_adjustments.",
    ),
    # rank_variants follow-up decisions
    "decision:preview": (
        "One setting did well enough to deserve a test on a fresh scene. Nothing has been rendered yet.",
        "Check the cost shown here, then start it once with run_experiment.",
    ),
    "decision:confirmed_on_holdout": (
        "The setting also held up on a fresh scene with new seeds. That is good support, still limited to the scenes tried.",
        "Ask the owner to look at skin, hair and age, then keep it with save_studio_setup.",
    ),
    "decision:keep_original": (
        "No setting beat the original on every seed, so the original strengths stay.",
        "Get another suggestion from recommend_adjustments, or compare epochs with compare_epochs.",
    ),
    "decision:ambiguous_tie": (
        "Two settings scored exactly the same, so the numbers cannot choose between them.",
        "Ask the owner to look at both in comparison_grid.",
    ),
    "decision:visual_review_required": (
        "The pictures have not all been judged yet, so no setting was chosen.",
        "Look at the pictures with comparison_grid and record your verdicts with score_experiment.",
    ),
    "decision:visual_exclusion": (
        "A reviewer rejected at least one picture, so the test is not complete enough to choose a setting.",
        "Repeat it with other seeds using sweep_blocks.",
    ),
    "decision:insufficient_seeds": (
        "Fewer than two seeds are usable, and one seed can be luck.",
        "Repeat the test on two seeds with sweep_blocks.",
    ),
    "decision:missing_measurements": (
        "Some faces could not be measured, so the settings cannot be compared fairly.",
        "See which pictures failed with comparison_grid, then repeat with sweep_blocks.",
    ),
    "decision:unverified_evidence": (
        "The saved test could not be verified, so no setting was chosen from it.",
        "Read the warnings from score_experiment.",
    ),
    "decision:incomplete_or_ambiguous": (
        "The test did not finish, so no setting was chosen from it.",
        "See what happened with get_experiment.",
    ),
    "decision:budget_exhausted": (
        "The time, render or storage budget you gave does not cover the next test. Nothing was planned.",
        "Call rank_variants again with a larger follow_up budget.",
    ),
    "decision:missing_controls": (
        "The test lacks details needed to repeat it on equal terms, such as its reference photos.",
        "Plan the comparison again with sweep_blocks.",
    ),
    "decision:confirmation_mismatch": (
        "The confirmation test does not match the test it was planned from, so it confirms nothing.",
        "Rank the original test again with rank_variants.",
    ),
    "decision:reserved_controls_already_used": (
        "The fresh scene kept for confirming was already used on this checkpoint, so it is no longer a fair check.",
        'Use plan_trigger_test with purpose="accept", which has its own fresh seeds.',
    ),
    "decision:trigger_mismatch": (
        "The trigger word does not appear where the test expects it, so a fair follow-up could not be planned.",
        "Check the trigger word with validate_profile, then plan again with sweep_blocks.",
    ),
    "decision:upstream_uncertain": (
        "Fizgig's answer was unclear while planning, so no follow-up was kept.",
        "Check what Fizgig is doing with get_training_status, then try rank_variants again.",
    ),
    "decision:preview_failed": (
        "The follow-up could not be planned.",
        "Check what Fizgig is doing with get_training_status, then try rank_variants again.",
    ),
    "decision:worker_busy": (
        "Fizgig is busy with something else, so the follow-up was not planned.",
        "Wait until get_training_status shows it is free, then try rank_variants again.",
    ),
    # Two checkpoints or runs
    "cross:comparable": (
        "Both tests used the same prompts, seeds and settings, so their numbers can be compared directly. Small differences can still be chance.",
        "Settle a close call with plan_trigger_test on both checkpoints.",
    ),
    "cross:inconclusive": (
        "The two tests differ in ways that affect the scores, so they cannot say which checkpoint is better.",
        "Test both checkpoints on equal terms with one plan_trigger_test.",
    ),
    "cross:refused": (
        "These two tests cannot be compared, for the reasons listed under refused.",
        "Test two different checkpoints together with one plan_trigger_test.",
    ),
    "compare:runs": (
        "This lists how two trainings differ. It cannot say which difference caused a better or worse result.",
        "If both were rendered on the same prompts and seeds, use compare_runs. If not, render both in one plan_full_quality_test first.",
    ),
    # compare_runs
    "runs:no_matched_pictures": (
        "The two LoRAs share no finished picture with the same prompt, seed and expected people, so their scores cannot be compared.",
        "Render both LoRAs in one plan_full_quality_test, with the same prompts and seeds, then use compare_runs again.",
    ),
    "runs:not_scored": (
        "Both LoRAs rendered the same prompts and seeds, but their scores are missing or were measured in different ways.",
        "Ask the owner to look at the matched pictures. For a full-quality test, give compare_runs both people's reference folders.",
    ),
    "runs:observed_difference": (
        "This is an observed difference on the same prompts and seeds. More than one thing differs or is unknown, or no change was recorded, so it does not show what caused the difference.",
        "Ask the owner to look at the matched pictures. To test one setting, train two runs that differ only in it and use compare_runs again.",
    ),
    "runs:one_recorded_difference": (
        "This is an observed difference on the same prompts and seeds, and only one training setting is recorded as different. One run per side can still differ by chance.",
        "Ask the owner to look at the matched pictures, then repeat both runs with another training seed and use compare_runs again.",
    ),
    # LoRA Royale epoch comparison
    "royale:unscored": (
        "This epoch has no complete score: the test is unfinished or a face could not be measured.",
        "Look at the pictures with get_epoch_results and preview_batch.",
    ),
    "royale:not_separated": (
        "This epoch looks at least as much like the person without the trigger word ({plain:.0f}) as with it ({triggered:.0f} of 100), so likeness may be leaking.",
        "Check the faces with get_epoch_results and preview_batch, then try earlier epochs with compare_epochs.",
    ),
    "royale:separated": (
        "This epoch looks more like the person with the trigger word ({triggered:.0f} of 100) than without it ({plain:.0f}). A high second number is still a leak.",
        "Check the pictures with get_epoch_results and preview_batch, then test two favourites with plan_finalists.",
    ),
    "royale:separated_on_new_scenes": (
        "On the scenes kept for confirming, this epoch looks more like the person with the trigger word ({triggered:.0f} of 100) than without it ({plain:.0f}).",
        'Check the pictures with get_epoch_results, then run plan_trigger_test with purpose="accept" on your pick.',
    ),
    # plan_trigger_test
    "trigger:accepted": (
        "This checkpoint passed every rule on fresh seeds: likeness, no leak without the trigger word, and following the prompt. It covers only the scenes tried.",
        "Ask the owner to look at skin, hair and age, which the scores cannot judge.",
    ),
    "trigger:pass": (
        "This version passed the rules checked at this stage, on these scenes and seeds only.",
        'Repeat on fresh seeds with plan_trigger_test and purpose="accept".',
    ),
    "trigger:fail": (
        "This version broke at least one rule. The lines under gate_explanations say which.",
        "Follow the failed rule's next test, or compare another epoch with plan_trigger_test.",
    ),
    "trigger:inconclusive": (
        "No rule was broken, but some are still open, so this is neither a pass nor a fail.",
        "Close the open rules listed under gate_explanations, then read score_experiment again.",
    ),
    "trigger:unfinished": (
        "Some planned pictures are missing, so this version cannot pass yet.",
        "Check with get_experiment whether the test is still running. If it stopped, plan it again with plan_trigger_test.",
    ),
    "plain_lift:fail": (
        "The LoRA pushes this person into pictures made without the trigger word (scene: {scene}). That is a likeness leak.",
        "Ask recommend_adjustments which parts to turn down, or try an earlier epoch with plan_trigger_test.",
    ),
    "separation:fail": (
        "Pictures with and without the trigger word look too similar in likeness (scene: {scene}), so the word has too little control.",
        "Compare another epoch with plan_trigger_test.",
    ),
    "likeness:fail": (
        "On at least one seed the person looks less alike than about three quarters of their own training photos do.",
        "Compare a later epoch with plan_trigger_test.",
    ),
    "prompt_following:fail": (
        "The LoRA often ignored the clothes, hair, light or style asked for, a sign that it memorized its training photos.",
        "Try an earlier epoch with plan_trigger_test.",
    ),
    "gate:inconclusive": (
        "The result for this rule is too close to the limit, or rests on too few usable pictures.",
        "Repeat with three seeds using plan_trigger_test.",
    ),
    "gate:unavailable": (
        "This rule could not be checked because a face score or the reference range is missing.",
        "Check the reference photos with training_baseline and the pictures with comparison_grid.",
    ),
    "gate:not_tested": (
        "This rule was not tested because its scene was left out.",
        "Run plan_trigger_test with its default scenes.",
    ),
    "gate:not_judged": (
        "Nobody has said yet whether the pictures follow their prompts. Scores cannot judge that.",
        "Ask the owner to look at the pictures and answer the feedback page, then read score_experiment again.",
    ),
    "warning:same_layout": (
        "Pictures from different seeds look more alike in layout than they should. The LoRA may be repeating its training photos.",
        "Look at them with comparison_grid, and compare an earlier epoch with plan_trigger_test.",
    ),
    "warning:worse_than_earlier": (
        "The later epoch drifts further from the base model's normal look in every matching picture, a possible sign of too much training.",
        "Compare both epochs side by side with comparison_grid.",
    ),
    "choice:none": (
        "The test cannot name a preferred epoch.",
        "See each checkpoint's gate_explanations in score_experiment, then test another epoch with plan_trigger_test.",
    ),
    "choice:provisional": (
        "This is the current favourite of the two, but the choice is not settled: rules are open or the two are too close.",
        "Close the open rules in score_experiment before accepting it.",
    ),
    "choice:settled": (
        "This checkpoint passed its rules and was chosen over the other one tested. Other epochs were not part of this.",
        'Confirm it on fresh seeds with plan_trigger_test and purpose="accept".',
    ),
    "group:report": (
        "The scores read only one face, so they say nothing about the other people in a group picture.",
        "Ask the owner to look at how many faces resemble the person.",
    ),
    # Block advice and its confirming test
    "cut_bleed:supported": (
        "The profile suggests that turning these parts of the LoRA off reduces the leak and keeps likeness. That is an estimate, not a test.",
        "Confirm it with plan_trigger_test, using the hypothesis given here if there is one.",
    ),
    "cut_bleed:uncertain": (
        "The profile is unclear about whether these parts cause the leak.",
        "Test it with plan_trigger_test if a hypothesis is given here. Otherwise check the profile with validate_profile.",
    ),
    "cut_bleed:contradicted": (
        "Turning these parts off would cost more likeness than it removes leak, so this suggestion is not worth following.",
        "Look for another suggestion in recommend_adjustments, or compare epochs with compare_epochs.",
    ),
    "no_visible_effect:supported": (
        "These parts of the LoRA seem to do almost nothing visible, so changing them will not help.",
        "Look at the other parts with analyze_profile.",
    ),
    "no_visible_effect:uncertain": (
        "It is unclear whether these parts matter: the picture changes without them, or likeness was not measured.",
        "Leave them alone, or compare with and without them using compare_blocks.",
    ),
    "no_visible_effect:contradicted": (
        "These parts look idle on their own, but likeness drops without them, so they should stay.",
        "Look for another suggestion in recommend_adjustments.",
    ),
    "hypothesis:confirmed": (
        "In this test the change reduced the leak and kept likeness on every seed. It covers this checkpoint and these scenes only.",
        "Ask the owner to look at skin, hair and age in comparison_grid.",
    ),
    "hypothesis:refuted": (
        "The change did not reduce the leak, or it cost more likeness than it was worth.",
        "Keep the original strengths and compare another epoch with plan_trigger_test.",
    ),
    "hypothesis:inconclusive": (
        "The seeds disagree, or there was too little leak to measure a difference.",
        "Repeat with three seeds using plan_trigger_test.",
    ),
    # score_two_subjects (two_subject.findings)
    "two:likeness_low": (
        "{subject} does not look like themselves yet: {scores}, where {borderline:g} is borderline and {match:g} counts as the same person.{ceiling}",
        "Score other epochs with score_two_subjects, and check that the reference folder shows only this person.",
    ),
    "two:likeness_borderline": (
        "{subject} is only roughly recognizable: {scores}, just under the {match:g} that counts as the same person.{ceiling}",
        "Score a few other epochs on the same prompts and seeds with score_two_subjects.",
    ),
    "two:likeness_match": (
        "{subject} is recognizable: {scores}, where {match:g} and up counts as the same person.{ceiling} Higher is a stronger likeness.",
        "Score a neighbouring epoch on the same prompts and seeds with score_two_subjects to see if it scores higher.",
    ),
    "two:likeness_at_ceiling": (
        "{subject} looks as alike as their own training photos do: {scores}.{ceiling} More training is unlikely to raise this score.",
        "Ask the owner to look at skin, hair and age, which this score cannot judge.",
    ),
    "two:likeness_unmeasured": (
        "No face in these pictures could be matched to {subject}, so their likeness is unknown.",
        "Score pictures where both faces are large and clear with score_two_subjects.",
    ),
    "two:swap": (
        "In {count} picture(s) the face meant for one person looks more like the other, so the two may have traded places.",
        "Ask the owner to look at the flagged pictures, then score another epoch with score_two_subjects.",
    ),
    "two:blend": (
        "In {count} picture(s) one face matches both people, so their features may be mixing.",
        "Ask the owner to look at the flagged pictures, then score another epoch with score_two_subjects.",
    ),
    "two:missing_faces": (
        "In {count} picture(s) fewer than two faces were found, for example because of a profile view or touching heads. Those count for less.",
        "Ask the owner to look at them, or score more pictures with score_two_subjects.",
    ),
    "two:faces_distinct": (
        "Where two faces were found, no trading or mixing of the two people was detected.",
        "Try harder scenes, such as {scenes}, and score them with score_two_subjects.",
    ),
    "two:wrong_person": (
        "In {count} picture(s) meant to show one person alone, a face looks more like the other person.",
        "Ask the owner to look at the flagged pictures, and check that each prompt names only the person its role expects.",
    ),
    "two:bleed": (
        "Without any trigger word a face still matches {subject}: up to {scores}, where {match:g} counts as the same person. Their likeness is leaking into ordinary pictures.",
        "Score an earlier epoch on the same prompts and seeds with score_two_subjects.",
    ),
    "two:bleed_traces": (
        "Without any trigger word a face resembles {subject} a little: up to {scores}. That is above the {limit:g} aimed for, but below the {match:g} that counts as the same person.",
        "Score more pictures without trigger words using score_two_subjects.",
    ),
    "two:no_bleed": (
        "Without any trigger word no face resembles {subject}: at most {scores}, within the {limit:g} aimed for in these pictures.",
        "Check likeness next: score pictures with both trigger words using score_two_subjects.",
    ),
    "two:bleed_unmeasured": (
        "No face was found in the pictures without trigger words, so a likeness leak can be neither seen nor ruled out.",
        "Score pictures that clearly show ordinary people with score_two_subjects.",
    ),
    # review_dataset: one trait of one picture
    "review:caption_contradicts_picture": (
        "A person confirmed that this caption says something the picture does not show.",
        "Correct the caption with plan_caption_edit after looking at the picture.",
    ),
    "review:caption_missing": (
        "This picture has no caption file. Fizgig leaves such pictures out of a normal training.",
        "Write a caption with plan_caption_edit, or let plan_recaption suggest one.",
    ),
    "review:caption_empty": (
        "The caption file is empty, so the picture trains without any words.",
        "Write a caption with plan_caption_edit, or let plan_recaption suggest one.",
    ),
    "review:caption_not_utf8": (
        "The caption is saved in another text format than usual, so some letters may be read wrongly.",
        "Ask the owner to look at the caption in Fizgig, then save it again with plan_caption_edit.",
    ),
    "review:caption_unusable": (
        "The caption file is a link, too large or cannot be opened, so it is unclear what was trained.",
        "Fix the file by hand, then check the folder with inspect_dataset.",
    ),
    "review:shared_name": (
        "Another file has the same name with a different ending, so both share one caption and one mask.",
        "Rename one of them by hand, then check the folder with inspect_dataset.",
    ),
    "review:trigger_missing": (
        "The caption does not contain the trigger word, so this picture does not teach the word.",
        "Add the word with plan_caption_edit, unless it was left out on purpose.",
    ),
    "review:identical_picture": (
        "The same picture is in the folder more than once, so it counts more than the others.",
        "Ask the owner to look at the copies, then take the extra one out with plan_picture_removal.",
    ),
    "review:near_duplicate": (
        "This picture looks almost the same as another one in the folder, so that view counts more than others.",
        "Ask the owner to look at them side by side and decide whether both are worth keeping.",
    ),
    "review:look_outlier": (
        "The Look Filter finds this face less like the chosen reference faces than the rest.",
        "Ask the owner to look at the picture and check that it is the right person, sharp and clearly visible.",
    ),
    "review:excluded_by_trainer": (
        "The training gave up on this picture after two new captions did not help. That does not make the picture bad.",
        "Ask the owner to look at the picture and its caption together.",
    ),
    "review:loss_high_all_through": (
        "This picture stayed hard to learn for several epochs. That alone is no reason to remove it.",
        "Ask the owner to look at the picture and its caption together.",
    ),
    "review:loss_high_early": (
        "This picture looked much harder than the others, but it is too early to tell whether that lasts.",
        "Read it again in a few epochs with get_training_signals.",
    ),
    "review:loss_high_lately": (
        "This picture was hard in the latest epoch only, which often passes.",
        "Read it again in a few epochs with get_training_signals.",
    ),
    "review:caption_changed_in_run": (
        "The caption was replaced while the run was going, so earlier epochs learned from another text.",
        "Ask the owner to look at the picture and its present caption together.",
    ),
    "review:no_mask": (
        "Other pictures are trained with a mask and this one is not, so its background is learned too.",
        "Preview the missing masks with plan_masks.",
    ),
    "review:trigger_splits_badly": (
        "The text part of the model reads the trigger word in a way that can weaken it or mix it with a known word.",
        "Compare other words with check_trigger_tokens before the next training.",
    ),
    # get_stopping_advice: what was seen, then the advice
    "training:loss_not_finite": (
        "The loss was not a number in some epochs, which usually means that the training broke.",
        "Read the log events with get_training_signals and test the last epoch before it with compare_epochs.",
    ),
    "training:loss_not_finite_now": (
        "The loss is not a number in the epoch that is running now. The training may be breaking.",
        "Read it again when the epoch ends with get_stopping_advice.",
    ),
    "training:loss_diverging": (
        "The loss is far above its lowest point for several epochs in a row, so the training may be getting worse.",
        "Test an epoch from before the rise against a late one with compare_epochs.",
    ),
    "training:loss_spike": (
        "The loss jumped in the latest epoch only. That often passes by itself.",
        "Read it again after the next epoch with get_stopping_advice.",
    ),
    "training:loss_falling": (
        "The loss is still going down by more than it normally moves.",
        "Read it again in a few epochs with get_stopping_advice.",
    ),
    "training:loss_flat": (
        "The loss no longer moves by more than its normal ups and downs. The pictures can still be improving.",
        "Compare a few epochs on equal terms with compare_epochs.",
    ),
    "training:loss_rising": (
        "The loss is going up by more than it normally moves.",
        "Compare a few epochs on equal terms with compare_epochs.",
    ),
    "training:trainer_plateau": (
        "Fizgig's own watch reported that no picture is improving any more.",
        "Compare a few epochs on equal terms with compare_epochs.",
    ),
    "training:previews_declining": (
        "The person looks less alike in the latest training previews than in earlier ones. Previews can mislead.",
        f"Check an earlier and a late epoch with a {FULL_QUALITY_TEST}.",
    ),
    "training:comparison_declining": (
        "In a saved comparison the trigger word works less well in the latest epoch than in an earlier one.",
        "Look at the pictures of both epochs with get_epoch_results.",
    ),
    "training:scores_conflict": (
        "The likeness scores point in different directions, so they do not settle anything yet.",
        "Look at the pictures of both epochs with get_epoch_results, and trust the pictures over the scores.",
    ),
    "training:budget_reached": (
        "The training reached the limit you set for epochs or hours.",
        "Compare the saved epochs with compare_epochs before training any longer.",
    ),
    "training:dataset_changed": (
        "Pictures or captions changed while the run was going, so early and late epochs learned from different data.",
        "See which files changed with review_dataset.",
    ),
    "advice:continue": (
        "The training still makes progress and nothing measured speaks for stopping it now.",
        "Ask again in a few epochs with get_stopping_advice.",
    ),
    "advice:evaluate": (
        "The numbers alone cannot decide this. Look at real pictures from a few epochs first.",
        f"Compare a few epochs with compare_epochs, or run a {FULL_QUALITY_TEST}.",
    ),
    "advice:pause": (
        "Something looks wrong enough to look before spending more time. A pause keeps the choice open.",
        "If you agree, pause the run in Fizgig yourself, then test saved epochs with compare_epochs.",
    ),
    "advice:stop": (
        "More epochs are unlikely to be worth their time, or your limit is reached. Saved epochs stay usable.",
        "If you agree, stop the run in Fizgig yourself, then pick an epoch with compare_epochs.",
    ),
    "advice:insufficient_evidence": (
        "Too little was recorded to say anything about this run. That is not a good sign or a bad one.",
        "Check what the run records with get_training_signals.",
    ),
}


# Next tests for score_two_subjects findings whose usual next test the same pictures already cover.
ALREADY_TESTED = {
    "scenes": "Harder scenes were already tested here, a hug and a side view among them. Ask the owner to look at those pictures.",
    "likeness": "Likeness with both trigger words was already scored here: read its findings next, and ask the owner to look at the pictures.",
    "epochs": "Other epochs of this LoRA were already scored here: compare them on the same prompts and seeds before rendering more.",
    "flagged": "Ask the owner to look at the flagged pictures. Other epochs of this LoRA were already scored here: compare how many of theirs are flagged.",
}


def explain(kind, *, conclusive=True, **facts):
    """{"meaning", "next_test"} for one finding. An unknown kind or missing fact is a KeyError.

    conclusive=False: the finding rests on training previews, so it is marked as unsettled and
    the next test is always the full-quality one."""
    meaning, next_test = (text.format(**facts) for text in TEXT[kind])
    if not conclusive:
        return dict(meaning=PREVIEW_ONLY + meaning, next_test=CONFIRM_FIRST)
    return dict(meaning=meaning, next_test=next_test)
