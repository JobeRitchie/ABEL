"""ABEL version history, shown in the Info → Version History tab.

Keep newest first. When you bump ``abel.__version__`` for a release, add an
entry here and update ``VERSION_DATE`` to that release's date.
"""

from __future__ import annotations

# Date of the current ``abel.__version__`` release.
VERSION_DATE = "December 25, 2026"

# (version, date, [bullet lines]), newest first.
CHANGELOG: list[tuple[str, str, list[str]]] = [
    ("0.41.0", "December 25, 2026", [
        "New: Behavior Analytics shows Distance Traveled and Time in ROI from pose alone. No feature extraction, model or scored behavior is needed. Import videos and pose, then press Refresh Analytics.",
        "When no behavior is scored yet, Distance Traveled and the ROI rows are ticked in the behavior filter for you. A project with no behaviors defined now loads too. Before, it stopped at 'No behaviors defined'.",
        "New: ROI size in millimeters. Each zone on the ROI tab has width (mm) and height (mm) boxes. The drawn shape sets where the zone sits. Its size is then set for each session from that session's own pixel scale, so the zone covers the same area when the camera distance differs.",
        "For a circle the width is the diameter. A height of 0 keeps the drawn proportions. A session with no pixel scale keeps its drawn pixel size, and the ROI tab says how many sessions have none.",
        "Millimeter sizes apply everywhere a zone is used: feature extraction, the ROI keypoint mask, clip metrics and Analytics. In a project that uses them, changing a session's pixel scale rebuilds its ROI features.",
        "New: behavior presets for more assays. There are now 12: Standard Rodent, Open Field, Elevated Plus Maze, Fear Conditioning, Novelty Suppressed Feeding, Novel Object Recognition, Three-Chamber Social, Social Interaction, Predator Odor (TMT), Home Cage, Paw Nociception, and Scruff, Pinch and Splash.",
        "Changed: the Elevated Plus Maze preset adds Protected Stretch Attend and Freeze. Fear Conditioning adds Shocked. Novelty Suppressed Feeding adds Sniff and Freeze.",
        "New: the Relationships panel can leave chosen behaviors out of the transition, motif and HMM analyses. The choice is saved with the project. A behavior added later is included by default.",
        "Fixed: the distance and ROI cache did not refresh when a session's pixel scale changed, so Distance Traveled could keep the old scale. It rebuilds once after this update.",
    ]),
    ("0.40.0", "December 18, 2026", [
        "New: Check Selected and Uncheck Selected buttons above the session list in Behavior Analytics. Highlight rows with Ctrl+click or Shift+click, then check or uncheck them all at once.",
        "Changed: the Auto-Group by Session Type and Assign Factor to Selected buttons moved down to the row with the move up and move down buttons.",
        "Changed: new ABEL logo. The mouse in the center is a new silhouette that faces right. The app icon, the taskbar icon and the website logo all use it.",
    ]),
    ("0.39.0", "December 9, 2026", [
        "New: labeled videos from multi-animal sessions show every animal. Each animal's keypoints are drawn in its identity color with its name above it. Before, only the first animal's keypoints were drawn.",
        "New: the overlay lists each animal's own behaviors. Basic mode shows one colored line per animal. Advanced mode shows one duration panel per animal, side by side.",
        "Each animal's behaviors come from its own trace, cleaned with the Temporal Review settings, or from reviewed clips of that animal. Bouts that only exist for the whole session are listed under 'Either'.",
        "Identity-swap corrections are applied before drawing, so each animal matches its features and traces.",
        "Fixed: labeled video export now smooths pose at each video's own frame rate, like the rest of the app, instead of treating every video as 30 fps.",
    ]),
    ("0.38.0", "December 4, 2026", [
        'Changed: pose smoothing is now set in seconds, not frames. Each video uses the number of frames that covers the same time at its own frame rate. Before, a 5-frame window was 0.17 s at 30 fps but 0.83 s at 6 fps, which shortened path length and lowered distance and speed in low frame rate videos.',
        'Changed: the gap interpolation limit and the absence limit are also held in seconds and converted at each video\'s frame rate.',
        'Old projects convert on load. A 30 fps project gives the same results as before and keeps its feature caches. A project with videos at other frame rates rebuilds its pose and context features once, and its distance and speed values change.',
        'The ABELposition.csv export for TRACY, Direct Use, the smoothing preview and the feature demo all use the same per-video conversion.',
        'The Smoothing window box on the Pose & Features tab is now in seconds. Suggested settings, the preview labels and the methods write-up report seconds too.',
    ]),
    ("0.37.0", "December 1, 2026", [
        'New: Group by row in HMM Analysis. For each factor choose combine, split, or one level. Changing it regroups the finished fit at once. The HMM is not run again and the fit is no longer marked stale when groups change.',
        'New: Correction setting for the HMM group tests. Choose Holm (default), FDR, or none. It applies across every pair of groups and every state. View HMM Stats lists corrected and raw p-values.',
        'New: Group test on latency to enter each state, with significance stars on the latency view. Subjects that never entered a state are left out of that test.',
        'Changed: HMM occupancy stars now use Holm-corrected p-values. Set Correction to None to see the earlier raw values.',
        'Fixed bout cleanup of a multi-behavior trace using one setting for every behavior. Each behavior now uses its own saved onset threshold, minimum bout and merge gap.',
        'Faster dense inference. Sessions are scored on several workers for XGBoost and GPU models too.',
        'Stop in Active Learning extraction now cancels queued sessions and stops running ones at their next check. Long video work runs in worker processes, as in the Features tab.',
        'New factors and fresh projects start with every factor combined in Analytics. The summary label no longer squeezes small-multiples panels.',
    ]),
    ("0.36.1", "November 24, 2026", [
        'Fixed feature extraction failing with "All arrays must be of the same length" when a pose file had less than one second of tracking. One very short session stopped the whole run. This is a different cause from the 0.36.0 fix.',
        'New: Pose Files Too Short warning. After feature extraction, a window lists every session whose pose file is shorter than one second or one segment window, with the file name and frame count. Show Details gives the full paths.',
        'Fixed probability smoothing in Temporal Refinement returning the wrong length for a trace shorter than the smoothing window.',
    ]),
    ("0.36.0", "November 24, 2026", [
        'Changed: ResNet-18 is now the default Video Appearance Embedding for new projects. In testing it matched or beat R3D-18 at about 10x the speed. A project that already built R3D features stays on R3D unless you change it.',
        'Fixed feature extraction failing with "All arrays must be of the same length". It happened without GPU optical flow when a video had fewer frames than its pose file, and on every session when the optical flow stride was set to 1.',
        'The feature extraction log now says when a video is shorter than its pose file and how many frames get no video features.',
        'Faster retraining after review. A reviewed clip that matches an extracted window reuses its video embedding, and the rest are read by jumping between clips. The video is no longer decoded from start to end.',
        'Fixed Human Labels counts in the Validation tab. Each reviewed clip was counted twice, and a relabeled clip was still counted under its old behavior. Each clip now counts once, under its newest label.',
    ]),
    ("0.35.0", "November 19, 2026", [
        'New: Video Appearance Embedding in Pose Features. Pick R3D-18 or ResNet-18. ResNet-18 is about 14x faster on GPU and keeps posture and appearance, but does not see motion. Models remember the network they were trained on.',
        "New: Per-subject event times in Session Sections. Read each subject's section start and end frames from an .xlsx or .csv file. Includes help and a Save Template button.",
        'New: Bouts per Minute in Session Sections, with Prism and summary export sheets.',
        'New: Show data points checkbox on every Analytics page with mean bars.',
        'New: Copy Current ROI to Selected Subjects, with a filter box and a Tick Without ROI button.',
        'New: Validation Behavior Grid rows and columns can be set from 1 to 10. Probability bands rows show their average confidence.',
        'New: Review playback speeds 3x, 4x and 5x, and many new Glossary entries.',
        'Fixed relabeling in Review. The old and new label both stayed, so the clip trained as ambiguous and was dropped. Relabels now replace your earlier label, and old double labels resolve to the newest one. Retrain to pick this up.',
        'Fixed Review playback running about 30% slow on Windows.',
        "Fixed Unified UMAP failing when one behavior's model had failed. It now builds from the remaining behaviors.",
        'Fixed Motifs and HMM group views going blank when Graphs filtered a factor to one level.',
        'Fixed the Active Learning preview not rescaling when the panel is resized.',
        'Changed: the slow-drive warning shows only for network drives, once per drive.',
        'Changed: Ctrl+A and Ctrl+R no longer accept or reject clips in Review. Ctrl+A selects all again.',
    ]),
    ("0.34.0", "November 12, 2026", [
        "New: Manual Corrections in Analytics. If you hand-scored a behavior, "
        "you can replace ABEL's whole-session latency, bout count, total "
        "duration or mean bout duration for one session and one behavior. "
        "Each correction keeps the ABEL value it replaced, corrected cells "
        "are shown in bold, exports name the corrected columns, and the Home "
        "and Validation tabs flag a project that holds corrections.",
        "New: Pause and Resume for feature extraction and for training and "
        "scoring runs. A paused job waits at its next stop point and frees "
        "the GPU. Stop still works while paused, and ETAs leave the paused "
        "time out.",
        "New Auto Hunter presets for single-animal projects: Immobility, "
        "Locomotion and Grooming. Each was built from features that pointed "
        "the same way across many projects and was tested on projects it "
        "was not built from.",
        "This release follows a full audit of the numbers ABEL reports. The "
        "fixes below change some values. Refresh Analytics and export again "
        "if you used an affected view.",
        "Fixed two-way statistics with a repeated factor. When the first "
        "factor was the repeated one, the multiple comparisons were run on "
        "the other factor's levels. The ANOVA table itself was correct.",
        "Fixed time-binned Mean Bout Duration. A bout that crossed a bin "
        "edge was counted as two shorter bouts. Each bout now counts once, "
        "at its full length, in the bin it starts in. Bins with no bout are "
        "blank, and the wide export ends in an overall mean in place of a "
        "sum of bin means.",
        "Fixed Session Sections and ethogram durations. Every bout was one "
        "frame short compared with the Summary tab, and one-frame bouts "
        "were missing from the ethogram Excel export.",
        "The ethogram CSV and Excel exports now follow the Data Range and "
        "the bout filter, like the ethogram on screen.",
        "Fixed analysis prechop. A behavior seen only before the test "
        "started kept its whole-video counts. It is now zero. The latency "
        "given to an animal that never did a behavior was too long by the "
        "prechop, and so was the time base of a pre-behavior rate.",
        "Distance Traveled now follows the Data Range in bar and box graphs "
        "and in statistics. It used to show the whole session there.",
        "Fixed velocity during bouts. Smoothing pulled the first and last "
        "frames of every bout toward zero, so mean velocity read about 11% "
        "low for 12-frame bouts and 4% low for 30-frame bouts. A frame with "
        "no tracking no longer blanks the whole session or group mean. The "
        "absolute-time profile band now follows the Error Bars setting.",
        "The Home tab's Model Performance now shows held-out validation "
        "scores, as a median across the behavior models, with the weakest "
        "model beside it. It used to show how well the last trained model "
        "fit its own training labels, which read far too high.",
        "Density and difference maps no longer include subjects unticked in "
        "the Summary tab.",
        "Projects that mix frame rates: Summary times, bout cleanup "
        "(minimum bout, merge gap and smoothing) in Analytics, Temporal "
        "Review and exports, HMM state frame exports and Clip Mining speeds "
        "now use each session's own frame rate.",
        "Distance Traveled and the Clip Mining metrics say px when a "
        "session has no pixel calibration. They used to say cm or mm.",
        "The behaviogram and the behavior presence document keep a "
        "subject's separate sessions apart. They used to merge them onto "
        "one timeline.",
        "The motif (n-gram) group test can no longer return a p-value of "
        "exactly zero, and with three or more groups its overall p-value is "
        "corrected for the number of group pairs.",
        "When a video's frame rate was not read at import, Analytics uses "
        "the project's Source FPS. It used to assume 30.",
        "Analytics, Temporal Review and exports share one set of default "
        "bout settings for a project that has never saved its own.",
        "Multi-animal projects: an animal that enters late keeps its "
        "oscillation features. Re-extract features to pick this up.",
        "The label for a duration scaled by pre-behavior time now shows its "
        "unit (s / min).",
    ]),
    ("0.33.1", "November 11, 2026", [
        "Fixed Temporal Refinement failing on every run. It stopped with an "
        "error right after listing the sessions and behavior models, before "
        "scoring any frames. This started in 0.32.0.",
        "Projects that mix frame rates: the Relationships tab (transitions, "
        "motifs and the HMM) now converts each session's bouts with that "
        "session's own frame rate.",
        "Projects that mix frame rates: ROI stats inside a Data Range now use "
        "each session's own frame rate, matching the whole-session ROI stats.",
        "Projects that mix frame rates: Temporal Refinement smooths every "
        "session over the same length of time, and reviewed clips added to "
        "training get the same feature scaling as extracted segments.",
        "The GPU density search used when scoring clips now works in smaller "
        "pieces, so it no longer runs out of GPU memory on projects with "
        "many features.",
        "The Trace Fear Extinction session-section preset has used a 180 "
        "second baseline since 0.32.0 (it was 120 seconds before).",
    ]),
    ("0.33.0", "November 11, 2026", [
        "Feature extraction is faster on long videos. Video features now run "
        "in worker processes when a run has a lot of video to get through, "
        "and R3D sends clips to the GPU while the video is still decoding. "
        "Four 66 minute sessions went from 376 s to 249 s in testing. The "
        "extracted features are identical to before.",
        "R3D uses far less memory. A 66 minute session peaked near 9 GB of "
        "clips before and now stays under 1 GB.",
        "Scoring after training is faster. The segment feature table is no "
        "longer rewritten for every behavior, which saved about 36 s per "
        "behavior on a large project. Scores are still saved with each model.",
        "The density part of the uncertainty score runs on the GPU when one "
        "is available, about twice as fast. Scores match the old ones to "
        "seven digits, so windows with near equal scores can swap places in "
        "the review queue.",
        "A Features run that has nothing new to extract no longer rewrites "
        "the merged pose and context files. This also keeps the cached "
        "features of reviewed clips valid, so the next retrain does not "
        "recompute them.",
        "Clip Mining can search every extracted feature by its readable "
        "label or its column name, so features from a newly added keypoint "
        "show up as soon as Feature Extraction has written them.",
    ]),
    ("0.32.0", "November 10, 2026", [
        "Projects can now mix videos recorded at different frame rates. Set "
        "Source FPS to the rate most videos share. Every other session keeps "
        "the same window, stride and bout cleanup lengths in seconds, and its "
        "velocities use its own frame rate, so one trained model reads all "
        "of them the same way. Projects whose videos share one frame rate "
        "are unchanged.",
        "In a mixed frame rate project, the sessions at a different rate get "
        "new segment ids on the next feature extraction, so labels already "
        "made on those sessions do not carry over.",
        "Auto-detect on Pose & Features picks the most common frame rate "
        "instead of the average, and says when the videos are mixed. The "
        "extraction log lists the frame rates it found.",
        "Analytics converts frames to seconds with each session's own frame "
        "rate in the summary table, ROI stats, distance, velocity, ethogram, "
        "time bins and bout rasters. Motifs, HMM states, peri-event plots, "
        "the social panel and merged projects still use one frame rate.",
        "Still frame based in a mixed project: pose smoothing, video context "
        "features and probability smoothing. Resampling videos to one frame "
        "rate before pose estimation remains the safest route.",
        "The Relationships panel can run its transition, motif and HMM "
        "analyses on one level of a factor, such as only the Conditioning "
        "sessions.",
        "ROI occupancy rows now follow the Data Range. Time in zone, entries "
        "and latency are recomputed inside the chosen window instead of "
        "showing whole-session values.",
        "New Refresh Behaviors button on Temporal Refinement. It reloads "
        "behaviors and trained models added since the page opened.",
    ]),
    ("0.31.0", "November 2, 2026", [
        "New Delay Fear Extinction 50x session-section preset: the same as "
        "Delay Fear Extinction but with 50 tone and ITI repeats instead of 20.",
        "New option on Pose & Features: Ignore keypoints outside the ROIs. "
        "A body part more than 30 px outside every drawn target zone is "
        "treated as a missed detection. It fixes frames where DLC tracked an "
        "object beside the apparatus, such as a cable clamp next to an EPM, "
        "and pulled the centroid off the maze. Off by default. Redrawing the "
        "zones rebuilds the pose cache when it is on.",
        "Long tracking dropouts are no longer filled part of the way along a "
        "line toward the far end. Short gaps are still interpolated; longer "
        "ones are held at the last known position.",
        "Direct Use and the position CSV export now clean pose with the "
        "project's Pose & Features settings.",
    ]),
    ("0.30.0", "October 22, 2026", [
        "New Free Up Disk Space button on the Home tab. It removes large files "
        "a finished project no longer needs: old training-set snapshots, old "
        "repair backups, a scratch cache and review clips. Exported labeled "
        "videos and the frame and segment feature tables can be removed too. "
        "Raw data, extracted features, models, labels and review decisions are "
        "always kept.",
        "Clean the open project or every project in a chosen folder. Each "
        "category shows its size before anything is deleted, and you confirm "
        "first.",
        "Removed feature tables are rebuilt from the extracted features without "
        "the videos, and the rebuilt tables are identical to the originals.",
    ]),
    ("0.29.0", "October 18, 2026", [
        "New Glossary tab under Info. Type any word you see in ABEL, such "
        "as a button, a setting, a tab or a term, and read what it does and "
        "where to find it. Over 400 entries, with links between related "
        "terms. Help now points to it.",
        "The draft warning in the Methods Write-up Helper is now a calm "
        "orange instead of bright red, and the extra boxes drawn around its "
        "title and text are gone.",
        "Comments and docstrings across the code were trimmed of filler "
        "wording. No behavior changed.",
    ]),
    ("0.28.0", "October 3, 2026", [
        "False positives are now negatives only for the behavior they were "
        "rejected from. Before, Reject in Review and the false-positive "
        "tools in Temporal Review saved the clip as No Behavior, a negative "
        "for every behavior model, so a clip of one behavior rejected from "
        "a similar behavior's queue taught the model its own positives were "
        "nothing. Rejecting with No Behavior selected still saves a "
        "universal negative. False negatives were already saved correctly.",
        "Training treats a false positive of behavior X as a negative for "
        "X's model only. Other behavior models and the No Behavior model "
        "leave it out.",
        "Projects with rejections saved the old way ask on open whether to "
        "repair them. The repair relabels the affected reviewer labels and "
        "training rows, keeps a backup in derived/backups, and lists the "
        "behaviors involved. Retrain those behaviors afterwards.",
    ]),
    ("0.27.0", "October 2, 2026", [
        "Sessions can now switch to new pose tracking (a new DeepLabCut or "
        "SLEAP run) without being re-imported. Data Import has a Replace "
        "Pose Files button that pairs the new files to linked sessions by "
        "name, or pairs one file to one selected session by hand. Importing "
        "new pose files for recordings that already have tracking offers the "
        "same swap. Sessions keep their labels, subjects, session type and "
        "px/mm. Animal ids carry over to the new tracks, and renamed tracks "
        "are matched by position and listed for you to confirm. Swap "
        "corrections made on the old tracking are cleared. Cached features "
        "and training rows from the old file are dropped, so the sessions "
        "need feature extraction again. A changed frame count is flagged.",
        "Onset Auto-Tune now shrinks toward 0.3 instead of 0.1. With the "
        "0.4 s minimum bout, the old suggestions turned small trace bumps "
        "into bouts. The suggestion is also capped at the median held-out "
        "positive probability, so a model with squashed probabilities is "
        "not tuned above its own positives.",
        "HMM motif Auto-calibrate is faster. One adaptive sweep over state "
        "counts now measures EM iterations, restarts and the state count "
        "together instead of refitting the same models in separate stages. "
        "Each state count stops restarting once the best fit has been "
        "reached three times, the sweep stops once BIC and ICL stop "
        "improving, and the search is capped at 10 states. The time budget "
        "is now 120 s.",
        "Sessions unchecked in Analytics > Summary stay unchecked after a "
        "restart and follow a subject rename. Before, every launch checked "
        "every session again.",
        "Density Analysis group lists now update when factors are assigned "
        "or edited. Before, they kept what they saw when the project opened, "
        "so a new project showed only \"(all sessions)\". When the top-level "
        "group gives just one group, the Factor list now picks the first "
        "factor.",
        "Relocating pose files that only match by DLC file stem now treats "
        "them as new tracking, so animal ids and cached features are handled "
        "as above.",
        "Removed the Generate Bouts button from Temporal Refinement. Make "
        "bouts in Temporal Review with Apply + Process.",
    ]),
    ("0.26.0", "October 2, 2026", [
        "ABEL now installs the PyTorch build that runs on your NVIDIA GPU. "
        "The old installer always used the CUDA 12.6 build, which has no "
        "support for RTX 50-series cards, so R3D and other GPU steps failed "
        "with \"no kernel image\" errors. The installer now reads the GPU and "
        "driver, picks a matching build from the PyTorch site, and tests it "
        "before keeping it. run_abel.bat checks this before the app opens "
        "and repairs a mismatched build. Dependencies has a new Install GPU "
        "PyTorch button, and Install All Dependencies uses it.",
        "GPU steps (R3D features, optical flow, GPU feature math, the Active "
        "Learning backend and the smoke test) now confirm the GPU can run "
        "work before using it. A PyTorch build that cannot run on the card "
        "falls back to the CPU up front instead of failing partway through. "
        "The smoke test reports the CUDA build and the card's compute "
        "capability, or the reason the GPU is not used.",
        "Each behavior's keyboard shortcut must now be unique. The Behaviors "
        "tab shows which behavior already uses a key and will not save a "
        "duplicate. Keys match regardless of case. Imported definitions keep "
        "their other settings but drop a key that is already taken.",
        "Training now stops with a clear message when the target behavior "
        "has no labeled examples. Before, it trained a one-class model that "
        "scored every window as the behavior.",
        "Reviewer labels saved before the multi-animal fields existed load "
        "again. They were silently skipped, so the Validation tab could show "
        "far fewer positive labels than training used (for example 716 of "
        "6271 in one project).",
    ]),
    ("0.25.0", "October 2, 2026", [
        "Analytics statistics now match GraphPad Prism. Every p-value in "
        "the Analytics tab (Run Statistics, the brackets on Bar and Box "
        "graphs, and the Social group comparison) comes from one engine. A "
        "new Statistics dialog shows the exact test, n, means and P values, "
        "and lets you choose the design the way Prism does: unpaired or "
        "paired by subject, Gaussian or rank-based, equal SDs or Welch, the "
        "post-hoc method (Tukey, Sidak, Holm-Sidak, Bonferroni, Dunnett, "
        "Fisher), Geisser-Greenhouse correction, and a repeated factor for "
        "two-way ANOVA. The choices are saved per project and the Methods "
        "write-up describes them.",
        "Several Analytics numbers were fixed. Statistics run on the same "
        "per-animal table that Export Data writes, one value per session "
        "and behavior, instead of summing behaviors per session. Animals "
        "that never did a behavior get latency equal to the time available, "
        "not 0, and are left out of mean bout duration instead of counting "
        "as 0 s. Two-way ANOVA handles unequal group sizes. 95% CI error "
        "bars and bands use the t distribution instead of 1.96, which was "
        "too narrow at typical group sizes. Graphs no longer show a stale "
        "p-value from an earlier dialog run.",
        "Social Interaction: hierarchy steepness text and chart use the "
        "same per-dyad values and test, with tied dyads counted as 0. The "
        "per-state dominant versus subordinate tests are corrected across "
        "states (Holm-Sidak).",
        "Onset Auto-Tune gives better thresholds for dense traces. The "
        "held-out window optimum is now pulled toward a low global value. "
        "In a leak-free benchmark of 120 behaviors in 20 projects this about "
        "halved the average loss of the previous rule, which capped the "
        "threshold at labeled bout peaks. Weak models still get a "
        "suggestion, with a warning.",
        "Review Effort judges breaks against each reviewer's own pace. A "
        "gap is a break when it is far longer than the reviewer's pace over "
        "the neighboring clips (never under 30 s, always over 30 min), so "
        "new reviewers who start slow keep their long looks and fast "
        "reviewers do not get pauses billed as review. On simulated "
        "reviewers this kept active time within about 2%, where the fixed "
        "120 s cutoff was off by up to 36%. The fixed cutoff is still an "
        "option in the app and in Validation.",
        "Defaults now match how projects are set up in practice: 0.5 s "
        "clips, feature windows and stride, pose smoothing of 3 frames, "
        "Active Learning batches of 200 with the weighted queue on at 20% "
        "edge cases and the hard-negative component off, and Clip "
        "Extraction showing the top 20 candidates with reviewed clips "
        "hidden. Saved project settings are not changed. The Active "
        "Learning queue now uses the edge-case percent shown on screen even "
        "when it was never moved.",
        "The Review tab behavior filter uses each clip's latest label, so a "
        "clip changed from Groom to Rear no longer shows up under Groom.",
        "The filename pattern dialog keeps your highlight when you click "
        "Use as Subject or Use as Session, and highlighting in the example "
        "box works too.",
        "The unused Min duration field was removed from the Behaviors tab. "
        "Bout length is set in Temporal Review.",
        "The Windows taskbar shows the ABEL icon instead of a generic one "
        "when the app is busy at startup.",
        "ABEL has a project website with a welcome page, getting started "
        "guide, citation, a searchable FAQ and a Tutorials page (coming "
        "soon). The README links to it.",
    ]),
    ("0.24.0", "September 27, 2026", [
        "Closing ABEL during training no longer loses models. Retrain All "
        "used to delete each old model before building its replacement. Now "
        "the old model is kept aside until the new one finishes, and is put "
        "back if the retrain fails, is stopped, or ABEL is closed or crashes "
        "(restored the next time the project opens). Closing while a job "
        "runs asks first and stops the job at a safe point. Models, labels "
        "and the training set are written so an interrupted save can never "
        "leave a broken file, and an unreadable label file is no longer "
        "replaced by only the newest labels.",
        "Social Interaction and HMM fits show real progress. Run HMM, "
        "Auto-calibrate and Run Dominance HMM fill a percent bar after every "
        "EM iteration, name the current state count, restart and iteration, "
        "estimate the time left once a fit has finished, and keep an elapsed "
        "clock running between updates. Each has a Cancel button that stops "
        "at the next iteration and keeps the previous result and settings.",
        "Behavior motif HMMs follow the analyzed animal. In multi-animal "
        "projects each animal (and Either animal) keeps its own saved fit, so "
        "switching animals never shows or overwrites another animal's fit. A "
        "fit that finishes after the animal was switched is saved for the "
        "animal it was run on. Charts, the report and exported file names "
        "say which animal the fit describes.",
        "The Dominance HMM respects the subject ticks in Behavior Analytics. "
        "Unticked subjects are left out of the fit itself, since states are "
        "pooled across sessions, and out of the ethogram and charts. If the "
        "ticks change after a fit, the status bar says which subjects differ "
        "and asks for a refit.",
        "Clip Mining learns from clips you rejected. Mined clips reviewed as "
        "not the target behavior are added to the ranker's background as "
        "hard negatives, capped at a quarter of it. On 52 models across 8 "
        "projects this found 11 to 13% more positives in the first 100 to 200 "
        "reviewed clips.",
        "Validation gains a Social-feature value analysis for multi-animal "
        "projects. It trains the shipped feature set with and without the "
        "social family on the same held-out sessions and subsample and "
        "reports the paired F1 change per behavior, with a report section "
        "and a finding.",
        "Validation now matches the app more closely. Co-occurring labels "
        "such as 'Chase|Sniff' count as positives for each behavior they "
        "name, and a clip labeled with two other behaviors is no longer "
        "counted as a negative. The training set is read the way the trainer "
        "reads it, without duplicate distance spellings. A dyad's two tracks "
        "stay in one group even without a readable manifest. The rare "
        "discovery Active Learning arm replays the Active Learning tab's "
        "default queue instead of ranking by probability alone.",
        "Validation runs warn when a project's cached features predate the "
        "current extraction code (old pose cache, pre-float32 segments, or "
        "rows with no R3D features), so an old run is not read as a "
        "validation of today's pipeline.",
    ]),
    ("0.23.0", "September 23, 2026", [
        "Multi-animal projects get a Social Interaction subtab in Behavior "
        "Analytics. Summary shows per-session distance, time in contact, "
        "contact bouts, approach and orientation. Dominance fits a Gaussian "
        "HMM over social and movement features pooled across the cohort and "
        "scores a displacement dominance index per subject, with charts for "
        "the hierarchy per session and over time, group steepness, state "
        "profiles, dwell times and a per-session ethogram. The fit runs in "
        "the background and is restored when the project reopens.",
        "Behavior Analytics can be scoped to one tracked animal. By default a "
        "multi-animal session reports the maximum across its animals; "
        "choosing an animal rebuilds every chart from that animal's own "
        "trace and pose. Behavior colors no longer repeat past 20 behaviors, "
        "and negative classes are drawn in grey.",
        "Appearance-based swap detection reads every frame and decodes the "
        "identity assignment frame by frame, so swaps shorter than a second "
        "during contact are found instead of being merged away. Frames near "
        "a colored glove are ignored, and a lone dark track still counts as "
        "the dark animal.",
        "Clip Mining can hunt coverage gaps: a toggle limits a batch to the "
        "subjects that still lack examples of a behavior, counted the way "
        "leave-one-subject-out validation counts them. A subject screened "
        "many times without a hit is reported as likely absent and dropped.",
        "Clip Mining gains a Label Needs test. For each chosen behavior it "
        "runs a leak-free ablation (fewer positives, positives from fewer "
        "animals, no hard negatives, fewer No Behavior negatives) and says "
        "which kind of new label would help that model most.",
        "Temporal Refinement gains Auto-Tune Settings. It suggests each "
        "behavior's onset threshold from its model's held-out predictions, "
        "picks the middle of the flat part of the F1 curve rather than its "
        "noisy peak, and caps it so most labeled bouts still peak above it. "
        "'Favor recall' tunes for fewer missed bouts. Nothing is saved until "
        "Apply.",
        "Long jobs can be canceled. Active learning, inference, bout "
        "generation and leave-one-subject-out validation stop at the next "
        "checkpoint and keep the previous results; nothing half written is "
        "saved. LOSO shows live progress with the current fold, held-out "
        "subject and ETA.",
        "The Pose & Features smoothing settings now reach feature "
        "extraction. Before this fix every project was extracted with the "
        "default 5-frame smoothing whatever the tab said. Changing the "
        "settings now marks pose and context features for refresh.",
        "Model training fixes. The validation split searches many subject "
        "draws so a rare behavior's held-out set gets its fair share of "
        "positives. The deployed model's calibrator is no longer fit with "
        "class weights, which had inflated its probabilities about twofold; "
        "retrain affected models. Multi-animal windows added from review are "
        "summarized per animal instead of blending both mice. Leave-one-"
        "subject-out and subject splits group a dyad's two tracks under the "
        "session's subject. Co-occurring labels count as positives for each "
        "behavior they name in review and temporal feedback.",
        "Dense inference in multi-animal sessions used the other animal's "
        "video features for every animal after the first. Video features are "
        "now cached per animal. Rerun inference on multi-animal projects.",
        "Deleting a behavior also removes it from the soundboard store, the "
        "training set, per-behavior settings and its bout tables, so it can "
        "no longer come back or keep training.",
        "The soundboard is fully keyboard driven: arrows and Enter always "
        "reach it, Enter commits, and in multi-animal projects a Repeat Last "
        "button re-stages the previous clip's labels.",
        "Clip extraction has an identity dot size setting with a Preview "
        "button that renders one clip frame exactly as it will be written. "
        "Candidate extraction counts and clip padding carry clearer "
        "tooltips.",
        "Validation gains a Review Effort subtab that measures how much "
        "reviewer time the project's clip review took, per day.",
        "Interface: the mouse wheel no longer changes a setting while you "
        "scroll past it; combo boxes and spin boxes draw proper arrows in "
        "the dark theme; muted text is easier to read; Data Import, Pose & "
        "Features, Seed Examples and Clip Extraction layouts fit a 768 px "
        "screen.",
        "Installation shows its progress. run_abel.bat reports what pip is "
        "resolving, downloading and installing, with a download bar, instead "
        "of sitting silent for minutes, and the launcher says what startup "
        "is doing. The README notes that Microsoft Visual C++ 14.0 or later "
        "is needed to install dependencies.",
    ]),
    ("0.22.0", "September 20, 2026", [
        "Identity swaps can now be found from the video itself. When two "
        "animals differ in coat color, a scan samples the pixels under each "
        "track and reads the darker track as the same mouse frame after "
        "frame, so an exchange that happens while the animals are touching is "
        "caught where the position-based detector could only see a jump. Data "
        "Import gains 'Scan Swaps (appearance)', which checks every session "
        "against its saved corrections, lists the ones that disagree and "
        "applies them in a single step. A session whose animals are not "
        "visually distinct is reported as undecidable rather than treated as "
        "clean.",
        "The multi-animal identity dialog navigates. Previous and Next Session "
        "step through the import table and save the current names on the way, "
        "Prev and Next Swap jump to the detected exchange points, a swap can "
        "be marked at the current frame, and Auto-Detect Swaps from Appearance "
        "fills the correction list for the open session. Each detected event "
        "carries its time and the pair involved, and is flagged when the "
        "tracks overlap or the pose is too scattered to trust.",
        "Changing identities no longer orphans labels. Renaming an individual "
        "or adding a swap correction rewrites every segment id that animal "
        "owns, so reviewer labels and soundboard labels follow the animal they "
        "describe. Labels whose window straddles a correction frame are listed "
        "separately, because the window holds both animals and no single id is "
        "right for it. Renaming one animal no longer reports the other "
        "animal's labels as moved.",
        "An animal added to the cage part-way through a session reads as "
        "absent instead of as a frozen phantom. Pose cleaning used to "
        "back-fill the leading undetected frames with the animal's first "
        "detected pose, which fabricated social distance and contact for the "
        "animals that really were there. Gaps up to 30 frames are still "
        "filled; a longer absence is carried as a presence mask that "
        "suppresses scoring across the whole scoring window rather than only "
        "its stride, drops a window that is only partly present instead of "
        "keeping it as an all-NaN row, and is excluded from every model's "
        "feature set.",
        "Subject and session patterns can be built by highlighting an example "
        "filename instead of writing a regular expression. Selecting the "
        "characters that name the subject generates a pattern that "
        "generalizes to the rest of the import, previewed against every "
        "filename with a live count of the videos that would pair with a pose "
        "file. Tracker suffixes (.tracked.sleap, DLC_resnet50...) do not "
        "disturb it. Pairing also falls back to a longest-common-prefix "
        "match, and to the subject and session keys, when video and pose "
        "stems differ.",
        "Targeted Clip Mining gains an Auto Hunter tab: ready-made hunt "
        "definitions for a project where nothing has been reviewed yet and "
        "there is no exemplar to point at. A preset names only features the "
        "schema always produces and weights a robust z-score taken over the "
        "target project's own pool, so it carries no millimeter, pixel scale "
        "or arena size across projects. A breadth control widens the "
        "descriptive box, and choosing a hard filter overrides the preset's "
        "preference.",
        "The Behavior Soundboard opens from the Review tab, groups its "
        "buttons, and labels every subject, or just the selected one, No "
        "Behavior in one click. A mislabeled clip can be cleared: the "
        "decision, the per-animal label rows and the soundboard payload all "
        "go, the candidate stays in the queue as unreviewed, and neighboring "
        "clips keep their labels. Clearing works on the current clip or on a "
        "selection.",
        "Filtering the Review tab's candidate list no longer checks the "
        "filesystem once per candidate. An Active Learning run persists every "
        "window it ranked while cutting clips for only a few hundred, so a "
        "real project's list runs to hundreds of thousands of rows and a "
        "single filter pass cost about 40 s of blocking probes. Clips now "
        "resolve against one directory scan.",
        "A window nominated by several behaviors keeps every nomination. "
        "Batch runs generate candidates one behavior at a time and the queue "
        "holds one row per segment, so storing a single behavior id meant "
        "each behavior overwrote the last: a 15-model run left only the final "
        "behavior's queue visible and nine behaviors looked as though they "
        "had produced nothing. A batch run also no longer piles the previous "
        "run's queue onto its own.",
        "Review clips can be cut full frame (no crop), and can be held wide "
        "enough to keep all animals in view, with a per-animal overlay legend "
        "sized in proportion to the clip that does not widen past its budget "
        "for long track names. A full-frame clip keeps the video's aspect "
        "ratio and ignores dynamic centering.",
        "Only the sessions whose tracking was fixed need re-extracting. Pose "
        "Features gains Select Needing Extraction, which picks the sessions "
        "whose cached features are missing or predate the current schema, and "
        "the cache can now be invalidated one session at a time instead of "
        "wholesale. Re-cut review clips for re-processed sessions regenerates "
        "those sessions' clips afterwards, so the overlays match the "
        "corrected tracks.",
        "Background-subtraction sensitivity is a real per-project extraction "
        "setting (motion.bg_var_threshold in environment_rois.yaml) rather "
        "than a preview-only control. Context extraction reads it and the "
        "context-cache signature hashes that file, so changing it rebuilds "
        "context features; a project that never touches it keeps a "
        "byte-identical file and a valid cache.",
        "The Graphs tab's ethogram follows the Group-by selection. It used to "
        "draw every checked subject regardless of the facet controls, so "
        "pinning a factor to one level still showed sessions from other "
        "groups; the plot, its session checklist and both exports now share "
        "one roster. The tab also gains a per-behavior filter, a per-subject "
        "prechop editor, a color-bar toggle for the density maps and a "
        "normalized difference metric for group comparison.",
        "Dense temporal inference reads multi-animal sessions correctly. The "
        "frame table carries one row per (frame, animal), and treating those "
        "rows as the time axis halved every window's real duration in a "
        "two-animal session, blended both animals into every window, and "
        "stretched the probability trace over twice as many frames as the "
        "video has, leaving the back half of every trace flat at zero.",
        "The Temporal Review trace panel gives its spare height to the plot "
        "instead of the control rows, uses a palette that scales past eight "
        "behaviors, draws the legend beside the plot rather than on top of "
        "it, and can show one animal's trace or the maximum across animals.",
        "Active Learning gains a session chooser for candidate generation, a "
        "Generate Review Clips button, a cross-behavior confound view and a "
        "unified UMAP over all behaviors, and its visualizations can be saved "
        "to file. Apply Models gains a behavior map for imported models.",
        "A pre-release audit fixed a crash in clip writing (a variable read "
        "before it was assigned), label-map handling that could disagree with "
        "itself about which class is the behavior, and a social-distance "
        "column whose _norm suffix doubled on every rebuild and so kept 80 "
        "body-length-normalized features out of training.",
        "Interface text, tooltips and documentation use American spelling "
        "throughout and no longer contain em dashes, which some Windows fonts "
        "and spreadsheet importers rendered as mojibake.",
    ]),
    ("0.21.0", "September 12, 2026", [
        "Session Sections export now writes an Excel workbook that opens on one "
        "Prism-ready sheet per metric (bout count, duration, % time): one block "
        "per behavior, rows are sections in timeline order, columns are "
        "subjects. In group mode columns are blocked by group and each group is "
        "padded to the largest group's size so pasted replicate subcolumns line "
        "up. A Long Format sheet and a README (layout, Prism paste steps, view "
        "settings, ROI scope) follow; the long CSV is still available. A "
        "subject scored for a behavior but with no bouts is now a real zero in "
        "every section instead of vanishing from the chart and the group means; "
        "never-scored pairs stay blank.",
        "Local surface-motion features use a fixed-size window (2 x Local "
        "radius) that is edge-replicated at the frame border and held at the "
        "last tracked position through keypoint dropouts. Clipped or collapsed "
        "windows made MOG2 re-initialize and read the next frame as 100% "
        "foreground, injecting spikes for wall-hugging animals. The context "
        "schema version is bumped, so cached context features rebuild once. "
        "The Smoothing Preview's nose traces are now computed exactly as "
        "extraction computes them (same window, downsample and MOG2 settings), "
        "and its preview-only BG sensitivity control is removed, as is the "
        "matching Feature Demo control. The Local radius tooltip and Methods "
        "write-up describe the window.",
        "Spine curvature is on by default. With fewer than three midline "
        "keypoints no column is emitted, so it is safe to leave on. The pose "
        "schema version is bumped and the flag is part of the pose cache "
        "signature, so pose features rebuild once. When Active Learning adds "
        "new sessions to a project whose cached pose features predate the "
        "current schema, it refreshes the cached sessions' pose features too "
        "(the video-context cache is kept) so every session shares one column "
        "set, and it warns when cached context features are out of date.",
        "Feature extraction progress advances chunk by chunk within a session, "
        "so a long video no longer sits at 0/N until it finishes decoding. "
        "The progress panel shows the latest chunk or session event under the "
        "stages and every event is logged.",
        "The raw-data availability check probes each drive or network share "
        "once with a 2 s timeout. A mapped but unreachable share (VPN down) "
        "used to block every file check for the full SMB timeout, about 158 s "
        "per path; its files are now reported missing without being checked.",
        "The Review tab lists seed examples (Source: Seed) alongside reviewed "
        "clips when 'Show reviewed candidates' is on. They are read-only there "
        "(edit them in Active Learning -> Seeds); Regenerate Missing Clips can "
        "extract their clips so they can be watched.",
        "Session Quality moved to the Validation tab. It still runs on Temporal "
        "Review's traces and thresholds and loads them first if that tab has "
        "not been opened. The Methods tab moved into Info.",
        "Matplotlib toolbar icons are visible again under the native Windows "
        "palette. Matplotlib had already tinted them, so the tint that looked "
        "for black pixels blanked every icon; it now recolors by alpha.",
        "The README's plain-text mirror moved to docs/readme.txt. Tests run in "
        "parallel by default (pytest-xdist, -n 8) with per-worker thread caps.",
    ]),
    ("0.20.0", "September 11, 2026", [
        "Graphs tab: new 'Start time bins at Data Range from' option. With a "
        "Data Range 'from' set, checking it starts the time bins at that time "
        "(from 100 s with 60 s bins gives 100-160, 160-220, ...); unchecked, "
        "bins stay aligned to the session start and the first bin holds only "
        "the in-range part. Time-course charts, the zero-filled bin grid and "
        "binned exports all share one bin-key builder so fractional origins "
        "match exactly, and bins lying wholly before the range are no longer "
        "zero-filled.",
        "Binned distance now drops movement outside the Data Range before "
        "binning, so a partial first or last bin holds only in-range distance "
        "(as the bout bins already did) instead of the whole bin's distance.",
        "Cached distance/ROI rows in Analytics are relabeled to the current "
        "subject, session label and session type when loaded, so a renamed "
        "subject no longer appears twice (under its old and new name).",
        "Session labels fall back to the video's session id when a subject was "
        "typed in by hand and matches neither the filename pattern nor a "
        "subject_type suffix, so that subject's sessions no longer share one "
        "label and collide in factor assignments.",
    ]),
    ("0.19.0", "September 10, 2026", [
        "Renaming a subject no longer detaches its saved state. Each session now "
        "keeps a frozen subject key, fixed when the session is created, which is "
        "what extraction writes as animal_id and into segment and clip ids, so "
        "labels, clips and cached features stay attached whatever the subject is "
        "later called. Saving the import manifest re-keys the name-keyed state - "
        "Analytics factor assignments, session order, per-subject prechop and "
        "per-subject ROIs - from the old name to the new one and logs what moved. "
        "The Analytics tab anchors its in-memory group state to session ids so it "
        "follows a rename on load and refresh, and it no longer saves before the "
        "file has been read, which could overwrite factor assignments with an "
        "empty state. Subject-level train/validation splits, the validation "
        "holdout and LOSO folds group by the current subject name, so two "
        "sessions renamed to the same subject fall in the same fold.",
        "Targeted Clip Mining's Extract essence now describes a behavior with up "
        "to the requested number of features instead of one. The criteria search "
        "stopped as soon as a single feature excluded 98% of the pool, which any "
        "behavior at the extreme of one axis reaches immediately, so freezing and "
        "escape jumping each came back as one nose-motion row and looked "
        "identical. Remaining slots are now filled with features that separate "
        "the selected clips from the whole pool on their own (AUC at least 0.80, "
        "excluding at least half the pool), are not another statistic of a chosen "
        "signal or correlated with one (|Spearman| below 0.7), and drop no more "
        "selected clips than the recall target allows; the fill needs at least 4 "
        "selected clips. Ranked matching is unchanged; All/Any matching and "
        "'Flag failing clips' see the extra criteria. Clicking Extract essence "
        "while Find matches is still scoring used to do nothing silently; the "
        "button is now disabled until scoring finishes and says why.",
        "The Validation tab reports the positives each model was trained and "
        "scored on ('Pos train / val', with held-out positives = TP + FN, so "
        "models trained before the count was recorded still show it) and "
        "labels its metrics as the model's own output, before Temporal Review "
        "settings.",
        "The legacy-cache check for float32 segment features ignores the "
        "model-output columns scoring writes back (prediction and uncertainty "
        "scores), which are float64 by design and made a freshly rebuilt cache "
        "look like an old one.",
        "Removed the Phase 1 behavior-adaptive benchmarks (the benchmark and "
        "feature-cache services and their Active Learning tab controls). They "
        "never fed training. Run, Retrain and batch-retrain buttons now explain "
        "in their tooltips when to use each.",
    ]),
    ("0.18.0", "September 9, 2026", [
        "The Session Sections chart no longer freezes on many-section presets. "
        "The bar and line draw routines read each value with a pair of "
        "full-column comparisons per (session x section) pair and added one "
        "matplotlib Rectangle per bar, so a 101-section preset across 80 "
        "sessions ran roughly 16,000 column scans per behavior and then asked "
        "matplotlib to autoscale once per bar - about 25 s on the UI thread per "
        "redraw, long enough for Windows to gray the window out as "
        "unresponsive. Values now come from one pivot per behavior, and each "
        "individual-mode series is drawn as a single PolyCollection instead of "
        "N patches. A legend with more than a dozen entries also stops using "
        "matplotlib's loc='best', whose placement search rescans every artist "
        "in the axes for each candidate corner and cost seconds on its own. "
        "The geometry, colors and legend text are unchanged, and the tests pin "
        "the pivot against the old per-section scan and the collection against "
        "ax.bar. Missing (session, section) pairs stay distinguishable from a "
        "real zero, so they are still excluded from group means rather than "
        "dragging them down.",
        "Distance and ROI occupancy rows are cached and computed off the UI "
        "thread. Both are derived from pose files, which the behavior analytics "
        "cache never stored, so every refresh re-read every pose file on the "
        "main thread - about 7 s of frozen window on a 69-session project - "
        "even when the behavior rows themselves came straight from cache. They "
        "now have their own cache keyed by the pose files, the ROI definitions, "
        "the analysis prechop and the project fps, so any change to an input "
        "misses it; on a miss the work runs on a worker thread and a refresh "
        "started while an earlier job is still running supersedes it rather "
        "than letting a stale result overwrite newer rows.",
        "The Velocity chart is no longer drawn for a sub-tab nobody is looking "
        "at. It reads the pose file of every session, which is the same ~7 s on "
        "a 69-session project, and it is rarely the sub-tab on screen when a "
        "refresh lands. Its selectors still rebuild immediately so they reflect "
        "the new data; the chart itself is drawn when the tab is first shown.",
        "Opening a project and refreshing analytics now say so. Both read "
        "enough from disk on a large project that the window simply looked "
        "hung, with no cursor change and no message. A shared modal popup with "
        "an indeterminate bar is held open across the deferred stages of the "
        "work and names the stage it is in - opening the project, loading "
        "analytics data, building tables and graphs, computing distance and ROI "
        "measures. It is dismissed on the error paths too, so a failure cannot "
        "leave it stranded on screen, and it is skipped entirely under headless "
        "Qt so the test suite cannot deadlock on it.",
        "The analytics cache fingerprint stopped walking the whole derived "
        "tree. It globbed for the import manifest and, finding nothing, fell "
        "back to a recursive '**' search across thousands of cache files on "
        "every refresh - a full directory traversal that never matched, because "
        "the manifest lives at exactly one known path. It now stats that path.",
        "Added LPT Conditioning 1, LPT Conditioning 2 and LPT Extinction "
        "session-section presets, each a 3-minute baseline followed by 50 "
        "tone/ITI trials with the shock tones marked.",
    ]),
    ("0.17.0", "September 9, 2026", [
        "Segment features are now stored as 32-bit floats (representation_v5), "
        "which halves the segment table and fixes the \"Unable to allocate N GiB\" "
        "failures that killed long runs partway through, after the first behavior "
        "had already trained. The statistics were always computed in float32 and "
        "then widened to float64 on assembly: 7.9 GiB instead of 4.0 GiB on a "
        "628k-window project: and because a full-table copy consolidates every "
        "numeric column into one contiguous block, a routine append asked the "
        "allocator for a single 9.2 GiB block and failed. The width is now pinned "
        "at every producer: the fast segment builder, the CPU statistics path "
        "(np.percentile returns float64 even from a float32 input, so p10/p90 were "
        "re-widening the block), the on-the-fly enrichment rows, and temporal "
        "refinement's single-window fallback. Enriched rows are also padded at the "
        "target's own dtype rather than with a Python float, which was upcasting "
        "the whole merge. A mixed-width table is worse than a uniformly wide one, "
        "so nothing is left float64. Values are unchanged: the tests pin parity "
        "against the old path alongside the widths.",
        "Projects cached by an older version are caught before a run rather than "
        "hours into one. Starting a pipeline, retrain, or Pipeline-All now reads "
        "the cached segment table's parquet footer and, if it is still float64, "
        "reports how many windows and 64-bit columns it holds, what it costs in "
        "memory now, and what it will cost rebuilt. Because the extracted "
        "frame-level features are still on disk, the rebuild does not require "
        "re-extracting from video, and the dialog says so and offers to clear the "
        "cache on the spot; if those features are gone it says that instead and "
        "points at the Features tab. The check never blocks a run on its own "
        "failure.",
        "The boutframes export no longer breaks into one file per subject. It "
        "wrote a separate workbook per session type as soon as any one subject had "
        "more than one session: and where video filenames carry timestamps, every "
        "session derives a unique session type, so a single duplicate or stale "
        "session shattered the whole export. Measured on real projects, that turned "
        "one combined workbook into 5 files for a 56-subject project and 43 for a "
        "105-subject one, in both cases because exactly one animal had a second "
        "session. Splitting now happens only where multiple sessions per subject "
        "are the design rather than the exception, so phase-based projects "
        "(conditioning / extinction / recall) still get their per-phase files "
        "unchanged. When the export stays combined, each session keeps its own "
        "sheet: labeled with the session type for the few subjects that have "
        "several: so nothing silently merges into one sheet.",
    ]),
    ("0.16.0", "September 8, 2026", [
        "\"No Behavior\" is now a reserved label that cannot be renamed or "
        "duplicated. It was editable like any other behavior, but it is not one: "
        "\"no_behavior\" is the universal negative class, so training collapses "
        "every alternate label onto it, dense refinement skips it in the "
        "competition, and exports drop it. Renaming it therefore did not create a "
        "new behavior: it aliased a real one onto the negative class, which is "
        "how a renamed \"No Behavior\" surfaced in temporal review as a behavior "
        "that was really something else. Adding a second behavior named \"No "
        "Behavior\" compounded it, because several code paths match the negative "
        "class on the normalized name as well as the id. The Behaviors tab now "
        "locks that row's name, short name and delete button (color, shortcut and "
        "notes stay editable), the service refuses either edit, and presets and "
        "imports skip a definition that would claim the reserved identity.",
        "Projects that already made that mistake get a repair. The Behaviors tab "
        "shows a banner explaining what the label currently means and offers a "
        "one-click repair that previews its counts first, then gives the "
        "repurposed behavior its own id and restores the negative class, carrying "
        "reviewer labels, review decisions, candidate and clip rows, seeds, "
        "soundboard payloads and per-behavior threshold/suppression settings "
        "across in a single swap. Hard negatives the app wrote itself "
        "(temporal-review rejections) are recognized by their provenance and stay "
        "negative. Rows recorded through the review tab's built-in \"No Behavior\" "
        "button are stored identically to a label for the repurposed behavior and "
        "cannot be told apart; those are counted and reported rather than guessed "
        "at silently. Everything the repair touches is copied into "
        "derived/backups first, and models trained while the conflict existed are "
        "retired into that backup because they were fitted against a contaminated "
        "negative class: those behaviors must be retrained. The guard only fires "
        "on an actual rename, so an unrepaired project still opens and every "
        "dialog that re-saves definitions keeps working.",
        "Temporal review and temporal refinement now name a probability trace from "
        "the project's own behavior definitions before falling back to the built-in "
        "label, so a project still carrying the conflict shows which behavior the "
        "trace actually belongs to instead of the generic \"No Behavior\".",
        "Representation building no longer dies of memory pressure on long "
        "projects. Per-session z-scoring used groupby(...).transform, which "
        "materializes a full frames x features float64 frame per statistic, 11.4 "
        "GiB on a 9.4M-frame project, with the copy, the mean, the std and the "
        "result all alive at once: and raised MemoryError before any features "
        "were written. It is now computed one column at a time from group codes, "
        "so the only extra allocations are single-column temporaries, and build() "
        "scales its frame in place rather than copying it. Frame tables above 2 "
        "GiB as float64 also store their feature columns as float32, which is "
        "still ~7 significant digits: far beyond what pose estimates and pixel "
        "statistics resolve: and the segment builder reads straight to float32 "
        "instead of making a float64 intermediate. Results are unchanged: the new "
        "path is tested for parity against the old one, including the NaN, "
        "zero-variance and single-row edge cases.",
        "New application icon and logo, rendered from the Illustrator original so "
        "the soft-masked gradient survives (a plain SVG export dropped it). The "
        "SVG asset it replaces is gone, along with its packaging entry.",
    ]),
    ("0.15.0", "September 4, 2026", [
        "The Methods tab gained a Write-up Helper. The References and Formulas "
        "subtabs document what ABEL does in general; they cannot say what a "
        "particular project did, so every methods section was still assembled by "
        "hand from settings scattered across six tabs. The new subtab reads the open "
        "project: window and stride, filtering and interpolation, the behaviors and "
        "their models, per-behavior metrics, bout thresholds, inhibition, HMM "
        "settings, imported label sources, and drafts plain-text paragraphs from "
        "them. The user ticks which facts to cover, and gathering runs on a worker "
        "thread because per-behavior metrics read every model directory and the "
        "saved probability traces. Two rules are enforced in the code: no number is "
        "ever invented, and anything ABEL cannot know, the pose tracker and its "
        "version, the animals, the apparatus, comes out as an explicit "
        "\"[FILL IN: ...]\" placeholder rather than a plausible guess. The output is "
        "a draft to edit and verify, not manuscript text, and the warning is a red "
        "banner above the controls, prepended to the generated text, and repeated "
        "when the text is saved.",
        "The README was rewritten around how ABEL is actually used. It previously "
        "described the pipeline but never walked anyone through it, so new users had "
        "the architecture and none of the order of operations. A Basic Workflow "
        "section now steps through the whole run tab by tab, from tracking files to "
        "the boutframes workbook TRACY reads, drawing on how the software is being "
        "run in practice: what auto-match reads out of the filenames, that top "
        "candidates applies per subject, tuning BG subtract in the preview, "
        "excluding \"no behavior\" from competition before inference, clearing the "
        "temporal cache before re-running it, Session Quality for outlier sessions, "
        "and sending bouts back to clip review when a behavior needs more examples. "
        "Installation dropped to the path that people use, clone, run_abel.bat, "
        "then the in-app Dependencies tab: with the Git and GPU-driver "
        "prerequisites stated up front.",
        "readme.txt now mirrors README.md in full instead of pointing at it. It had "
        "drifted into a quickstart that documented an install path the README no "
        "longer described. scripts/generate_readme_txt.py renders the mirror, "
        "ASCII-only and wrapped to 78 columns, so it reads correctly in any editor "
        "or console: which makes README.md the single source and keeps the two from "
        "diverging again.",
        "run_benchmark.bat was removed. The abel-benchmark entry point and "
        "python -m abel.benchmark both still launch the suite, so the extra "
        "launcher was one more file to keep current for no additional reach.",
    ]),
    ("0.14.0", "September 3, 2026", [
        "Target zones can be repositioned by dragging them. Moving a zone between "
        "subjects previously meant redrawing it from scratch, which is destructive "
        "for a freehand outline: a fresh trace is never the old shape, so every "
        "subject's zone differed by however steady the hand was that day. A left "
        "press inside an existing overlay now grabs it and the drag translates the "
        "whole shape rigidly, rect, circle and polygon alike, clamped so the bounding "
        "box stays on the frame; holding Shift forces a fresh draw over a zone that "
        "is already there, and hovering a grabbable zone shows an open hand. This "
        "works in both the ROI Definition tab and the Direct Use tab. \"Copy Current "
        "ROI to All Subjects\" moved out of the bottom of the settings scroll pane "
        "into the Subjects box, next to the subject list and the prev/next buttons "
        "where per-subject work actually happens.",
        "Hand-drawn ROIs no longer make the tab crawl. A freehand trace arrives as "
        "one sample per ~2 pixels of mouse travel, and storing it verbatim put "
        "hundreds to thousands of near-collinear vertices per zone per subject into "
        "config/environment_rois.yaml, a project drawn by hand went from a 10 KB "
        "config to megabytes, and from a 125 ms subject switch to tens of seconds. "
        "Rectangle projects, which is everything drawn before, stayed fast and hid "
        "the problem. Three defenses: traces are decimated at capture with a 1 px "
        "tolerance, which sits at the integer storage floor so the outline cannot "
        "visibly move; the parsed config is cached across every service and tab, "
        "keyed on the file's mtime and size so an edit from anywhere invalidates it; "
        "and a \"Compact Polygon ROIs\" button rewrites the files already written, "
        "reporting the vertex and byte counts before and after. YAML reading and "
        "writing now use libyaml where the installed PyYAML provides it, which is "
        "5-10x faster on any large config, not just this one.",
        "Subject override reaches every imported session again. The subject list "
        "required both a parsed subject name and a session id, so a project whose "
        "names never got extracted from the filenames: every linked session "
        "carrying a null subject_id: had all of its rows dropped and showed an "
        "empty box under Subject override, with no way to reach the very sessions "
        "that per-session zones exist for. Feature extraction does not drop them: it "
        "falls back to the session id and keys the ROI session::session, so the list "
        "now falls back the same way and the key it writes is the key extraction "
        "reads back. An unnamed subject is labeled by its session id once rather "
        "than twice, and a project with no imported sessions at all says so instead "
        "of showing a blank panel.",
        "The raw-data availability warning no longer hangs a headless run. Its dialog "
        "spins a nested event loop that never returns without a click, so under an "
        "offscreen platform: the test suite, the benchmark and validation drivers, "
        "an unreachable video or pose file deadlocked the process instead of warning "
        "anyone. Non-interactive callers log the same summary and carry on.",
    ]),
    ("0.13.0", "August 31, 2026", [
        "Behavior analytics can now be restricted to a region of interest. The tab "
        "already reported where the animal was (ROI occupancy) and what it did (bout "
        "counts, durations, latencies) as two independent views; an ROI scope control "
        "joins them, so \"grooming, but only in the open arm\" is a single selection "
        "rather than a manual cross-reference. Choosing a zone rewrites the underlying "
        "bout table, which is what makes the scope reach the summary table, the "
        "statistics, every chart style, the ethograms and the exports at once instead "
        "of only the chart on screen. Because a bout can straddle the boundary, the "
        "attribution rule is exposed rather than hard-coded: split the bout at the "
        "boundary (exact durations, but a bout crossing twice counts twice), keep it "
        "if it started in the zone (counts and latencies stay comparable to the "
        "unscoped analysis), or keep it if most of its frames were in the zone. "
        "Boundary flicker shorter than a threshold is debounced into the surrounding "
        "run so tracking jitter cannot shred one bout into fragments, and bout frames "
        "are un-rebased to raw video frames before meeting the pose-derived ROI mask, "
        "the two live in different frame spaces whenever a session was prechopped. "
        "ROI-occupancy and distance pseudo-behaviors are deliberately left unscoped: "
        "time in ROI 1 restricted to ROI 1 is a tautology.",
        "Motif HMM states get a clock back. The HMM is fitted over the bout index, so "
        "its decoded states carried no time: you could see which states existed but "
        "not when an animal was in them. Runs of consecutive same-state bouts are now "
        "mapped back to session time and drawn two new ways: a per-subject state "
        "ethogram, and latency from assay start to the first qualifying entry into "
        "each state, where a dwell threshold suppresses one-bout touches and animals "
        "that never entered are drawn as open markers and excluded from the group "
        "mean rather than folded in at the session length, which would report a "
        "number the data never measured. The same state bouts export two ways: an "
        "ethogram CSV as a frame-by-subject matrix of state numbers, and a "
        "TRACY-readable state boutframes workbook. That workbook is written by the "
        "same writer as the behavior boutframes export, so a state column and a "
        "behavior column land on a photometry signal identically and the subject IDs "
        "match the ABELposition.csv files.",
        "State occupancy can be measured from the posterior instead of the Viterbi "
        "path. Viterbi occupancy is a thresholded readout: entering a state costs two "
        "transition penalties, so the most likely path will not pay them for one or "
        "two bouts and a subject who did perform a rare behavior reports exactly "
        "0.000 occupancy in that behavior's state, a floor effect that looks like "
        "data. Expected occupancy from the forward-backward posteriors reports the "
        "fraction it actually was in that state, and the choice is a control with the "
        "trade-off in its tooltip and the formula in the Methods tab. Two interval "
        "sets address the same gap for signal alignment: the top-N bouts most "
        "consistent with each state (the same rule applied to every subject, so a "
        "group difference is never confounded with which rule each subject got), and "
        "the unclaimed stretches no state bout covers, which serve as the null "
        "baseline a within-subject comparison needs.",
        "HMM fits persist between sessions. A completed fit is written to the project "
        "and restored on load, keyed on a fingerprint of everything it depends on, "
        "the behaviors in the fit, the sessions and their bout structure, the "
        "settings and the session grouping: so a restored result that no longer "
        "matches the current data is labeled STALE rather than silently presented as "
        "current. Failing to write the cache logs and is swallowed; it never breaks "
        "the analysis that just finished.",
        "New validation analysis: one UMAP holding every labeled clip from every "
        "project. The rest of the suite asks how well behavior X in project P is "
        "detected; this asks the map question, laid side by side in one feature "
        "space, where do all the assays' behaviors sit relative to each other? Three "
        "things keep it honest, each a setting rather than a hidden default. The "
        "feature space is explicit: across the eight manuscript projects the column "
        "union is 5172 and the intersection 1282, and the default embeds on the "
        "intersection so a cluster cannot be an artifact of a column only one project "
        "has. Project identity is treated as the confound it is and measured every "
        "run: silhouette and kNN purity for behavior and for project, in the feature "
        "space and in the embedding, with the chance floor for project purity stated, "
        "so the figure is never read without the number saying whether it is a "
        "behavior map or a project map. And behaviors stay assay-scoped by default, "
        "matching the rest of the suite: an EPM Rear and an open-field Rear are not "
        "pooled unless that is switched on deliberately.",
        "The map's rendering is split from its computation, because the reducer takes "
        "minutes and the figure takes a second. Coordinates are saved to "
        "embedding.parquet and a Re-render Figure button redraws from them, so "
        "palette, hulls, faceting and label placement can be tuned repeatedly without "
        "re-running anything; an embedding from an earlier run can be loaded and "
        "restyled. Cluster labels are the part with real machinery behind them, since "
        "a label dropped on its own centroid is unreadable on a dense map, each is "
        "anchored (centroid, medoid, or density peak), pushed off the cluster by a "
        "distance measured as a fraction of the axis span so it means the same thing "
        "at any zoom, then repelled from its neighbors on a leash that stops it "
        "wandering to a different cluster, with a leader line back to the anchor. A "
        "perimeter mode packs every label out to the figure rim in bearing order so "
        "leader lines never cross, which is the only arrangement that stays readable "
        "once thirty-odd clusters pile into one region.",
        "The calibration test fixture was sized so the cross-validation stage "
        "actually runs. With the larger fixture the estimator skipped CV against its "
        "time budget, which both cost a minute of suite time and left that branch "
        "untested.",
    ]),
    ("0.12.1", "August 27, 2026", [
        "Repository hygiene only: no code changed, and the test suite is "
        "unchanged at 1468 passing. Four lab-specific behavior-set exports that "
        "had accumulated at the repository root (3chamber.behs.yaml, Fear "
        "Conditioning Behaviors.yaml, homecage.yaml, alongside the already-ignored "
        "NSF.behaviors.yaml) are no longer tracked. Nothing loaded them: built-in "
        "assay presets are defined in code in behavior_service.py, and presets a "
        "user saves live in the global config directory, so these were checked-in "
        "copies of one lab's project data rather than anything the application "
        "reads. They now sit under their own .gitignore heading instead of filed "
        "beneath validation run outputs.",
        "Three one-off diagnostic scripts are likewise untracked and gitignored in "
        "place, joining the eight already corralled there: analyze_r3d_features.py "
        "and check_registry.py both hardcode an absolute path to one machine's "
        "manuscript model folder and cannot run anywhere else, and run_r3d_sample.py "
        "is a single-video R3D embedding probe. The genuinely reusable contents of "
        "scripts/: ast_check.py and regenerate_meta_figures.py, stay tracked. All "
        "eleven files remain on disk for whoever needs them; they simply no longer "
        "ship.",
    ]),
    ("0.12.0", "August 27, 2026", [
        "Motif HMM state counts are now measured rather than assumed, and they "
        "reproduce. EM ran for at most 20 iterations against a tolerance it needed "
        "over a thousand to reach, so every candidate model was stopped mid-fit, "
        "and because truncation bites harder the more states a model has, the "
        "information criteria being compared were not comparable. Restarts were also "
        "unseeded, so the same data could report a different state count on a second "
        "run, and hmmlearn's own convergence flag reads True whenever EM merely "
        "exhausts its iteration budget. Fits are now seeded per restart, convergence "
        "is determined from the iteration count instead of that flag, and a new "
        "Auto-calibrate button measures the dataset: iterations to convergence, "
        "restart agreement, observations per free parameter, and reports every "
        "criterion (AIC, AICc, BIC, ICL, and leave-one-session-out cross-validated "
        "likelihood) side by side so disagreement between them is visible. ICL is now "
        "the default, since AIC and BIC are known to over-select states on "
        "behavioral sequence data (Pohle et al. 2017).",
        "Permutation p-values can no longer be exactly zero. The transition- and "
        "occupancy-matrix tests divided the exceedance count by the number of "
        "permutations, which returns 0 whenever no shuffle beats the observed "
        "statistic: not a valid p-value, and one that survives FDR correction as an "
        "apparently infinitely significant cell. The estimator is now (b+1)/(m+1) "
        "(Phipson & Smyth 2010), so the floor is 1/(n_permutations+1) and is reported "
        "as such.",
        "Behavior presets replace the dead template dialog. Pick a built-in assay "
        "preset and Apply adds only the behaviors the project does not already "
        "define; Save as Preset stores the current project's definitions under the "
        "user's global config for reuse everywhere. Applying dedupes on name and "
        "never issues a duplicate keyboard shortcut, which would make the review "
        "soundboard ambiguous.",
        "Inference refuses to run on inputs that would produce a confidently wrong "
        "trace. Scoring a session whose target zone resolves to no area produced "
        "all-NaN ROI features; tree models route those rows down one default path and "
        "emit a near-constant trace, which reads downstream as a genuine absence of "
        "the behavior rather than an error. A second preflight audits the feature "
        "columns about to be scored, catching what the ROI config cannot see, a "
        "representation cache built before the zone was drawn, a partial R3D backfill, "
        "a column present under two spellings, a session extracted under different "
        "settings. Both are restricted to columns some model actually reads, and both "
        "name the offending sessions.",
        "Dense-inference R3D anchor embeddings are cached to disk. They are persisted "
        "under derived/r3d_features/dense_anchors/, keyed on the video and pose the "
        "crops came from plus the smoothing settings, so a second pass over the same "
        "session is a parquet read instead of GPU-hours. The cache sits deliberately "
        "outside derived/temporal_refinement/ so clearing the temporal cache cannot "
        "throw the embeddings away; the clear dialog now says so.",
        "New validation analysis: what labeling actually cost in human time, read "
        "from each project's review decision log rather than assumed. A clip's review "
        "time is the gap to the previous decision; gaps below the bulk-action "
        "threshold are one UI action and gaps above the break threshold are the "
        "reviewer stepping away, so neither is charged to a clip. Reported hours are "
        "therefore a floor, with an adjusted total that adds post-break clips back at "
        "the project's own median rate. It ships with its own GUI tab, PDF section, "
        "Prism exports and findings: including the caveat that the measured pace "
        "contradicts the 4 s/clip constant the rare-discovery effort figures assume.",
        "The Validation tab reports the target class, not the macro average. "
        "metrics.json stores macro precision/recall/F1, the behavior averaged with "
        "“not the behavior”: and a one-vs-rest holdout is ~85% not-target, so the "
        "macro number sat far above the truth and could not be reconciled with the "
        "TP/FP/FN counts printed beside it. Headline scores now come from the model's "
        "own saved held-out probabilities as target-class metrics, with macro kept in "
        "a tooltip. Refined counts are also withheld on the same rule that already "
        "blanked the refined scores: publishing 6/4/40 next to an empty refined F1 "
        "handed the reader the exact quantity the suppression rule exists to "
        "withhold, just in another notation. Every counts cell now carries its full "
        "2x2 breakdown and the rates it implies.",
        "The learning-curve knee ships with an interval. The knee is a discrete "
        "argmin read off a mean curve, so a bare dashed line at “300 clips” read as a "
        "measurement to the clip when the replicates may have spanned several "
        "schedule steps. Both the knee and the F1 ceiling now carry a 95% percentile "
        "bootstrap over seeds, drawn as a shaded band on the figure, written to "
        "optimal_clips_summary.csv and carried through Prism and the findings text "
        "(where the recommended-budget median gets its own bootstrap over behaviors). "
        "Curves re-rendered from saved CSVs reuse the stored interval and draw no "
        "band at all when there is none, rather than a falsely tight one.",
        "Video-feature value reporting applies a multiplicity correction. The claim "
        "is about a family of behaviors (“video features improved N of M”), so a raw "
        "p at 0.05 across ~45 behaviors buys a couple of expected false positives. "
        "Every behavior now carries a BH-adjusted q_value and a significant_bh flag "
        "for figures to color by; the original per-behavior flag is left untouched "
        "so older runs keep their meaning.",
        "The LOSO figure and Prism export show pooled target-class F1 with a "
        "subject-level bootstrap CI, replacing per-fold mean ± SEM, which loso.py "
        "itself already flagged invalid as an error bar, since folds are neither "
        "equally sized nor independent observations of one quantity. PR-AUC is drawn "
        "without a whisker rather than borrowing F1's interval.",
        "Spatial heatmaps and density analysis plotted the wrong frames. The "
        "Analytics tab rebases bouts to each subject's analysis prechop so latency "
        "and time-bin metrics start at test onset, but pose arrays are never rebased, "
        "they stay indexed by raw video frame. Both spatial views looked bout "
        "positions up using the rebased frames, so every plotted coordinate came from "
        "1000-4160 frames (33-139 s on the project this was found on) before the "
        "behavior happened, smearing every behavior into the same generic "
        "arena-occupancy map. They also re-applied the prechop a second time, "
        "clamping starts and silently dropping bouts. Frames are now mapped back into "
        "video space before any pose lookup.",
        "Renaming a behavior reaches the analytics graphs. Two independent caches "
        "held the old name: the disk analytics cache stores the behavior name on "
        "every row but fingerprints only the data files, and a rename touches "
        "behavior_definitions.yaml alone, so stale rows were replayed verbatim. "
        "Separately, merged external projects were matched to host behaviors by name "
        "only, so a host rename orphaned them. Rows are now relabeled from "
        "behavior_id, and the tab re-reads behavior definitions on refresh.",
        "“Bouts Until Behavior” with “Scale by pre-behavior time” exports what it "
        "graphs. That combination divides each subject's pre-target count by that "
        "subject's own pre-target interval, giving one rate per subject; the Excel "
        "export routed it through the time-binned path, emitting raw unscaled per-bin "
        "counts plus a total column: neither the graphed rate nor the labeled unit. "
        "It now writes one value per subject per behavior. Bar, box and stacked "
        "styles likewise export one value per subject instead of bins, matching the "
        "CSV export and the chart.",
        "New export: per-session {SubjectID}ABELposition.csv for TRACY, with a "
        "selectable track point (any tracked body part, or the centroid) and "
        "session-scoped subject naming that matches the boutframes export. Timestamps "
        "are written at 6 decimals because 4 quantizes 30.000 fps into 30.030 and "
        "trips TRACY's frame-rate cross-check. Boutframes exports now also include "
        "subjects from combined (merged) projects, which were previously dropped.",
        "Temporal Review gained a trace playhead that tracks the video preview, and "
        "per-behavior positive thresholds are read from the behavior's own setting "
        "rather than the global one.",
        "GUI audit pass: readable text and no clipped controls down to 1366x768. The "
        "#546E7A used for secondary and disabled text measured ~2.6:1 on the dark "
        "ground and is replaced throughout; disabled state is restated for every "
        "widget class that carries text; destructive buttons get a real red ground "
        "instead of red text on blue (as low as 1.8:1); matplotlib's navigation "
        "toolbar is themed, having rendered black-on-navy at 1.21:1. Fifteen "
        "top-level tabs needed ~1620 px at the old minimum tab width, so four of them "
        "fell off the bar and were reachable only by chevron, tabs now size to their "
        "labels. Crowded button and control rows wrap onto extra rows instead of "
        "squeezing their labels, and the splash screen scrolls rather than setting a "
        "771 px floor for the whole window.",
        "Documentation consolidated. README.md is the single current document; "
        "readme.txt is now a Windows quickstart that points at it, instead of a "
        "second copy that had drifted. The two Phase-1 design documents in docs/ are "
        "marked historical rather than read as current architecture. The Methods "
        "tab's reference list is pruned to sources ABEL's code actually implements, "
        "and its test now checks that every formula's named source resolves to a real "
        "importable attribute. Eight one-off development scripts have been removed "
        "from the repository.",
        "Fixed a test-suite deadlock. The raw-data confirmation gate called "
        "QMessageBox.exec from the validation GUI's run path with no check for "
        "whether anyone could answer it, so under an offscreen Qt platform, the "
        "headless test suite, the benchmark and validation drivers, it spun a nested "
        "event loop that never returned and “pytest tests/” hung instead of failing. "
        "It now detects a non-interactive platform and proceeds, logging which "
        "projects had unreachable raw data. The hang had been stopping collection "
        "partway and hiding three stale tests, which are also fixed.",
    ]),
    ("0.11.0", "August 16, 2026", [
        "Behaviors that look different but move alike are now separable: every "
        "segment carries a 512-dimensional R3D-18 appearance embedding alongside its "
        "pose and kinematic features. These are ordinary numeric feature columns, so "
        "training, the ablation harness and the validation suite all see them without "
        "special-casing, and they are on by default wherever pixel features are "
        "available. This replaces the post-hoc fusion path, which measured as inert "
        "and has been removed: appearance information now enters before training "
        "rather than being blended onto finished predictions.",
        "Dense temporal traces use the appearance features they were trained on. "
        "Dense inference rebuilds its windows from the frame-level table, which never "
        "contained the segment-level R3D columns, so all 512 were silently filled with "
        "zeros: every trace in the app was scored by a model missing the features it "
        "relied on. Behaviors that pose alone cannot express collapsed outright (EPM "
        "Stretch Attend produced literally no detections), while pose-redundant ones "
        "over-detected, because the appearance features had been suppressing their "
        "false positives. Embeddings are now computed on an anchor grid aligned to the "
        "training stride: so the existing cache is reused rather than re-decoded, and "
        "interpolated onto each window. Direct Use shares this path and was affected "
        "identically. Any dense trace or exported bout set produced since appearance "
        "features were introduced should be regenerated.",
        "A model can no longer learn where its training rows came from. Symmetric "
        "pairwise distances have two possible spellings (``dist_a_to_b`` / "
        "``dist_b_to_a``), and the training set kept whichever one each row arrived "
        "with: so rows imported from another project and rows labeled natively ended "
        "up in different columns, each half-populated with complementary blanks. The "
        "pattern of missing values then encoded provenance, which a tree model will "
        "happily split on; since deployment data all looks like one stratum, a behavior "
        "whose positives lived in the other stratum simply stopped firing. In fear "
        "conditioning this took Explore/Walk from one detection across 426,411 windows "
        "to 25,446, with held-out F1 essentially unchanged (0.973 → 0.971), the score "
        "had been measured entirely inside the stratum deployment never visits. "
        "Distances are now canonicalized both when the training set is written and when "
        "it is loaded, so existing projects repair themselves on the next retrain.",
        "Keypoint-MoSeq syllable discovery, UMAP QC/export, and post-hoc fusion "
        "inference have been removed. The syllable subsystem had become unreachable "
        "from the UI and no longer imported; the fusion path was measured and found to "
        "add nothing over training on appearance features directly. Roughly 4,700 lines "
        "of dead code, one tab, and their dependency requirements are gone, which also "
        "shortens first-run setup.",
        "Targeted clip mining ranks by a learned essence rather than a box of "
        "thresholds. Given exemplar clips, an L1-penalized logistic fit selects a sparse "
        "subset from up to 300 candidate features jointly, against hard negatives drawn "
        "from the background: instead of intersecting per-feature ranges, which failed "
        "whenever the defining combination was not axis-aligned. The displayed criteria "
        "still show the interpretable box; a stateless separation-ranked fallback covers "
        "projects with too few exemplars to fit.",
        "Held-out data no longer leaks back in through temporal-review feedback. "
        "When sessions were unticked in the training selector, any of them that had "
        "been reviewed in the Temporal Review tab still contributed hard-negative and "
        "hard-positive rows, pulled from the segment cache by session name with no "
        "scope check: so the very mice being held out were reintroduced, tuned by the "
        "reviewer's own corrections on those mice. Feedback intervals are now filtered "
        "to the selected sessions before any relabeling or injection runs, and the log "
        "records how many out-of-scope sessions were dropped. Any model trained with a "
        "restricted session set and reviewed feedback should be retrained.",
        "Leave-one-mouse-out CV reports what a manuscript can publish. Alongside the "
        "existing macro numbers it now returns target-class precision, recall and F1 "
        "and pooled PR-AUC: at 3-8 % prevalence a macro average pairs the target's F1 "
        "with a ~0.97 “not this behavior” F1 and puts a ~0.50 floor under a detector "
        "that never fires. The interval to publish is a subject-level bootstrap CI "
        "(2000 replicates resampling mice with replacement, rescoring the pooled "
        "held-out rows), because the animal is the unit of analysis. The per-fold SEM "
        "is retained for the existing figures but explicitly marked invalid as an "
        "error bar: LOSO folds share (N−2)/(N−1) of their training data, and Bengio & "
        "Grandvalet (2004) proved no unbiased estimator of CV variance exists.",
        "Leave-one-mouse-out CV lets you choose the cohort. A picker lists every mouse "
        "with its labeled-window and session counts; an unchecked mouse is dropped from "
        "the analysis entirely: never held out and never trained on, so a broken "
        "camera, a mis-tracked session or an off-protocol subject can be removed "
        "without contaminating any fold's training pool. A restricted run says so on "
        "the figure, in the results panel and in the CSV, which now also carries the "
        "included and excluded subject lists.",
        "Leave-one-mouse-out CV accounts for the folds it could not score. Skipped "
        "folds are recorded with their reason (no target positives in the held-out "
        "mouse, empty pool, no finite scores), the scored/skipped counts travel with "
        "the result, and a run that loses more than a quarter of its folds is flagged, "
        "a mean over surviving folds only is survivorship-biased. A per-subject table "
        "of TP/FP/FN/TN and target-class F1 ships with every run.",
        "Competition / Direct-Use temporal refinement measures each behavior instead of "
        "“any behavior”. In that mode the generic probability column holds the "
        "per-frame maximum across behaviors, so thresholding it emitted a bout wherever "
        "anything was happening: inflating bout counts and collapsing latency toward "
        "zero. Postprocessing now splits the trace into its per-behavior probability "
        "columns and writes one bout set per real behavior, keyed separately so the "
        "Temporal Review session list is unaffected.",
        "Adaptive model complexity is off by default. Validation across 43 behaviors "
        "found no benefit from auto-tuning n_estimators/max_depth (mean ΔF1 −0.005, "
        "improving 7 of 43), so runs are now reproducible at the stated hyperparameters "
        "rather than at whatever the data talked the tuner into.",
        "Spatial heatmaps and density analysis pool mice recorded at different "
        "resolutions correctly. Pose coordinates live in the pixel space of the video "
        "each subject was tracked on, so raw pooling squeezed lower-resolution subjects "
        "into the top-left corner and let higher-resolution subjects overflow the arena. "
        "Every session is now rescaled onto the reference frame (the resolution the "
        "background plate and axes are drawn in), probing the video file when the "
        "manifest has no dimensions. The arena is also drawn at its true aspect ratio "
        "rather than stretched to fill the axes box, which had been making wide, narrow "
        "enclosures look nearly square.",
        "Learning curves report error rates as percentages of the held-out set, with "
        "confidence intervals. Raw confusion counts are dominated by behaviors with "
        "larger held-out sets and by the shifting behavior mix as the clip budget grows; "
        "the per-behavior percentages average fairly. The across-behavior average curve "
        "now also reaches the Prism export: previously the Prism tables carried every "
        "behavior except the pooled line users actually plot, and figures can be "
        "re-rendered from the saved CSVs without retraining.",
        "Rare-behavior discovery gains the pooled, across-model exports the manuscript "
        "asks for: the discovery curve averaged over every project that hunted a rare "
        "behavior, and the human scoring time each strategy costs, minutes to reach a "
        "quality target, minutes to find N confirmed examples including the whole-video "
        "scan arm, and minutes of review to reach the learning-curve knee for a strong "
        "model. Clip length is each project's own median rather than a global constant, "
        "and every table carries N so an arm that reached the target in two projects is "
        "not read as fast.",
    ]),
    ("0.10.0", "July 23, 2026", [
        "Pooled discrimination landscape: the whole run's pairwise-discrimination "
        "result now reads off one two-panel figure instead of a matrix per project "
        "per feature family. Left, every behavior pair of every assay is placed by "
        "how much error pose alone leaves against the share of that error the best "
        "feature family removes, colored by which modality does the work, so the "
        "pairs pose already solves, the pairs a modality rescues, and the pairs that "
        "are still unsolved separate into visible groups. Right, a volcano over every "
        "pair × family sets effect size against reproducibility across seeds, with "
        "both a p<0.05 and a Benjamini-Hochberg 5% FDR line, since a full run tests "
        "40-100 combinations. The per-project matrices remain behind it as per-assay "
        "detail.",
        "Held-out confusion counts as a first-class output: TP / FN / FP per assay "
        "and behavior are now promoted to their own table, figure, Prism export and "
        "plain-language finding. F1 and PR-AUC are the comparable numbers, but counts "
        "are what a reviewer can check against their own scoring, with the counts "
        "taken from the headline cells only (never summed across seeds, which would "
        "advertise an n the study never had) and the “these are windows, not bouts” "
        "caveat carried alongside them.",
        "Behavior rarity and prevalence reporting: validation now measures how rare "
        "each behavior actually is, preferring dense temporal-refinement probability "
        "traces, then bouts, then confirmed labels, and reports which source it used. "
        "Per-session zero-inflation is reported separately from prevalence where the "
        "behavior does occur, so a behavior absent from most sessions is no longer "
        "averaged into looking merely uncommon.",
        "Rare-behavior discovery expanded: effort-to-quality curves, clips-to-target "
        "effort tables, rarity-scaling curves and per-seed replicate Prism exports for "
        "every arm, plus label-coverage reporting against the full window pool (the "
        "behavior grid unioned with the enrichment cache) so a poor join is visible "
        "rather than silently shrinking the analysis.",
        "Refinement evaluability gate: temporal refinement is no longer scored on "
        "held-out sets where the labels are too sparse to score it. Segments are split "
        "into runs of genuinely observed frames, and a set that cannot support the "
        "measurement says so instead of returning bout metrics whose false positives "
        "are interpolation gaps and whose false negatives are label fragmentation.",
        "Validation suite interface rebuilt around its results: every analysis tab is "
        "now settings and a plain-language explanation on the left, figures on the "
        "right, with a scrollable thumbnail grid that fills the pane and re-flows on "
        "resize, and an “Open Data Folder” button that goes straight to the figures, "
        "CSVs and intermediates that tab produced. Forms survive narrow columns and "
        "Windows display scaling rather than clipping their controls.",
        "Prism-ready exports for the scatter analyses: the discrimination landscape "
        "and volcano ship as Multiple-variables tables (one row per point, carrying "
        "its x, y, family, assay, size and significance), and the raw per-seed ROC-AUCs "
        "ship as replicate subcolumns so the paired test can be re-run in Prism rather "
        "than taken on trust. Active-learning, effort-to-quality and rarity curves "
        "likewise export per-seed replicates rather than pre-averaged means.",
        "Paired significance testing unified and corrected: the ablation, video-value "
        "and discrimination analyses now share one paired t-test. Its zero-variance "
        "guard is a tolerance rather than an exact comparison, three identical "
        "differences leave ~1e-18 of floating-point dust, which previously slipped "
        "past the guard and produced p ≈ 1e-33 out of no variance at all.",
        "Prism exports no longer zero a real p-value: the rounding rule that collapses "
        "sub-1e-9 float dust to a clean zero is right for a confidence-interval "
        "half-width and wrong for a p of 9e-10, which was exporting as “0”, a value a "
        "p-value can never take.",
        "Discrimination matrix cells no longer conflate three meanings: a behavior "
        "pair skipped for too few clips is now hatched like any other untrained pair "
        "instead of rendering in the same gray as “already solved by the baseline”, a "
        "reading that is impossible for a pair that was never scored.",
    ]),
    ("0.9.0", "July 21, 2026", [
        "External Validation & Meta-Analysis Suite now ships with ABEL: the "
        "cross-project suite (learning curves, ablation, behavior "
        "discrimination, generalization / human agreement, active learning vs. "
        "random, behaviorscape, video-feature value, throughput) and its "
        "launcher are part of the application rather than a local-only tool, "
        "with its test suite included.",
        "Validation sessions: a run's setup, which projects were loaded, which "
        "behaviors were checked or unchecked, and every project/behavior rename "
        "applied on top: is now saved and reloadable, and each run is filed "
        "inside the session it came from with a frozen copy of that setup. "
        "Everything lives in one workspace folder (default “ABEL Validation” in "
        "your user folder, or set ABEL_VALIDATION_HOME), so results are no "
        "longer scattered next to whichever project happened to be first. "
        "Reloading reports anything that moved, lost its training set, or would "
        "collide by name, and a project on an unmounted drive is kept in the "
        "record rather than quietly erased from it.",
        "Rare-behavior discovery analysis: a new validation arm measures "
        "whether ABEL's clip hunting (essence mining, active learning, UMAP "
        "neighborhoods) actually finds a rare behavior faster than random or "
        "whole-video review, with a cheap up-front rarity + evidence check so a "
        "hunt is never launched on too few confirmed positives, plus "
        "cross-validated enrichment, effort-to-quality curves and rarity "
        "scaling.",
        "Feature-role clustering: a new analysis clusters behaviors by which "
        "feature modality they actually rely on (pose, kinematics, context, "
        "video), reporting each cluster's over-pose ΔF1 so “what kind of "
        "measurement does this behavior need?” has an answer backed by the "
        "ablation numbers.",
        "Prism-ready and meta-summary exports: every validation run now writes "
        "GraphPad-shaped pivots (prism/) and consolidated summary tables "
        "(summary/) automatically, so figures no longer need hand-reformatting "
        "of the tidy results table.",
        "Assay-scoped behaviors in validation: behaviors with the same name in "
        "different assays (EPM “Rear” vs. OFT “Rear”) are never pooled, and the "
        "behaviorscape PERMANOVA is reported as descriptive rather than "
        "inferential where pooling would have been required.",
        "Project and behavior renaming in the validation suite: rename either "
        "for reporting and the new name flows into every figure, table and "
        "export, while lookups on disk keep using the original name, so "
        "matching names across projects merges them in the generalization "
        "figure without touching any project.",
        "Essence Extractor over the shipped feature space: exemplar-driven clip "
        "mining can now range over the same ~1100 extracted features the "
        "classifier consumes, not just the ~30 interpretable clip metrics, with "
        "a contrastive search that picks the features separating exemplars from "
        "the background pool, human-readable criteria labels, and degenerate "
        "features (constant across the fixed window) excluded by construction.",
        "Raw-data availability warning: a project whose videos or pose files "
        "live on an unmounted or unreachable drive now says so when you open a "
        "tab that needs them, and before a long validation run starts, instead "
        "of silently degrading into empty results: once per distinct problem, "
        "app-wide.",
        "Calibration leakage fix: probability calibration can now be fit on a "
        "dedicated split the model was never trained on and that the run is not "
        "scored on. Where a caller supplies that split, calibration is skipped "
        "rather than quietly falling back to the scored split.",
        "Review tab behavior filter no longer polluted by UMAP display labels: "
        "coordinates carrying display names (“A + B” multi-labels, cluster "
        "names, short-name codes) are mapped back to real behavior ids, and "
        "anything that doesn't resolve to one defined behavior lands as "
        "unassigned instead of creating a duplicate filter entry.",
        "Clip-mining and Review fixes: the source-filter button count now "
        "matches the sources actually present, mined clips that are already "
        "reviewed are surfaced when reviewed rows are shown, “no matches” is "
        "distinguished from “all matches hidden by the filter”, and edge-case "
        "candidates selected in Active Learning now land in the Clips tab "
        "visibly instead of looking like a no-op.",
    ]),
    ("0.8.0", "July 16, 2026", [
        "Methods tab: a new project-independent tab documenting ABEL's "
        "statistical procedures for users and reviewers, a References subtab "
        "(the peer-reviewed source justifying each procedure, with links) and a "
        "Formulas subtab (the raw formula ABEL evaluates, each tied to its code), "
        "rendered from a single methods-content source of truth.",
        "Targeted Clip Mining: a new dialog turns each candidate window into "
        "interpretable, physically-meaningful metrics (time in a zone, distance "
        "to a zone, centroid speed, distance traveled, body elongation, …), then "
        "lets you mine every clip whose metrics satisfy user-defined criteria, "
        "and an Essence Extractor that infers those criteria automatically from a "
        "handful of exemplar clips.",
        "Deployment-accurate model evaluation: a new refined-evaluation engine "
        "grades trained models on the bouts the product actually ships (smooth → "
        "threshold → merge close bouts → drop short bouts, using each behavior's "
        "Temporal Review settings) instead of the raw prob ≥ 0.5 cut, reports "
        "held-out refined metrics, and guards against evaluation leakage from the "
        "deploy model.",
        "Automatic temporal-refinement settings: ABEL can now search a grid of "
        "(onset threshold, min bout duration, merge gap) against held-out "
        "probabilities and reviewer labels and suggest the combination that "
        "maximizes event-level bout F1: the same number the Temporal Review tab "
        "and Validation report judge, using shared bout-matching primitives.",
        "Calibrated, cross-run ETAs: a per-project timing profile records the "
        "wall-clock cost of each pipeline phase (Preparing, Training, Scoring, "
        "Evaluating, Benchmarking, …) observed in ANY run, single or batch, "
        "retrain / pipeline / run-model: so a later run of any kind seeds a "
        "calibrated estimate, and batch runs show a whole-run ETA rather than "
        "summed per-phase guesses.",
        "Session types and smarter session selection: sessions now carry an "
        "editable Session Type; a shared 'Choose Sessions' dialog (Active "
        "Learning and Temporal Refinement) filters by type with a 'Check all of "
        "type' button; and ABEL detects duplicate imported sessions and repairs "
        "stale session references.",
        "Removal cascade: deleting sessions or behaviors now prunes every derived "
        "artifact that referenced them: per-session parquet/JSON caches, review "
        "work, and trained-model label references, so inference and analytics "
        "never read orphaned data.",
        "Imported-model label-map consistency: shared target-class resolution "
        "(tolerant of punctuation and case) plus an import-time remap and a repair "
        "pass keep an imported model pointed at the correct target behavior even "
        "when its stored behavior ids differ from the host project's.",
        "Regenerate Missing Clips: Active Learning persists every ranked window "
        "but extracts clips for only a subset; a new Review-tab action "
        "regenerates the missing clips on demand.",
        "Validation platform expansion: additional publication-grade checks "
        "(leave-one-subject-out, held-out leakage guards, model-vs-human "
        "agreement reporting CCC and bias, class discrimination, feature-bucket "
        "coverage), a consolidated suite report, GUI panels, and Prism/CSV export.",
        "Faster XGBoost inference: predictions now run on the CPU via DMatrix so a "
        "GPU-fit booster no longer copies the whole feature matrix host→device on "
        "every call, alongside broader fusion-inference performance work.",
        "Advanced ROI features: freehand polygon ROIs, easier num-animals "
        "editing, and additional per-ROI geometric features computed per tracked "
        "individual.",
        "Spatial analytics: clean backgrounds and manuscript-consistent figures: "
        "Density Analysis and the Spatial Heatmap now build the background by "
        "temporal-median compositing across video frames, so the moving animal is "
        "removed instead of leaving ghost blobs. The Spatial Heatmap caches this "
        "plate with a 'Regenerate BG' button so it isn't rebuilt every render. "
        "The Group Comparison map gains an 'averaging radius' control that pools "
        "each group's density over a wider area, merging small opposite-sign "
        "specks into the surrounding trend. Both tabs gained shared "
        "contrast/brightness/sharpness/blur and custom-image controls and can "
        "reuse each other's exact background, so figures match without re-tuning. "
        "The Spatial Heatmap now draws from the same filtered temporal-review "
        "bouts as the rest of Analytics, fixing behaviors that plotted nothing.",
        "Robustness and internals: input preflight validation fails a "
        "preprocessing run fast with an actionable message; worker errors surface "
        "the exception message first instead of truncating it away; atomic "
        "parquet writes; structured multi-animal label persistence (bulk upsert, "
        "per-window structured labels); active-learning sample weighting with a "
        "GPU-fit fallback; inline UMAP; and substantially expanded test coverage.",
    ]),
    ("0.7.0", "July 1, 2026", [
        "SLEAP import: ABEL now imports SLEAP prediction files (.slp) directly. "
        "Data Import detects a SLEAP pose file, offers to convert it to ABEL's "
        "DLC-style format, and wires the converted per-individual tracks through "
        "the same pipeline used for native DeepLabCut output.",
        "Multi-animal behavior soundboard: the pop-out soundboard now supports "
        "structured multi-animal labeling: pick a behavior, then designate "
        "which animal (solo) or which two animals (social: actor → recipient for "
        "directed interactions, or the pair for mutual ones). A new “Commit” "
        "button persists the clip's collected labels; each label is shown as a "
        "removable chip until committed.",
        "“A mouse is a mouse” pooling: multi-animal labels are keyed to each "
        "animal's own segment with an identity-agnostic behavior label, so "
        "instances pool across animals at training time. Directed social "
        "behaviors label only the actor; mutual behaviors label both animals; "
        "and multiple behaviors on one animal in one window merge into a "
        "co-occurring label instead of being dropped as ambiguous.",
        "Clip identity overlays: multi-animal review clips draw a colored dot "
        "per tracked animal with a legend (using the same palette as the "
        "Identity Map) so reviewers can tell which individual is which. Clips "
        "are now centered on the average centroid over the whole clip, removing "
        "the jitter that occurred when the per-frame centroid was unstable.",
        "Social analytics: new per-dyad interaction summaries (inter-animal "
        "distance, contact time and bouts, approach/advance balance, "
        "orientation) plus a cohort-pooled dominance HMM with a "
        "spatial-displacement dominance score and per-session ranking, surfaced "
        "in the Behavior Analytics tab.",
        "Per-individual context features: in multi-animal projects, context "
        "(ROI/video) features are now computed per tracked individual so each "
        "animal's segments carry their own identity-consistent features.",
        "Freehand polygon ROIs plus easier num-animals editing; the ROI tab "
        "uses the full multi-animal session name for a single shared arena ROI.",
        "Fixes: committed multi-animal soundboard labels now use the resolved "
        "animal id, so they correctly join to their segment features at training "
        "time (previously the raw track id was used and every soundboard label "
        "silently missed the join). Pose/video filename matching no longer "
        "truncates names containing a dotted “mp4/avi/mov/mkv” letter sequence "
        "mid-word. The social advance-fraction metric is no longer diluted by "
        "undetected frames.",
    ]),
    ("0.6.2", "June 30, 2026", [
        "Behavior Grid: the montage now fills all 25 cells when enough bouts "
        "exist. It still places the most confident detections first, but "
        "backfills the remaining cells with the next-strongest bouts instead of "
        "leaving them blank (previously only the top ~40% by probability were "
        "shown, so behaviors with fewer strong detections produced a partly "
        "empty grid).",
        "Behavior Grid: added a “Dot size” control to scale the overlaid "
        "pose-tracking keypoints up or down (0.3×–5×), persisted per project.",
        "Behavior Grid: raised the crop multiplier limit from 3× to 8× for "
        "wider zoom-out (the crop is still capped at the full source frame).",
    ]),
    ("0.6.1", "June 30, 2026", [
        "Baseline import: when a source project's trained models can't be "
        "imported because this project is missing some of the feature columns "
        "they were trained on, the Import Baseline dialog now explains why. A "
        "new “Diagnose models” helper groups the missing columns into families "
        "(e.g. video/optical-flow context, inter-keypoint distances, "
        "oscillation) and gives ordered fixes: most often enabling “Include "
        "video features” and re-extracting so the host produces the same "
        "columns. This clarifies the previously confusing case where the "
        "feature-schema coverage read 100% but models still showed a lower "
        "percentage and were silently skipped.",
        "Remove Sessions now also deletes each removed session's syllable "
        "assignments (derived/syllables/<session>_syllables.npz), which were "
        "previously left orphaned on disk.",
        "Maintenance: corrected the default subject-name extraction tests to "
        "match real separator-delimited filenames, and removed obsolete tests "
        "for the retired temporal-refinement training internals (temporal "
        "refinement is now inference-only).",
    ]),
    ("0.6.0", "June 30, 2026", [
        "Multi-animal tracking: ABEL now loads multi-animal DLC pose files "
        "(CSV or H5), keeping one cleaned track per tracked individual. Data "
        "Import gains a visual Identity Map dialog to assign each tracked "
        "individual to a real subject and to correct identity swaps frame-by-"
        "frame, and those corrections are applied on load so all downstream "
        "features see identity-consistent tracks.",
        "Social features and behaviors: multi-animal projects can extract "
        "inter-animal interaction (social_*) features, and social-behavior "
        "fields now appear in the Behavior tab only when the project tracks "
        "more than one animal. Enabling or disabling social features rebuilds "
        "the pose feature cache; solo single-animal projects are unaffected.",
        "Baseline import (Model Refinement): import another project as a "
        "baseline: a detection summary previews each source behavior with its "
        "importable example count, model coverage, feature-schema coverage, and "
        "whether it matches an existing host behavior. Importing brings over "
        "labeled examples and models, auto-creating matched or new host "
        "behaviors so the merged training set resolves to defined behaviors. "
        "Preview and import run off the UI thread.",
        "Behavior Analytics: ROI zones and inter-keypoint distance measures are "
        "now exposed as synthetic \"pseudo-behavior\" rows alongside scored "
        "behaviors, and short on/off runs are debounced so brief flicker no "
        "longer fragments the analytics.",
        "Smoothing preview now overlays body-part dots and a centroid trail on "
        "the video frame so the effect of smoothing/interpolation settings is "
        "visible directly on the animal.",
        "Distance-feature canonicalization (extends 0.5.2): symmetric pairwise "
        "distance columns (dist_a_to_b / dist_b_to_a) are merged onto a single "
        "canonical sorted name before any statistics are computed, so mixed-"
        "order pose exports no longer leave half-populated \"dead\" distance "
        "columns. The representation cache signature now includes a parquet "
        "footer-statistics digest, and a cache-version bump rebuilds segment "
        "features under the corrected schema.",
        "Added a \"clear feature caches\" option that deletes all generated "
        "feature artefacts so the next run rebuilds every stage from the source "
        "pose/video: the nuclear option when stale caches are suspected.",
        "Validation: positive example bouts are now spread across subjects "
        "using the import manifest's session→subject mapping, giving more "
        "representative validation cells.",
    ]),
    ("0.5.3", "June 26, 2026", [
        "Fixed the Features tab not remembering settings across a project "
        "reload: restoring presets during project load fired change handlers "
        "that overwrote the project's saved settings (most visibly flipping the "
        "\"Include video features\" checkbox back off) before they were read. "
        "Settings writes are now suspended while a project loads.",
    ]),
    ("0.5.2", "June 26, 2026", [
        "Cross-project feature compatibility: pairwise inter-keypoint distance "
        "features (dist_A_to_B) are now named in a canonical, order-independent "
        "way, so two projects with the same keypoints listed in a different DLC "
        "column order produce identical feature columns. This fixes Direct Use "
        "model reuse failing because the projects had mismatched feature sets.",
        "Feature extraction now rebuilds cached pose features when keypoint "
        "renames are applied after a first extraction (previously the rename was "
        "silently ignored and old body-part names persisted), and rebuilds "
        "context features when the ROI configuration changes (previously stale "
        "ROIs were reused). A pose feature-format version forces a one-time "
        "rebuild so existing projects adopt the compatible schema.",
    ]),
    ("0.5.1", "June 26, 2026", [
        "Data Import: new \"Rename Body Parts\" tool to give keypoints new names "
        "of your choosing that propagate to all downstream processing (feature "
        "extraction, context features, trained models). Renames now correctly "
        "invalidate cached features so re-extraction rebuilds under the new "
        "names, and no longer raise a spurious \"keypoints don't match the "
        "project scheme\" warning.",
        "Direct Use: the source model's feature settings, \"Include video "
        "features\" and the per-feature/robustness toggles, now carry over to "
        "the new project, so re-running models keeps the intended video/context "
        "features instead of silently dropping them.",
        "Direct Use: added an adjustable zoom for ROI drawing that persists as "
        "you step through subjects, and tidied the tab into collapsible steps.",
        "Feature extraction: pose, context, and representation inputs are now "
        "pre-built and cached during feature extraction (and reused by Active "
        "Learning) with a clearer progress timeline.",
        "Housekeeping: ignore stray spreadsheet files so they don't clutter the "
        "project.",
    ]),
    ("0.5.0", "June 23, 2026", [
        "First public release of ABEL: Active-learning Behavior Estimation and "
        "Labeling: a local-first desktop app for reproducible, human-in-the-loop "
        "behavior modeling from DLC-tracked rodent videos. Includes the full "
        "pipeline: data import, behavior definition, pose + context feature "
        "extraction, ROI editing, active-learning training and review, temporal "
        "refinement, cross-project model/example reuse, behavior analytics, and "
        "export.",
    ]),
]


def format_changelog() -> str:
    """Render the changelog as a plain-text block for display."""
    lines: list[str] = []
    for version, date, bullets in CHANGELOG:
        header = f"Version {version}   •   {date}"
        lines.append(header)
        lines.append("─" * 72)
        for b in bullets:
            lines.append(f"  • {b}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
