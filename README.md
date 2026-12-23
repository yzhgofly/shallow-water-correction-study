# Conservative shallow-water forecast corrections

Simulation results and reproducibility code for comparing amplitude, timing and withholding of a projected output correction. There are no laboratory observations or personal records in this release. All reference depths come from computational fluid dynamics simulations.

## Fast replay

Use a remote Linux environment with Python 3.11, NumPy 2.x and the standard library. Run `python replay.py` from the repository root. This verifies the HLL/LLF decisions from the stored development losses and neighbor order and checks the new-cohort Roe scores against the published rows. Test labels are used only to evaluate the stored choices. This is a numerical replay, not retraining. No network connection is needed by the script.

## Files and units

All variables are nondimensional. The unit periodic square has base depth and gravity one. Time per reported interval is 0.56/48. Each percentage is a reduction relative to the indicated comparator. A positive percentage favors the method. Difference intervals in the tables use method minus comparator. Each trajectory has four model seeds. Bootstraps resample trajectories, not times or seeds.

| Folder under tables | Interpretation |
| --- | --- |
| stats, compare, holdout, invariance | Initial LLF simulations, history controls, correction ablations and diagnostics. The holdout table compares 384 additional cases. |
| cross | First reference change, with 48 direction fits and 96 evaluation cases. Prefixes on scale, bands and local denote the calibration solver. |
| transfer | Previously unseen shapes and output schedules. blind96 is HLL and low96 is LLF. These cases subsequently serve as risk development examples. |
| guard | 120 cases with a frozen step-20 rule at step 30. |
| long | Separate 96 cases with horizon-specific development losses used at steps 20, 30 and 40. |
| roe | Frozen application to a third reference. The paired cohort is the same 96 cases as long. Fresh designates another 96. Never count the paired fields twice. |

In guard and long each seed has one NPZ. The first axis indexes horizons (2, 5, 10, 20, 30 in guard and 20, 30, 40 in long). The actual array then indexes test case, fraction of prior update (0, 1/4, 1/2, 3/4, 1), and metric (HLL field, HLL peak, LLF field, LLF peak). dev stores development losses, ids contains the order of development cases for each query, and guard stores the selected index. Drift and bottom store relative mass error and minimum depth. For long the groups are annulus, rotated rectangle, Gaussian mound, slotted disk, diamond and two disks in blocks of 16. For guard the same groups occur in blocks of 20.

In roe/losses.npz the roe array indexes seed, time, trajectory, action, then relative field error, absolute peak error and signed peak bias. The first 96 trajectories are paired, the second 96 fresh. coarse contains paired historical scores for the two development schemes, subset the 12 higher-resolution checks. The archive also contains decisions and drift. effects.csv reports each cohort separately. paired.csv compares the safeguard to each alternative within each cohort. joint.csv combines three references only for the paired cases. In joint.csv worst_field denotes the mean over cases of the largest seed-averaged field error across references.

## From simulation to scores

The source files preserve their remote runtime checks. The Colab programs use /content and the early Kaggle scripts expect /kaggle/input and /kaggle/working. They are not local entry points. In code/early the job order starts with rusanov and challenge, then weights, history and duplicate. newtest, stats, compare, phase, confirm and holdout produce the early ablations. refine produces 48- and 96-grid reference solutions and cross the matched evaluation. blind generates the four transfer families. The early transfer prototype is superseded by code/transfer/research.py. Run checks.py then joint.py for the diagnostics. The extended workflows are code/risk (simulate, predict, report, diagnostic, long_sim, long_predict, long_report, contrast, controller) and code/roe (freeze, roe, score).

For full regeneration, create inputs.zip with blind96.npy and low96.npy from blind, hll48.npy from refine, four fits JSON files from cross, and the history job's operators.py and four raw FNO checkpoints and normalization files. The history job writes the operator source into its temporary directory, so retain that file or use the identical embedded OPS string. For the risk stage add frozen.zip with the operator and checkpoints, transfer blindfits, gains, metrics and policy_linear5 files. For the Roe stage bundle.zip contains blind96.npy, hll48.npy, operators.py, the four raw two-frame weights and normalization files, four blindfits and gains files, and the four long NPZ files. Rebuilding weights requires retraining or the separate author-supplied checkpoint files. This public release excludes serialized model weights, raw movie arrays and private service metadata. A new training run may differ with hardware. The score replay needs none of these files.

The simulation scripts implement periodic LLF, HLL and Roe discretizations separately. The Roe code is an original implementation. Grid sensitivity on a subset does not establish convergence. The data do not certify a universal safety guarantee.

## Provenance

OpenAI Codex assisted with study design, code, analysis and documentation. Earlier code also involved Google Antigravity (Gemini). Cite the versioned dataset and identify the commit when reusing numerical results.