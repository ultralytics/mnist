# AGENTS.md

PyTorch sandbox for small CNNs, MLPs, and pretrained ResNets on MNIST and a few related Ultralytics classification experiments. Standalone scripts, no package, no tests.

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
pip3 install -U -r requirements.txt
python3 train.py # ConvNetb, 20 epochs on the bundled data/MNISTtrain.mat and data/MNISTtest.mat (~35 s/epoch on CPU)
```

- Only `train.py` runs on a clean checkout. `train_sandd.py` (`data/sandd_training_data.mat`), `train_resnet.py` and `detect.py` (local image folders, `pretrainedmodels`), and `train_xview_classes.py` (an `.h5` chip file) need data or packages that are not in the repo.
- CI is only `format.yml` (Ultralytics Actions: Ruff, docformatter, Prettier, codespell, lychee) and `cla.yml`; nothing runs the code.

## Where to look

- `models.py`: every network (`MLP`, `ConvNeta`, `ConvNetb` default, plus `SANDD` and `WAVE2` from the sandd and wave experiments).
- `train.py`: reference loop (`create_batches`, Adam, `patienceStopper`); the other `train_*.py` scripts are adapted copies for other data and models.
- `utils/utils.py`: `create_batches`, `split_data`, `normalize`, `patienceStopper`; `utils/torch_utils.py`: `init_seeds`, `select_device`, `model_info`, `fuse_conv_and_bn`, `load_classifier` (lazy `pretrainedmodels` import); `utils/google_utils.py`: Google Drive and GCS transfers.
- `Dockerfile`: `nvcr.io/nvidia/pytorch:19.08-py3` image for GPU runs of `train_resnet.py`; usage one-liners are in its trailing comments.

## Conventions

- Hyperparameters are local constants in each script's `main()`; `train.py` has no CLI flags. Keep that style rather than adding a config layer.
- Training scripts stay independent; share code through `utils/`, never by importing one script from another.

## Pitfalls

- `train.py` optimizes `BCEWithLogitsLoss` on one-hot targets, but the test loss it prints and passes to `patienceStopper` is `CrossEntropyLoss`.
- `train_xview_classes.py` uses single-dash flags (`-h5_name`, `-resume`); `-resume` has no `type`, so any non-empty value is truthy.
