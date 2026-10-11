# Corrected online execution

The research method is frozen in `configs/online-rloo-semantic-v2.json`. The
initial adapter is the corrected full-human SFT endpoint, not the synthetic
optimizer-resume diagnostic endpoint. Historical v1 update bundles remain held.

Round zero has 128 original sampled actions. Their downloaded archive is bound
in `reports/semantic-online-round000-sampling-complete-v2.json`; the earlier
49-row backup is an exact prefix. The semantic reward runner verifies requested
identities, prompt and completion token IDs, corrected source manifests, semantic
review evidence and construction records before assigning execution rewards.
Reward counts are training signals, not validation efficacy.

`prepare_semantic_online_update.py` packages separate RLOO and success-NLL
requests after a complete reward batch. Both start with fresh AdamW state at the
same corrected adapter. The original numerical trainer and helper files remain
unchanged. The runtime wrapper validates corrected semantic provenance before
calling that trainer. Historical rewards fail this check.

The paired initial-update launcher uses fresh Python subprocesses, sequentially,
on the existing A100 with the pinned environment. The kernel is restarted only
after completed sampling is downloaded and archived. Inputs are uploaded as a
hash-bound archive. Each branch verifies its completion-file hashes, creates a
separate result archive and retains its entire working directory before starting
the next branch. A detached worker avoids coupling optimizer execution to the
client websocket. It does not automatically retry training.

The initial working directory is `/content/icips-online-update`. Completed
branches are retained at `/content/semantic-online-round000-rloo` and
`/content/semantic-online-round000-success_nll`. The worker log and archive
receipts are under `/content/icips-semantic-initial-updates`. Existing working or
retained state causes rejection, including after a failed subprocess. Inspect
the worker log, process and completion artifacts before any recovery action.
Colab's CLI IDLE label reflects local client state and does not establish that a
kernel or detached process stopped. Never resample or restart based on that label
or a client timeout alone.

Three subprocess/archive tests establish branch isolation, byte-preserving
refusal to repeat completed work, failed-state preservation and request-tamper
rejection. Together with the existing semantic provenance and judge tests, 22
targeted tests pass. These CPU tests do not establish GPU update completion.
Downloaded GPU results still require the unchanged checkpoint and optimizer
verifiers, matched initial log-probability checks and W&B archival. The later-round exporter and sampling preparer now enforce corrected protocol and preceding-checkpoint bindings; actual wrong-round and wrong-adapter fixtures reject before output creation. The next sampler runs in a detached process, preserves the complete preceding sampling root, and refuses repeated launches through an exclusive per-round log. Later-round optimizer execution still requires packaging and verification of each new reward batch.
