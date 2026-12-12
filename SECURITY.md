# Safe execution

The manuscript checker, binary replay and default 35B record check read data only. They require no cloud credentials, GPU access or generated Python execution.

Store credentials, private archives and checkpoints outside the checkout. Check the staged files before every push. Git ignore rules cover only common filenames and do not protect files already tracked.

Run public contributions on disposable GitHub-hosted runners. Keep shared research machines, internal networks and credentials out of these jobs.

## Grading generated programs

Treat model answers as untrusted. Keep them inside the supplied WebAssembly grader. Never run decoded answers in a host Python interpreter. Use a disposable, unprivileged environment without credentials or access to sensitive directories. The guest receives a read-only Python library, fixed environment variables, and limits on memory, execution and output.

Use [the pinned runtime installer](benchmarks/rival_update/README.md#regrade-the-archived-35b-answers) in a fresh directory. It verifies the archive before unpacking. The grader also checks the runtime files, tokenizer and test cases. Stop if a check fails.

## Models and historical runs

Use the listed model revisions and a fresh environment. Only resume a training checkpoint that you created or verified. Keep historical workspaces private and writable only by you. Some optional historical runners import code from specific archives whose contents are checked against the registered digests. The public result checks work without those archives.

## Reporting a concern

Send the affected version, filename and a minimal description to the contact listed in [LICENSE](LICENSE). Omit credentials, private fixtures and confidential logs.
