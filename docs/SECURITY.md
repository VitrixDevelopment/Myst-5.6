# Security and privacy

## Local operation

- The API binds to `127.0.0.1` by default. Use `0.0.0.0` only on a trusted network or behind an authenticated proxy.
- No telemetry, accounts, cloud inference by default, or automatic weight downloads are used. An optional OpenAI-compatible provider is contacted only after explicit configuration.
- Optional FineWeb-Edu training is explicitly configured and requires network access to stream records from Hugging Face; it is not a silent background download. No corpus JSONL/token pack is created by that path.
- Conversations and settings are stored locally in SQLite under the Myst state directory.
- Cross-origin write requests are rejected unless the origin matches the local host or an explicit `MYST_ALLOWED_ORIGINS` entry. Only expose the server on networks you trust.
- Checkpoints use safetensors and loaders use `trust_remote_code=False`. Optimizer resume state is a local PyTorch file; only resume runs you created or trust.
- Training data collection requires explicit license acceptance. Secret-pattern matches are skipped, but this is not a complete DLP scanner.
- The desktop shell uses the OS webview rather than bundling a browser.

## Optional model providers and credentials

Prompts, conversation history, and tool results are sent to an explicitly configured OpenAI-compatible chat/completions provider. Remote providers require HTTPS; plain HTTP is limited to loopback. The connection test makes a real minimal request and may incur provider charges. Compatibility is limited to that HTTP/JSON/SSE contract, not every proprietary model API.

Provider configuration is held in a separate `provider_state` SQLite row. API keys are omitted from browser API responses, preserved when later updates omit the key field, and redacted from provider errors. They are **not encrypted at rest by Myst**: no OS keychain, DPAPI, or other credential vault is currently used. On POSIX, Myst sets the state directory to mode `0700` and the database to `0600`. On Windows, protection depends on the OS user-profile ACL and any full-disk encryption; this application does not establish or verify a separate credential ACL. Use a dedicated OS account, protect the state directory, and clear saved keys when they are no longer needed.

## Model output and generated Python

Model output is displayed as text/Markdown. Scene output is normalized data, not executable JavaScript. Generated Python behavioral execution is **off by default** and requires the explicit `generated_python_consent` setting; static checks still run without consent.

When enabled, generated tests run in a separate restricted subprocess with static AST checks, allowlisted module views, an audit hook, approved-code-only execution, a scrubbed environment, timeouts, RSS polling, and parent-enforced output limits. POSIX adds OS resource limits. These layers reduce accidental impact but do **not** make hostile code safe:

- Python audit hooks and static filters are not a complete operating-system sandbox.
- Windows does not receive the same rlimits or process-tree containment as POSIX.
- Resource limits can terminate a test, but cannot prove that a response is correct or safe.
- Enabling consent applies to new requests; review generated code and disable the option when it is not needed.

The portable Windows executable reports generated behavioral checks as `unverified` unless a compatible Python 3.11 runtime is configured with `MYST_PYTHON` or available beside the executable. First-party arithmetic and scene checks do not need that external runtime.

Benchmark evaluation does not execute generated code. Add a separately designed, operating-system-level isolated benchmark sandbox before running untrusted execution-based coding benchmarks.

## MCP and device access

This release has no MCP execution or model-controlled device access. Its fixed arithmetic, scene, response-verification, and consent-gated Python tools are local verification features, not MCP adapters; they expose no shell, filesystem, credential, or device capability. Future MCP tools must use the deny-by-default mediation design in [MCP.md](MCP.md): structured proposals, server allowlists, schema validation, per-action approval for side effects, isolated adapters, bounded/untrusted results, and audit logs. Model output must never install servers, expand its own permissions, or silently control a device.

## Automatic training

Auto-training is off by default and requires both its enable switch and separate explicit consent, a prepared local recipe, and platform resource/idle checks. It never silently downloads a curriculum or replaces the active chat model. Candidate checkpoints require review before promotion.
