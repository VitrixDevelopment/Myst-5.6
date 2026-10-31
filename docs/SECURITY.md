# Security and privacy

- The API binds to `127.0.0.1` by default. Use `0.0.0.0` only on a trusted network or behind an authenticated proxy.
- No telemetry, accounts, cloud inference or automatic weight downloads.
- Conversations and settings are stored locally in SQLite under the Myst state directory.
- Cross-origin write requests are rejected unless the origin matches the local host or an explicit allowlist.
- Model output is displayed as text/markdown and never executed automatically.
- Checkpoints use safetensors. Optimizer resume state is a local PyTorch file; only resume runs you created/trust.
- Training data collection requires explicit license acceptance. Secret-pattern matches are skipped, but this is not a complete DLP scanner.
- The desktop shell uses the OS webview rather than bundling a browser.
- Evaluation does not run generated code. Add an isolated sandbox before execution-based coding benchmarks.
