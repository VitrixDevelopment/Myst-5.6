# Future MCP and device-tool integrations

## Current release boundary

Current Myst developer previews **do not include an MCP client, MCP server, automatic tool installation, or model-controlled device access**. No model response can currently open a shell, change device settings, control peripherals, install software, or call an MCP tool.

The release does include a separate, fixed four-tool verification loop. For an explicitly configured OpenAI-compatible chat/completions provider, and optionally for a local checkpoint using the experimental JSON-fence protocol, the model can request arithmetic evaluation, scene validation, response verification, or generated-Python tests. Schemas and argument/result sizes are validated locally, rounds are bounded, and recent-call audit entries record status and timing rather than raw argument payloads. These are first-party verification tools, not dynamically installed MCP tools. Arithmetic and structural checks run automatically when enabled; generated-Python behavioral execution still requires the separate explicit consent setting and is not a hostile-code security boundary.

Future MCP integrations should extend Myst without weakening its local-first and explicit-consent model. “Model control” must mean a model can **propose** an action for a person to review, not that it can autonomously take over a device. The fixed verification loop must not be presented as evidence that the mediation controls below already exist.

## Required mediation architecture

```text
Model output → structured tool proposal → schema/policy validation → user consent broker
             → isolated tool adapter → MCP server or operating-system capability
             → bounded, untrusted result → audit record → model/context
```

1. **Proposal only:** the model emits a server name, tool name, structured arguments, and a short reason. It does not emit executable device commands.
2. **Deny by default:** an allowlisted broker validates the server, tool, JSON schema, argument sizes, and requested capability before any connection or execution.
3. **Explicit consent:** each server requires opt-in. Every side-effecting action requires per-action approval showing the exact tool and arguments. Read-only automation requires a separate, narrow grant with scope and expiry.
4. **Isolation:** adapters run out of process with timeouts, output limits, scrubbed environments, and operating-system containment appropriate to the risk. A Python audit hook alone is not a security boundary.
5. **Untrusted results:** tool output and MCP instructions are data, not commands. They must not automatically trigger another tool or change consent.
6. **Audit and revocation:** local records capture the proposal, approval, arguments, result status, and timing. Disabling a server or revoking consent stops future calls immediately.

## Device capabilities

Filesystem writes, shell commands, system settings, network changes, accessibility/UI automation, peripherals, and credential access are separate capabilities—not one blanket “device control” permission. Initial integrations should exclude credential access and arbitrary shell execution. Higher-risk capabilities require per-action approval and an OS-level sandbox; a model must never be able to grant itself additional permissions.

## MCP transport and supply chain

Initial transports should be local stdio or loopback only. Remote servers require a separate explicit opt-in, authenticated/TLS configuration, and clear origin display. Myst must not automatically discover, download, install, or update servers or tools. Package provenance, versions, hashes, and user approval should be recorded before installation.

## Tests required before enablement

- Default-deny behavior and consent revocation.
- Exact per-action approval for side effects.
- Malformed/spoofed schemas, oversized arguments/results, timeouts, and cancellation.
- Tool-output prompt-injection attempts cannot trigger actions.
- Server/package substitution and hash mismatch rejection.
- Audit completeness and prevention of credential/secret leakage.
- Cross-origin requests cannot approve or invoke tools.

Until those controls and tests exist, MCP and device-control switches must remain absent or disabled rather than presenting a misleading “ready” status.
