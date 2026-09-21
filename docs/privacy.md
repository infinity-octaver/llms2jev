# Content privacy

The use case is a service evaluating private business rules against customer records. Rendering needs both values, but routine diagnostics and public error responses do not.

## Implemented boundaries

- Domain questions and requests exclude rules and state from dataclass representations.
- Candidate plans, prepared evaluations, and bound evaluators exclude content, rendered messages, and extension objects from representations.
- The System One route suppresses raw framework validation payloads and returns fixed model/execution error messages. Runtime exceptions are handled without forwarding their traceback to the ASGI server, including when a host app enables debug mode.
- Ollama protocol errors do not interpolate upstream error bodies. The adapter does not log requests or responses.
- HTTP route registration scopes validation sanitization to the System One route; it does not replace another application's global exception handlers.

These boundaries are covered by sentinel-content tests. They reduce accidental disclosure; they are not an isolation mechanism for hostile code inside the Python process.

## Explicit data access

`JevRequest.to_dict()`, custom renderers, runtime request messages, and direct attribute access intentionally expose data to the application and scoring provider. `ScoreAnswer.legend` includes supplied rubric descriptions as part of the established response contract. Choice identifiers and model labels are also public response fields. Do not put secrets in those fields when clients are not entitled to receive them.

The bundled renderer is distributed Python source and is inspectable. Private production rendering policies should be supplied through `ProbeEncoder` from deployment-controlled code or configuration, outside this repository. Do not commit production prompts, request dumps, or credentials. Rewriting Git history or obscuring source cannot provide runtime confidentiality.

Python callers still receive native runtime/network errors for programmatic handling. Those exception objects may retain requests or responses; avoid logging their bodies, local variables, or chained traceback details. Proxies, external model servers, third-party extensions, and application instrumentation have their own retention policies. The library does not configure them.

## CLI and MCP clients

Successful decision responses are deliberately returned on CLI stdout and in MCP
tool results. Service keys are sent only in the HTTP Authorization header, URLs
cannot embed credentials, and redirects are not followed. HTTP failure messages
omit response bodies and request content. MCP argument-validation failures are
converted to a generic schema error before SDK logging can echo arguments. Avoid
logging CLI request files or MCP tool arguments in the surrounding host.
