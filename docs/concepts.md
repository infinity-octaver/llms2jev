# Protocol and probability semantics

A request contains `state`, `model`, and a non-empty `questions` mapping. State and descriptions are strings, JSON objects, or JSON arrays with finite nested JSON values. Each question is independent; sharing state does not create dependencies or enforce consistency between answers.

```json
{
  "state": "My package has not arrived.",
  "model": "local-model",
  "questions": {
    "department": {
      "type": "choice",
      "criteria": {"shipping": "Delivery", "billing": "Payments"}
    },
    "urgency": {"type": "score", "criteria": ["Routine", "Urgent"]},
    "delivery": {"type": "noul", "instructions": "Is this a delivery issue?"}
  }
}
```

This compiles to five candidates in question and criterion order. Given synthetic binary probabilities `[0.8, 0.2, 0.3, 0.7, 0.9]`, the mathematical response is:

```json
{
  "model": "local-model",
  "answers": {
    "department": {
      "type": "choice", "choice": "shipping", "confidence": 0.6,
      "probabilities": {"shipping": 0.8, "billing": 0.2}
    },
    "urgency": {
      "type": "score", "score": 0.7, "confidence": 0.4,
      "legend": {"0": "Routine", "1": "Urgent"},
      "probabilities": {"0": 0.3, "1": 0.7}
    },
    "delivery": {"type": "noul", "noul": 0.9}
  },
  "usage": {"input_tokens": null, "output_tokens": null}
}
```

Full-precision floating-point output may contain the usual binary floating-point representation differences. These values are illustrative fixtures, not model results. Transformers reports zero output tokens. Ollama requests one token per candidate and reports the actual generated count; unknown usage remains null.

## Binary normalization

For each candidate, q = softmax([logit_no, logit_yes])[1]. This conditions on the two selected tokens; it does not preserve their total probability mass within the full model vocabulary.

For Choice and Score, p_i = q_i / sum(q). An all-zero vector becomes uniform. Choice selects the first maximum in input order. Score computes sum(i * p_i), treating levels 0 through n-1 as equally spaced. Both report confidence = (n * max(p_i) - 1) / (n - 1).

Noul without criteria uses one true candidate and returns q_true. Non-empty criteria always create true and false candidates, even when one description is omitted or null. It returns q_true / (q_true + q_false), with 0.5 for an all-zero pair. An empty criteria object uses the single-candidate path.

## Validation and serialization

Executable Choice requires at least two candidates. Score requires an ordered sequence of 2–10 levels; the HTTP representation is an array. Non-finite JSON values are rejected. Invalid executable rules fail before scoring. Low-level Choice construction and serialization may represent fewer candidates, but those objects cannot be evaluated.

HTTP uses `to_dict()`. For Python machine output use `to_json()`; the established `.json` property is a rounded display and does not guarantee distribution invariants after parsing.

Jev-style field names and behavior are the local compatibility target. This repository does not establish full conformance to an external Jev implementation. Changes to prompt layout need workload evaluation rather than being treated as wire-format requirements.
