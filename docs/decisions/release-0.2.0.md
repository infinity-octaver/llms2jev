# Version 0.2.0 release record

This release packages the Python 3.8 component redesign and its behavioral tests.
It preserves the original repository history and the three previously published
release commits through a merge. New commits retain their actual commit times;
existing September 17–20 dates have not been rewritten as evidence of new work.

## Compatibility

Wire question and answer formats remain compatible. Custom Python prompt hooks
now implement `ProbeEncoder.encode(CandidateProbe)` and use `encoder=`.
Distribution policies use `distribution=`. Removed extension names have no aliases.
Python 3.8 uses the pinned older provider range; native tail projection remains
a provider/model capability, not a promise for every supported interpreter.

## Final artifact verification

- Python 3.8.20 and 3.12.7 each passed 135 tests.
- Both environments passed recursive compilation and mypy on 39 source files.
- Hatchling built the wheel from the source distribution; Twine validated both.
- The installed 0.2.0 wheel loaded cached Qwen2.5-0.5B-Instruct weights offline
  on Python 3.8 and returned shipping probability 0.5134675764451417, urgency
  1.2933270161281538, and delivery probability 0.9875683188438416.
  Usage was 740 input tokens and zero output tokens.

README timing plots and video retain their historical 0.1.x labels. This release
does not treat those observations as a newly measured 0.2.0 speedup.
