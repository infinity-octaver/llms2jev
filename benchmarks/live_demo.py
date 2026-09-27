"""Run actual installed-wheel inference for terminal capture on the local MPS device. Warm-
up and model loading are excluded from displayed per-record times, and device
synchronization bounds each measurement. The small workload demonstrates execution
rather than calibrated production quality.
"""
import argparse
import importlib.metadata
import time

import torch
from llms2jev import LLM2Jev, Noul, TransformersRuntime
from refund_workload import PREDICATE, RefundProbeEncoder


# Warm the actual loaded model, then display synchronized per-record timings and unmodified
# measured token usage.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(f"Installed llms2jev {importlib.metadata.version('llms2jev')}", flush=True)
    print("Loading Qwen2.5-0.5B-Instruct / MPS / float32 / thinking off", flush=True)
    with TransformersRuntime(args.model, device="mps", dtype="float32", yes_label="Yes", no_label="No") as runtime:
        bound = LLM2Jev(runtime=runtime, encoder=RefundProbeEncoder()).bind(
            model=runtime.identity.name,
            questions={"refund": Noul(instructions=PREDICATE)},
        )
        print("One warm-up evaluation (excluded from displayed timings)", flush=True)
        bound.evaluate(state="Hello")
        torch.mps.synchronize()
        for message in (
            "The replacement failed. Please return my money.",
            "When will my order arrive?",
            "Please replace the headphones. I do not want a refund.",
        ):
            print(f"\nInput: {message}", flush=True)
            start = time.perf_counter()
            response = bound.evaluate(state=message)
            torch.mps.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            print(f"P(refund): {response.nouls['refund'].noul:.6f} | elapsed: {elapsed:.1f} ms", flush=True)
            print(f"Tokens: input={response.usage.input_tokens}, output={response.usage.output_tokens}", flush=True)
        print("\nCompleted actual local inference. Threshold used: 0.5.", flush=True)
        print("Small demonstration only; probabilities are not calibrated.", flush=True)


if __name__ == "__main__":
    main()
