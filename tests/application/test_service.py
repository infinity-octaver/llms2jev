"""Binding and evaluation-lifetime contracts shared by sync and async services. Tests
observe compilation count, snapshot ownership, configuration capture, lazy streams, and
cancellation using controlled runtime doubles.
"""
import asyncio
import json
import unittest
from unittest.mock import patch

from llms2jev import (
    AsyncLLM2Jev, BinaryScores, BinaryLabels, Choice, StructuredProbeEncoder,
    InvalidRequestError, JevRequest, LLM2Jev, ModelIdentity, ModelNotFoundError,
    Noul, Score, Usage,
)


class RecordingRuntime:
    # Initialize per-test fixture state so call records and configured outputs cannot leak between
    # scenarios.
    def __init__(self, probabilities=None):
        self.probabilities = probabilities
        self.calls = []

    # Provide controlled evidence or an explicit suspension/failure point so the enclosing
    # contract test observes execution ordering.
    def score(self, *, model, prompts):
        self.calls.append((model, prompts))
        return BinaryScores(
            yes_probabilities=self.probabilities or [0.8] * len(prompts),
            usage=Usage(input_tokens=10, output_tokens=0),
        )


class AsyncRecordingRuntime(RecordingRuntime):
    # Provide controlled evidence or an explicit suspension/failure point so the enclosing
    # contract test observes execution ordering.
    async def score(self, *, model, prompts):
        await asyncio.sleep(0)
        return super().score(model=model, prompts=prompts)


# Define a mixed rule layout whose candidate partitions expose ordering and per-family assembly
# mistakes.
def mixed_questions():
    return {
        "department": Choice(criteria={"shipping": None, "billing": None}),
        "urgency": Score(criteria=["Routine", "Urgent"]),
        "delivery": Noul(),
        "refund": Noul(criteria={"true": "Refund requested"}),
    }


class BoundEvaluatorTests(unittest.TestCase):
    # Binding is an optimization of rule lifetime, not an alternate inference or probability
    # algorithm.
    def test_bound_and_dynamic_requests_have_identical_results_and_prompts(self):
        runtime = RecordingRuntime([0.8, 0.2, 0.3, 0.7, 0.9, 0.6, 0.4])
        engine = LLM2Jev(runtime=runtime)
        request = JevRequest(state={"message": "delivery"}, model="fixture", questions=mixed_questions())
        direct = engine.evaluate(request)
        bound = engine.bind(model=request.model, questions=request.questions)
        repeated = bound.evaluate(state=request.state)
        self.assertEqual(direct.to_dict(), repeated.to_dict())
        self.assertEqual(runtime.calls[0], runtime.calls[1])
        self.assertEqual(repeated.nouls["refund"].noul, 0.6)

    # Repeated records reuse one compilation even after the caller mutates the original question
    # containers.
    def test_compiles_rules_once_and_keeps_a_snapshot_across_evaluations(self):
        question = Choice(criteria={"a": {"description": ["original"]}, "b": None})
        questions = {"route": question}
        runtime = RecordingRuntime([0.8, 0.2])
        engine = LLM2Jev(runtime=runtime)
        with patch.object(engine._compiler, 'compile', wraps=engine._compiler.compile) as compiler:
            bound = engine.bind(model="fixture", questions=questions)
            question.criteria["a"]["description"].append("changed")
            questions.clear()
            bound.evaluate(state="first")
            bound.evaluate(state="second")
        self.assertEqual(compiler.call_count, 1)
        self.assertIn("original", runtime.calls[0][1][0][1]["content"])
        self.assertNotIn("changed", runtime.calls[0][1][0][1]["content"])
        self.assertNotEqual(runtime.calls[0][1], runtime.calls[1][1])

    # Candidate count must not multiply mutable copies of a large record or permit encoder-side
    # mutation.
    def test_one_immutable_state_snapshot_is_shared_by_all_candidates(self):
        seen = []
        encoder = StructuredProbeEncoder()

        class InspectingEncoder:
            # Record or synthesize only the prompt behavior needed by this test, leaving model
            # execution outside the fixture.
            def encode(self, question):
                seen.append(question)
                return encoder.encode(question)

        state = {"messages": ["original"]}
        engine = LLM2Jev(runtime=RecordingRuntime(), encoder=InspectingEncoder())
        engine.bind(model="fixture", questions=mixed_questions()).evaluate(state=state)
        self.assertEqual(len(seen), 7)
        self.assertTrue(all(task.context is seen[0].context for task in seen))
        state["messages"].append("changed")
        self.assertEqual(tuple(seen[0].context["messages"]), ("original",))
        with self.assertRaises(TypeError):
            seen[0].context["other"] = "value"

    # Response interpretation must use captured definitions rather than consulting a mutable
    # request after scoring.
    def test_source_mutation_during_scoring_does_not_change_assembly(self):
        request = JevRequest(state="message", model="fixture", questions=mixed_questions())

        class MutatingRuntime(RecordingRuntime):
            # Provide controlled evidence or an explicit suspension/failure point so the enclosing
            # contract test observes execution ordering.
            def score(self, *, model, prompts):
                request.questions.clear()
                return super().score(model=model, prompts=prompts)

        result = LLM2Jev(runtime=MutatingRuntime()).evaluate(request)
        self.assertEqual(set(result.answers), {"department", "urgency", "delivery", "refund"})

    # Executable-rule failures should cost no model work and leave the runtime untouched.
    def test_invalid_rules_fail_before_runtime_call(self):
        runtime = RecordingRuntime()
        engine = LLM2Jev(runtime=runtime)
        for questions in ({}, {"route": Choice(criteria={})}, {"route": Choice(criteria={"a": None})}):
            with self.subTest(questions=questions), self.assertRaises(InvalidRequestError):
                engine.bind(model="fixture", questions=questions)
        self.assertEqual(runtime.calls, [])

    # Input admission and identity checks occur before invoking any scorer with malformed data.
    def test_invalid_state_and_model_fail_before_runtime_call(self):
        runtime = RecordingRuntime()
        engine = LLM2Jev(runtime=runtime)
        bound = engine.bind(model="fixture", questions={"check": Noul()})
        for state in (None, 42, {"value": float("nan")}, [float("inf")]):
            with self.subTest(state=state), self.assertRaises(InvalidRequestError):
                bound.evaluate(state=state)
        with self.assertRaises(InvalidRequestError):
            engine.bind(model=" ", questions={"check": Noul()})
        self.assertEqual(runtime.calls, [])

    # Streaming should consume no unseen records after the first failure and must not prebuffer
    # the source.
    def test_stream_is_lazy_ordered_and_stops_on_error(self):
        consumed = []
        runtime = RecordingRuntime()
        bound = LLM2Jev(runtime=runtime).bind(model="fixture", questions={"check": Noul()})

        # Yield records on demand and record consumption so premature buffering is observable.
        def states():
            for value in ("first", "second", None, "unreachable"):
                consumed.append(value)
                yield value

        stream = bound.iter_evaluate(states())
        self.assertEqual(consumed, [])
        next(stream)
        self.assertEqual(consumed, ["first"])
        next(stream)
        with self.assertRaises(InvalidRequestError):
            next(stream)
        self.assertEqual(consumed, ["first", "second", None])
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual(list(bound.iter_evaluate([])), [])
        with self.assertRaises(ValueError):
            next(bound.iter_evaluate("not a collection of states"))

    # Service configuration changes affect future bindings, not the policy retained by an existing
    # evaluator.
    def test_bound_distribution_policy_is_stable_after_service_reconfiguration(self):
        engine = LLM2Jev(runtime=RecordingRuntime(), distribution=lambda _: (0.7, 0.3))
        bound = engine.bind(model="fixture", questions={"route": Choice(criteria={"a": None, "b": None})})
        engine.distribution = lambda _: (0.1, 0.9)
        self.assertEqual(bound.evaluate(state="message").choices["route"].choice, "a")

    # Strict model names are an explicit policy and must fail before a bound evaluator can score.
    def test_model_identity_is_explicit_and_validated_at_binding(self):
        runtime = RecordingRuntime()
        identity = ModelIdentity(name="physical-model", aliases=["served-model"])
        engine = LLM2Jev(runtime=runtime, model_identity=identity)
        for model in ("physical-model", "served-model"):
            result = engine.bind(model=model, questions={"check": Noul()}).evaluate(state="message")
            self.assertEqual(result.model, model)
        with self.assertRaises(ModelNotFoundError):
            engine.bind(model="unknown", questions={"check": Noul()})
        self.assertEqual(len(runtime.calls), 2)
        # Existing third-party runtimes may still use an arbitrary request label.
        LLM2Jev(runtime=runtime).bind(model="request-label", questions={"check": Noul()})

    # Rendered answer labels must reference the same vocabulary coordinates that the runtime
    # measures.
    def test_default_encoder_adopts_runtime_labels_and_rejects_mismatch(self):
        runtime = RecordingRuntime()
        runtime.labels = BinaryLabels(yes="accept", no="reject")
        LLM2Jev(runtime=runtime).bind(model="fixture", questions={"check": Noul()}).evaluate(state="message")
        self.assertIn("accept, reject", runtime.calls[0][1][0][0]["content"])
        with self.assertRaisesRegex(ValueError, "same binary labels"):
            LLM2Jev(runtime=runtime, encoder=StructuredProbeEncoder()).bind(
                model="fixture", questions={"check": Noul()},
            )

    # Misconfigured plugins must fail before loading or calling expensive inference work.
    def test_invalid_extension_configuration_fails_before_scoring(self):
        runtime = RecordingRuntime()
        for kwargs in ({"encoder": object()}, {"distribution": None}, {"model_identity": "model"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                LLM2Jev(runtime=runtime, **kwargs)
        with self.assertRaises(TypeError):
            StructuredProbeEncoder(labels="yes/no")
        self.assertEqual(runtime.calls, [])

    # Error categories distinguish a bad request from a failure after the runtime has accepted
    # valid input.
    def test_runtime_failures_are_not_input_errors(self):
        runtime = RecordingRuntime([0.5, 0.5])
        with self.assertRaises(ValueError) as caught:
            LLM2Jev(runtime=runtime).bind(model="fixture", questions={"check": Noul()}).evaluate(state="x")
        self.assertNotIsInstance(caught.exception, InvalidRequestError)

    # Editing a prior response's nested rubric must not contaminate later evaluations of the same
    # binding.
    def test_legend_export_does_not_mutate_bound_rules(self):
        bound = LLM2Jev(runtime=RecordingRuntime()).bind(
            model="fixture", questions={"score": Score(criteria=[{"label": ["low"]}, "high"])},
        )
        first = bound.evaluate(state="a")
        first.scores["score"].legend[0]["label"].append("changed")
        second = bound.evaluate(state="b")
        self.assertEqual(second.scores["score"].legend[0], {"label": ["low"]})


class AsyncEvaluatorTests(unittest.IsolatedAsyncioTestCase):
    # Execution scheduling may differ, but sync and async services must produce the same encoded
    # task and answers.
    async def test_sync_and_async_share_prompt_and_answer_semantics(self):
        sync_runtime = RecordingRuntime()
        async_runtime = AsyncRecordingRuntime()
        request = JevRequest(state="message", model="fixture", questions=mixed_questions())
        expected = LLM2Jev(runtime=sync_runtime).evaluate(request)
        actual = await AsyncLLM2Jev(runtime=async_runtime).evaluate(request)
        self.assertEqual(actual.to_dict(), expected.to_dict())
        self.assertEqual(async_runtime.calls, sync_runtime.calls)

    # A suspended evaluation must remain isolated from concurrent changes to the caller's original
    # request.
    async def test_mutation_while_awaiting_does_not_affect_prepared_request(self):
        started, finish = asyncio.Event(), asyncio.Event()

        class WaitingRuntime(AsyncRecordingRuntime):
            # Provide controlled evidence or an explicit suspension/failure point so the enclosing
            # contract test observes execution ordering.
            async def score(self, *, model, prompts):
                started.set()
                await finish.wait()
                return await super().score(model=model, prompts=prompts)

        request = JevRequest(state={"message": ["first"]}, model="fixture", questions=mixed_questions())
        runtime = WaitingRuntime()
        task = asyncio.create_task(AsyncLLM2Jev(runtime=runtime).evaluate(request))
        await asyncio.wait_for(started.wait(), timeout=1)
        request.state["message"].append("changed")
        request.questions.clear()
        finish.set()
        result = await asyncio.wait_for(task, timeout=1)
        self.assertEqual(len(result.answers), 4)
        self.assertNotIn("changed", runtime.calls[0][1][0][1]["content"])

    # Cancelling a borrowed evaluator must not destroy a runtime owned by its application.
    async def test_cancellation_does_not_close_shared_runtime(self):
        started = asyncio.Event()

        class WaitingRuntime:
            closed = False

            # Provide controlled evidence or an explicit suspension/failure point so the enclosing
            # contract test observes execution ordering.
            async def score(self, *, model, prompts):
                started.set()
                await asyncio.Event().wait()

            # Expose the fixture cleanup event so the test can distinguish borrowed evaluation
            # from owned resource shutdown.
            def close(self):
                self.closed = True

        runtime = WaitingRuntime()
        bound = AsyncLLM2Jev(runtime=runtime).bind(model="fixture", questions={"check": Noul()})
        task = asyncio.create_task(bound.evaluate(state="message"))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(runtime.closed)

    # Both iterable protocols are consumed sequentially, and raw strings are rejected as
    # accidental record streams.
    async def test_async_stream_accepts_sync_and_async_inputs(self):
        runtime = AsyncRecordingRuntime()
        bound = AsyncLLM2Jev(runtime=runtime).bind(model="fixture", questions={"check": Noul()})

        # Offer asynchronous records one at a time to verify sequential consumption without task
        # fan-out.
        async def source():
            yield "first"
            yield "second"

        for states in (["first", "second"], source()):
            values = [result.nouls["check"].noul async for result in bound.iter_evaluate(states)]
            self.assertEqual(values, [0.8, 0.8])
        with self.assertRaises(ValueError):
            await bound.iter_evaluate("text").__anext__()


class SerializationContractTests(unittest.TestCase):
    # Machine output retains small masses that display rounding would erase or make fail unit-sum
    # checks.
    def test_lossless_json_preserves_small_probabilities_and_distribution_sum(self):
        from llms2jev import ChoiceAnswer, JevResponse, NoulAnswer
        response = JevResponse(model="fixture", usage=Usage(), answers={
            "route": ChoiceAnswer(choice="a", confidence=0, probabilities={"a": 1/3, "b": 1/3, "c": 1/3}),
            "check": NoulAnswer(noul=0.004),
        })
        decoded = json.loads(response.to_json(indent=2))
        self.assertEqual(decoded, response.to_dict())
        self.assertEqual(sum(decoded["answers"]["route"]["probabilities"].values()), 1.0)
        self.assertEqual(json.loads(response.json)["answers"]["check"]["noul"], 0.0)

    # Every public content boundary rejects non-finite nested values before JSON output becomes
    # invalid.
    def test_finite_json_validation_and_valid_serialization_at_all_content_entries(self):
        factories = (
            lambda value: JevRequest(state=value, model="m", questions={"q": Noul()}),
            lambda value: Choice(instructions=value, criteria={"a": None, "b": None}),
            lambda value: Score(criteria=[value, "high"]),
            lambda value: Noul(criteria={"true": value}),
        )
        for factory in factories:
            json.dumps(factory({"value": 1.5}).to_dict(), allow_nan=False)
            for invalid in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(factory=factory, invalid=invalid), self.assertRaises(ValueError):
                    factory({"value": invalid})

    # Ordinal meaning requires stable sequence positions, not mapping keys, set order, or one-shot
    # iterators.
    def test_score_rejects_unordered_and_non_sequence_rubrics(self):
        for invalid in ({"low": "routine", "high": "urgent"}, {"low", "high"}, iter(["low", "high"]), b"low"):
            with self.subTest(criteria=invalid), self.assertRaises(ValueError):
                Score(criteria=invalid)
        self.assertEqual(Score(criteria=("low", "high")).to_dict()["criteria"], ["low", "high"])

    # Domain storage and exported JSON must both be detached from mutable caller containers.
    def test_constructor_and_exports_do_not_alias_original_json(self):
        source = {"messages": ["first"]}
        request = JevRequest(state=source, model="fixture", questions={"q": Noul(instructions=source)})
        source["messages"].append("changed")
        exported = request.to_dict()
        exported["state"]["messages"].append("exported")
        exported["questions"]["q"]["instructions"]["messages"].append("exported")
        self.assertEqual(request.state, {"messages": ["first"]})
        self.assertEqual(request.questions["q"].instructions, {"messages": ["first"]})

    # Metadata errors are rejected at construction so later routing and token scoring cannot
    # interpret malformed labels.
    def test_label_and_identity_validation(self):
        for kwargs in ({"yes": ""}, {"yes": "same", "no": "same"}, {"no": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BinaryLabels(**kwargs)
        for kwargs in ({"name": ""}, {"name": "m", "aliases": "alias"}, {"name": "m", "aliases": [""]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ModelIdentity(**kwargs)
