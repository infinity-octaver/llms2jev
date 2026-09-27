"""Request-envelope validation and ownership without scoring side effects.

The envelope accepts JSON documents and already-typed questions. Tests keep
model spelling, Unicode identifiers, and caller-owned containers observable so
that convenience serialization cannot silently normalize application inputs.
"""
import json
import unittest

from llms2jev import Choice, JevRequest, Noul, Score


class RequestEnvelopeContracts(unittest.TestCase):
    # A mixed request keeps question order and can be consumed by a standard JSON reader.
    def test_mixed_definitions_cross_the_json_boundary_with_original_identifiers(self):
        questions = {
            'queue-\u2713': Choice(criteria={'review': None, 'archive': 'closed'}),
            'priority': Score(criteria=['defer', 'inspect']),
            'eligible': Noul(criteria={'true': ['approved']}),
        }
        request = JevRequest(state=('record-7', {'closed': False}), model='model/v2', questions=questions)
        wire = json.loads(json.dumps(request.to_dict()))
        self.assertEqual(wire['state'], ['record-7', {'closed': False}])
        self.assertEqual(wire['model'], 'model/v2')
        self.assertEqual(list(wire['questions']), ['queue-\u2713', 'priority', 'eligible'])
        self.assertEqual([entry['type'] for entry in wire['questions'].values()], ['choice', 'score', 'noul'])
        self.assertEqual(wire['questions']['eligible']['criteria'], {'true': ['approved']})

    # The request owns its envelope and state, while question instances remain typed domain values.
    def test_input_and_question_mapping_mutation_do_not_change_a_captured_request(self):
        state = {'records': [{'id': 'record-7'}]}
        question = Noul(instructions='Requires review?')
        questions = {'review': question}
        request = JevRequest(state=state, model=' model/v2 ', questions=questions)
        state['records'].clear()
        questions.clear()
        exported = request.to_dict()
        exported['state']['records'][0]['id'] = 'overwritten'
        self.assertEqual(request.state, {'records': [{'id': 'record-7'}]})
        self.assertIs(request.questions['review'], question)
        self.assertEqual(request.model, ' model/v2 ')

    # Empty document containers are legitimate records; empty envelopes are not requests.
    def test_document_roots_and_invalid_envelope_fields_have_distinct_contracts(self):
        for state in ('', [], {}, ['event']):
            self.assertEqual(JevRequest(state=state, model='fixture', questions={'q': Noul()}).state, state)
        valid = dict(state='event', model='fixture', questions={'q': Noul()})
        invalid = (
            ('state', None), ('state', 0), ('state', {'bad': float('inf')}),
            ('model', ''), ('model', '\t'), ('model', 3),
            ('questions', {}), ('questions', {'': Noul()}), ('questions', {0: Noul()}),
            ('questions', {'q': {'type': 'noul'}}),
        )
        for field, value in invalid:
            with self.subTest(field=field, value_type=type(value).__name__), self.assertRaises(ValueError):
                JevRequest(**dict(valid, **{field: value}))
