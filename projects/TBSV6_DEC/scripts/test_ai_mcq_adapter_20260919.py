import unittest
import json
from run_ai_report_audit_mcq_20260919 import parse_choice, ordered_choices, questions


class AdapterTests(unittest.TestCase):
    def test_question_inventory(self):
        qs = questions('HSIL')
        self.assertEqual(len(qs), 66)
        self.assertEqual(len(set(q[0] for q in qs)), 66)
        self.assertEqual(sum(q[1] is None for q in qs), 6)
        self.assertEqual(json.loads(json.dumps(qs)), [list(q) for q in qs])
        for q in qs[:2]:
            self.assertNotIn('proposes HSIL', q[2])

    def test_explicit_choices_only(self):
        choices = ['supports', 'does_not_support', 'indeterminate']
        for text in ['<answer>C</answer>', '<answer> c </answer>', 'C']:
            self.assertEqual(parse_choice(text, choices), 'indeterminate')
        for text in ['', '<answer>D</answer>', 'I think C', '<answer>A</answer><answer>B</answer>',
                     '{"support":"supports"}', '<answer>supports</answer>']:
            self.assertIsNone(parse_choice(text, choices))

    def test_reproducible_option_order(self):
        c = ['supports', 'does_not_support', 'indeterminate']
        self.assertEqual(ordered_choices('id', 'key', c), ordered_choices('id', 'key', c))
        self.assertCountEqual(ordered_choices('id', 'key', c), c)
        self.assertEqual(c, ['supports', 'does_not_support', 'indeterminate'])

    def test_labeled_option_requires_semantic_match(self):
        c = ['supports', 'does_not_support', 'indeterminate']
        self.assertEqual(parse_choice('B) does_not_support', c), 'does_not_support')
        self.assertEqual(parse_choice('B. does not support.', c), 'does_not_support')
        self.assertEqual(parse_choice('<answer>B) does_not_support</answer>', c), 'does_not_support')
        self.assertIsNone(parse_choice('<answer>A) does_not_support</answer>', c))
        self.assertIsNone(parse_choice('A) does_not_support', c))
        self.assertIsNone(parse_choice('B) does_not_support because the image is blurry', c))
        self.assertIsNone(parse_choice('B) does_not_support\nC) indeterminate', c))


if __name__ == '__main__':
    unittest.main()
