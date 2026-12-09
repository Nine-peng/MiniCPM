import unittest

from course.src.measurement.scoring import (
    parse_ceval_answer,
    score_ceval_option,
)


class CEvalScoringTests(unittest.TestCase):

    def test_nfkc_keeps_fullwidth_option_and_rejects_conflicts(self):
        self.assertEqual(parse_ceval_answer("答案：Ａ"), "A")
        self.assertIsNone(parse_ceval_answer("Ａ 或 Ｂ"))

    def test_bare_option(self):
        self.assertEqual(parse_ceval_answer("A"), "A")
        self.assertEqual(parse_ceval_answer(" b "), "B")

    def test_explicit_answer_label(self):
        self.assertEqual(parse_ceval_answer("答案：A"), "A")
        self.assertEqual(parse_ceval_answer("答案: B"), "B")
        self.assertEqual(parse_ceval_answer("最终答案：C"), "C")

    def test_reject_explanations(self):
        self.assertIsNone(parse_ceval_answer("A，因为这个选项正确"))
        self.assertIsNone(parse_ceval_answer("答案是 A"))
        self.assertIsNone(parse_ceval_answer("我认为答案是B"))

    def test_reject_conflicting_answers(self):
        self.assertIsNone(parse_ceval_answer("A 或 B"))
        self.assertIsNone(parse_ceval_answer("答案：A\n答案：B"))
        self.assertIsNone(parse_ceval_answer("AB"))

    def test_reject_empty_and_invalid(self):
        self.assertIsNone(parse_ceval_answer(""))
        self.assertIsNone(parse_ceval_answer(None))
        self.assertIsNone(parse_ceval_answer("E"))

    def test_scoring(self):
        self.assertEqual(score_ceval_option("A", "A"), 1)
        self.assertEqual(score_ceval_option("答案：B", "B"), 1)
        self.assertEqual(score_ceval_option("C", "A"), 0)
        self.assertEqual(score_ceval_option("A，因为正确", "A"), 0)
        self.assertEqual(score_ceval_option("", "A"), 0)

    def test_invalid_reference(self):
        with self.assertRaises(ValueError):
            score_ceval_option("A", "E")


if __name__ == "__main__":
    unittest.main()
