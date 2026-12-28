import unittest
from unittest.mock import patch

from veagentbench.metrics.bfcl_multiturn.multi_turn_eval import multi_turn_checker as checker


class IncompleteTurnsTest(unittest.TestCase):
    def test_missing_required_turn_returns_diagnostic(self):
        with patch.object(checker, "execute_multi_turn_func_call", return_value=([], {})):
            result = checker.multi_turn_checker(
                [[]], [[], ["lookup()"]], {}, [], "multi_turn_0", "model"
            )
        self.assertFalse(result["valid"])
        self.assertIn("turn 1", result["error_message"])
        self.assertEqual(result["error_type"], "multi_turn:missing_turn")

    def test_missing_turn_is_distinct_from_explicit_abstention(self):
        result = checker.multi_turn_irrelevance_checker([], [[]])
        self.assertFalse(result["valid"])
        self.assertEqual(result["error_type"], "multi_turn:missing_turn")
        self.assertTrue(checker.multi_turn_irrelevance_checker([[[]]], [[]])["valid"])
