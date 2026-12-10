"""
test_extract_moves.py
=====================

Unit tests for the regex extractor, the normalizer, and the legality helpers
in extract_moves.py.  Run with:

    python -m unittest test_extract_moves -v
"""

import unittest

import extract_moves as em


class TestNormalize(unittest.TestCase):
    def test_capture_lowercased(self):
        self.assertEqual(em.normalize_notation("8X24"), "8x24")

    def test_simple_spaces(self):
        self.assertEqual(em.normalize_notation("12 - 16"), "12-16")

    def test_colon_is_capture(self):
        self.assertEqual(em.normalize_notation("23:16"), "23x16")

    def test_out_of_range(self):
        self.assertIsNone(em.normalize_move([0, 16], "-"))
        self.assertIsNone(em.normalize_move([12, 33], "-"))

    def test_unparseable(self):
        self.assertIsNone(em.normalize_notation("a safe square"))


class TestExtract(unittest.TestCase):
    def test_notation(self):
        r = em.extract_move("The move 23x16 captures the black piece.")
        self.assertEqual(r["move"], "23x16")
        self.assertEqual(r["source"], "notation")

    def test_verb_notation(self):
        r = em.extract_move("I'll respond with 19-23 to recapture.")
        self.assertEqual(r["move"], "19-23")
        self.assertEqual(r["source"], "verb_notation")

    def test_from_to(self):
        r = em.extract_move("moving my checker from square 10 to square 15")
        self.assertEqual(r["move"], "10-15")
        self.assertEqual(r["source"], "from_to")

    def test_from_to_no_square_word(self):
        r = em.extract_move("from 25 to 29 for safety")
        self.assertEqual(r["move"], "25-29")
        self.assertEqual(r["source"], "from_to")

    def test_dest_only(self):
        r = em.extract_move("I'll move my checker to 19 and reassess.")
        self.assertIsNone(r["move"])
        self.assertEqual(r["source"], "dest_only")
        self.assertEqual(r["dest_square"], 19)

    def test_none(self):
        r = em.extract_move("a safe square")
        self.assertIsNone(r["move"])
        self.assertIsNone(r["source"])

    def test_none_on_empty(self):
        r = em.extract_move(None)
        self.assertIsNone(r["move"])
        self.assertIsNone(r["source"])

    def test_first_match_wins(self):
        r = em.extract_move("such as 7-11 or 7-10")
        self.assertEqual(r["move"], "7-11")
        self.assertEqual(r["source"], "notation")

    def test_normalize_8X24(self):
        r = em.extract_move("8X24")
        self.assertEqual(r["move"], "8x24")
        self.assertEqual(r["source"], "notation")


# A real opening position: Black to move.
OPENING_FEN = (
    "B:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,12"
)


class TestLegality(unittest.TestCase):
    def test_legal_move(self):
        self.assertTrue(em.move_is_legal(OPENING_FEN, "12-16"))

    def test_illegal_move(self):
        self.assertFalse(em.move_is_legal(OPENING_FEN, "12-20"))

    def test_bad_fen(self):
        self.assertFalse(em.move_is_legal("not a fen", "12-16"))

    def test_my_response_no_move_extracted(self):
        # fen_after after Black plays 12-16: White to move.
        fen_after = (
            "W:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,16"
        )
        verdict = em.my_response_legality(
            fen_after, "24-20", "I'll retreat to a safe square."
        )
        self.assertEqual(verdict, "n/a (no move extracted)")

    def test_my_response_predicted_opp_illegal(self):
        fen_after = (
            "W:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,16"
        )
        # 21-30 is not a legal White move -> predicted opp move illegal.
        verdict = em.my_response_legality(fen_after, "21-30", "I respond with 10-15.")
        self.assertEqual(verdict, "n/a (predicted opp move illegal)")

    def test_my_response_legal(self):
        fen_after = (
            "W:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,16"
        )
        # White plays 24-20 (legal), then Black responds 11-15 (legal).
        verdict = em.my_response_legality(fen_after, "24-20", "I respond with 11-15.")
        self.assertEqual(verdict, "legal")

    def test_my_response_illegal(self):
        fen_after = (
            "W:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,16"
        )
        # After White 24-20, Black 11-20 is not legal.
        verdict = em.my_response_legality(fen_after, "24-20", "I respond with 11-20.")
        self.assertEqual(verdict, "illegal")


if __name__ == "__main__":
    unittest.main()
