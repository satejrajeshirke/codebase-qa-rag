from pathlib import Path
import tempfile
import unittest

from codebase_qa import CodebaseQA


class TestCodebaseQA(unittest.TestCase):
    def test_index_search_and_answer_with_citations(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "auth.py"
            p.write_text(
                "def verify_jwt_token(token: str) -> bool:\n"
                "    return token.startswith('Bearer ')\n",
                encoding="utf-8",
            )
            qa = CodebaseQA()
            count = qa.index_directory(tmp)
            self.assertEqual(count, 1)

            res = qa.answer("How does verify_jwt_token work?")
            self.assertTrue(len(res["citations"]) == 1)
            self.assertTrue(res["citations"][0].startswith("auth.py#L1-L2"))

    def test_no_match_returns_empty_citations(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hello.py"
            p.write_text("print('hello')\n", encoding="utf-8")
            qa = CodebaseQA()
            qa.index_directory(tmp)
            res = qa.answer("nonexistent_symbol_xyz")
            self.assertEqual(res["citations"], [])


if __name__ == "__main__":
    unittest.main()
