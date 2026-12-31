import subprocess
import sys
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "src/agent_lab/lab.py"


class LocalMCP(unittest.TestCase):
    def test_http(self):
        for account, status in (("A001", 0), ("A999", 1)):
            with self.subTest(account=account):
                result = subprocess.run([sys.executable, str(LAB), "--account", account],
                                        timeout=35, capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(result.stdout.count("tools/list "), 3)
                if status:
                    self.assertEqual(result.stdout.count(" ERROR "), 3)
                    self.assertNotIn("12000", result.stdout)
                else:
                    self.assertEqual(result.stdout.count(" OK "), 3)
                    for value in ('"balance_jpy": 12000', '"amount_jpy": 2000', '"limit_jpy": 50000'):
                        self.assertIn(value, result.stdout)
