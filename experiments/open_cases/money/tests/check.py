import subprocess
import unittest

from runner import run


class ContractTest(unittest.TestCase):
    def settle(self, samples):
        process = subprocess.run(["java", "src/Refund.java", *(amount for amount, _ in samples)],
                                 capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(process.stderr)
        actual = process.stdout.splitlines()
        self.assertEqual(len(actual), len(samples), "unexpected number of settlement results")
        for (amount, expected), value in zip(samples, actual):
            self.assertEqual(value, expected, f"amount={amount} expected={expected} actual={value}")

    def test_ties(self):
        self.settle([("10.005", "10.01"), ("0.005", "0.01")])
        print("PASS settlement ties")

    def test_normal(self):
        self.settle([("5.10", "5.10"), ("2.006", "2.01")])
        print("PASS settlement normal")


if __name__ == "__main__":
    run(ContractTest)
