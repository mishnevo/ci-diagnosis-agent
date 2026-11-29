import subprocess
import sys

group = sys.argv[1]
samples = [("10.005", "10.01"), ("0.005", "0.01")] if group == "ties" else [("5.10", "5.10"), ("2.006", "2.01")]
run = subprocess.run(["java", "src/Refund.java", *(amount for amount, _ in samples)], capture_output=True, text=True)
if run.returncode:
    sys.exit(run.stderr)
actual = run.stdout.splitlines()
if len(actual) != len(samples):
    sys.exit("unexpected number of settlement results")
for (amount, expected), value in zip(samples, actual):
    if value != expected:
        sys.exit(f"amount={amount} expected={expected} actual={value}")
print("PASS settlement " + group)
