import csv
import math

with open("results.jtl", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("No JMeter results")

errors = sum(row["success"].lower() != "true" for row in rows)

times = sorted(int(row["elapsed"]) for row in rows)

error_rate = errors / len(rows)

p95 = times[math.ceil(0.95 * len(times)) - 1]

print("Requests:", len(rows))
print("Error rate:", error_rate)
print("P95:", p95, "ms")

if error_rate > 0.01 or p95 > 500:
    raise ValueError("Performance validation failed")
