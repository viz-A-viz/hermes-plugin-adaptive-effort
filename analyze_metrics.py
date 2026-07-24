#!/usr/bin/env python3
"""Analyze adaptive-effort metrics.

Usage:
  python3 analyze_metrics.py              # summary stats
  python3 analyze_metrics.py --last 20    # last 20 entries
  python3 analyze_metrics.py --effort max # filter by effort
  python3 analyze_metrics.py --dist       # effort distribution
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

LOG_FILE = Path.home() / ".hermes" / "logs" / "adaptive-effort.jsonl"


def load_metrics():
    if not LOG_FILE.exists():
        print(f"No metrics file at {LOG_FILE}")
        sys.exit(1)
    entries = []
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


def cmd_summary(entries):
    total = len(entries)
    injected = sum(1 for e in entries if e.get("injected"))
    override = sum(1 for e in entries if e.get("user_override"))

    efforts = Counter(e["effort"] for e in entries)
    scores = [e["score"] for e in entries]

    print(f"Total decisions: {total}")
    print(f"  Injected: {injected}")
    print(f"  User override: {override}")
    print(f"  Skipped (no cache): {total - injected - override}")
    print()
    print("Effort distribution:")
    for eff in ["low", "high", "max"]:
        cnt = efforts.get(eff, 0)
        pct = 100 * cnt / total if total else 0
        bar = "█" * int(pct / 2)
        print(f"  {eff:>4}: {cnt:>4} ({pct:5.1f}%) {bar}")
    print()
    if scores:
        print(f"Score range: {min(scores):+.3f} .. {max(scores):+.3f}")
        print(f"Score avg:   {sum(scores)/len(scores):+.3f}")

    signal_counter = Counter()
    for e in entries:
        for s in e.get("signals", []):
            signal_counter[s.split("(")[0].strip()] += 1
    if signal_counter:
        print()
        print("Top signals:")
        for sig, cnt in signal_counter.most_common(10):
            print(f"  {sig}: {cnt}")


def cmd_last(entries, n):
    for e in entries[-n:]:
        msg = e.get("user_message", "")[:60]
        print(f"[{e['iso'][:19]}] {e['effort']:>4} score={e['score']:+.3f} | {msg}")
        if e.get("signals"):
            print(f"  signals: {', '.join(e['signals'][:4])}")


def cmd_filter(entries, effort):
    filtered = [e for e in entries if e["effort"] == effort]
    print(f"Entries with effort={effort}: {len(filtered)}\n")
    for e in filtered[-20:]:
        msg = e.get("user_message", "")[:60]
        print(f"[{e['iso'][:19]}] score={e['score']:+.3f} | {msg}")


def cmd_dist(entries):
    efforts = {}
    for e in entries:
        eff = e["effort"]
        if eff not in efforts:
            efforts[eff] = []
        efforts[eff].append(e["score"])

    print("Score distribution by effort:")
    for eff in ["low", "high", "max"]:
        scores = efforts.get(eff, [])
        if not scores:
            print(f"  {eff:>4}: no data")
            continue
        avg = sum(scores) / len(scores)
        print(f"  {eff:>4}: n={len(scores):>4} avg={avg:+.3f} min={min(scores):+.3f} max={max(scores):+.3f}")


def main():
    parser = argparse.ArgumentParser(description="Analyze adaptive-effort metrics")
    parser.add_argument("--last", type=int, help="Show last N entries")
    parser.add_argument("--effort", choices=["low", "high", "max"], help="Filter by effort")
    parser.add_argument("--dist", action="store_true", help="Score distribution by effort")
    args = parser.parse_args()

    entries = load_metrics()
    entries.reverse()  # oldest first

    if args.last:
        cmd_last(entries, args.last)
    elif args.effort:
        cmd_filter(entries, args.effort)
    elif args.dist:
        cmd_dist(entries)
    else:
        cmd_summary(entries)


if __name__ == "__main__":
    main()
