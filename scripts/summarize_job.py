"""Summarise a Harbor job directory: one line per trial with status, time, tokens and what was left behind.

Usage: python summarize_job.py <job_dir> [-v]
"""
import glob
import json
import os
import sys


def lines_of(path):
    try:
        return sum(1 for line in open(path) if line.strip() and '"_end"' not in line)
    except OSError:
        return None


def main(job, verbose=False):
    rows, total = [], 0
    for trial in sorted(glob.glob(os.path.join(job, "*", ""))):
        name = os.path.basename(trial.rstrip("/"))
        try:
            traj = json.load(open(os.path.join(trial, "agent", "trajectory.json")))
        except (OSError, ValueError):
            rows.append(f"{name[:44]:44} NO TRAJECTORY")
            continue
        steps = traj.get("steps") or []
        usage = [s.get("usage") or {} for s in steps]
        tokens = sum((u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0) for u in usage)
        total += tokens
        final = traj.get("final") or {}
        reward = exc = None
        try:
            result = json.load(open(os.path.join(trial, "result.json")))
            reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            exc = (result.get("exception_info") or {}).get("exception_type")
        except (OSError, ValueError):
            pass
        out_dir = os.path.join(trial, "artifacts", "app", "output")
        outputs = sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []
        db = lines_of(os.path.join(trial, "artifacts", "out", "db_diff.jsonl"))
        actions = lines_of(os.path.join(trial, "artifacts", "out", "action_log.jsonl"))
        calls = {}
        for s in steps:
            for c in s.get("tool_calls") or []:
                calls[c.get("name")] = calls.get(c.get("name"), 0) + 1
        elapsed = steps[-1].get("elapsed_sec", 0) if steps else 0
        waits = sum(float(str(s.get("note") or "").split("wait_sec=")[1].split(",")[0]) for s in steps if "wait_sec=" in str(s.get("note") or ""))
        rows.append(f"{name[:44]:44} {str(final.get('status')):9} {elapsed:4.0f}s wait={waits:3.0f}s steps={len(steps):2} tok={tokens // 1000:4}K "
                    f"reward={reward} exc={exc} out={outputs} db={db} act={actions} calls={calls}")
        if verbose:
            rows.append("    " + (final.get("summary") or "").replace("\n", " ")[:600])
    print("\n".join(rows))
    print(f"trials={len(rows) if not verbose else len(rows) // 2} total_tokens={total // 1000}K")


if __name__ == "__main__":
    main(sys.argv[1], "-v" in sys.argv)
