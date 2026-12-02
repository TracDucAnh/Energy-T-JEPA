# divergence.py
# ─────────────────────────────────────────────────────────────────────────────
# Divergence rule, fixed in advance and shared by every arm: a run that trains healthily and
# then diverges is reported at its last end-of-epoch checkpoint before the onset of divergence.
#
# Onset = the earlier of
#   • gradient blow-up that damages the representation: `hits` of the last `span` logged gradient
#     norms exceed `factor` × the median of the last `window` non-spike ones (after `min_history`
#     of them), AND within `confirm_steps` the diagnostic sentence-embedding effective rank falls
#     below (1 − `rank_drop`) × its last value before the spikes; the onset is the first spike of
#     that run. Bursts the run recovers from (rank intact) are discarded;
#   • embedding collapse: the diagnostic sentence-embedding cosine reaches `cos` after it has been
#     below `healthy_cos` (the untrained encoder starts near 0.95, so the rule needs a healthy
#     phase first; a run that never leaves the collapsed state is not "diverged", it is collapsed).
# Report epoch = the last completed epoch whose end precedes the onset; if that is epoch 0, the run
# never had a healthy checkpoint and is reported at its final epoch like any other.
#
#   python src/divergence.py runs/full_metric_10M/vicreg            # print the verdict from the logs
#   python src/divergence.py runs/full_metric_10M/* --write         # also write <arm>/divergence.json
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import statistics
from collections import deque
from pathlib import Path

RULE = dict(factor=10.0, window=200, span=20, hits=5, min_history=100, confirm_steps=5000, rank_drop=0.3,
            cos=0.95, healthy_cos=0.5)
FILE = "divergence.json"


class DivergenceMonitor:
    def __init__(self, factor=10.0, window=200, span=20, hits=5, min_history=100, confirm_steps=5000,
                 rank_drop=0.3, cos=0.95, healthy_cos=0.5):
        self.factor, self.hits, self.min_history = factor, hits, min_history
        self.confirm_steps, self.rank_drop = confirm_steps, rank_drop
        self.cos, self.healthy_cos = cos, healthy_cos
        self.base = deque(maxlen=window)         # recent non-spike gradient norms
        self.recent = deque(maxlen=span)         # (step, is_spike) of the last logged records
        self.ranks = deque(maxlen=64)            # (step, sentence-embedding effective rank)
        self.pending = None                      # (first spike step, effective rank before it)
        self.was_healthy = False
        self.onset, self.reason = None, None

    def grad(self, step: int, g: float) -> None:
        """Feed one logged gradient norm; a run of spikes becomes a pending onset."""
        if self.onset is not None:
            return
        spike = len(self.base) >= self.min_history and g > self.factor * statistics.median(self.base)
        self.recent.append((step, spike))
        if not spike:
            self.base.append(g)
        if self.pending is None and sum(s for _, s in self.recent) >= self.hits:
            first = next(st for st, s in self.recent if s)
            before = [r for st, r in self.ranks if st < first]
            self.pending = (first, before[-1] if before else None)

    def diag(self, step: int, sent_cos: float | None, sent_rank: float | None) -> bool:
        """Feed one diagnostic record; True the first time divergence is confirmed."""
        if self.onset is not None or step == 0:
            return False
        if self.pending is not None:
            first, ref = self.pending
            if ref is not None and sent_rank is not None and sent_rank < (1 - self.rank_drop) * ref:
                self.onset = first
                self.reason = (f"gradient norm > {self.factor:g}× its running median, effective rank "
                               f"{ref:.0f} → {sent_rank:.0f}")
                return True
            if step - first > self.confirm_steps:     # the run recovered: forget this burst
                self.pending = None
                self.recent.clear()
        if sent_rank is not None:
            self.ranks.append((step, sent_rank))
        if sent_cos is not None:
            if sent_cos < self.healthy_cos:
                self.was_healthy = True
            elif self.was_healthy and sent_cos >= self.cos:
                self.onset, self.reason = step, f"sentence-embedding cosine ≥ {self.cos:g}"
                return True
        return False


def report_epoch(onset: int, steps_per_epoch: int) -> int:
    """Last completed epoch that ends strictly before the onset step."""
    return (onset - 1) // steps_per_epoch


def verdict(monitor: DivergenceMonitor, steps_per_epoch: int, rule: dict) -> dict | None:
    if monitor.onset is None:
        return None
    ep = report_epoch(monitor.onset, steps_per_epoch)
    return dict(onset_step=monitor.onset, onset_epoch=round(monitor.onset / steps_per_epoch, 2),
                reason=monitor.reason, report_epoch=ep if ep >= 1 else None,
                steps_per_epoch=steps_per_epoch, rule=rule)


def replay(train: list[dict], diag: list[dict], rule: dict = RULE) -> DivergenceMonitor:
    """Run the rule over logged records in step order (diagnostics after the train record of the same step)."""
    m = DivergenceMonitor(**rule)
    events = [(r["step"], 0, r) for r in train if "grad_norm" in r] + [(r["step"], 1, r) for r in diag]
    for step, kind, r in sorted(events, key=lambda e: e[:2]):
        if kind == 0:
            m.grad(step, r["grad_norm"])
        elif m.diag(step, r.get("backbone_sent/cos"), r.get("backbone_sent/eff_rank")):
            break
    return m


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p)] if p.exists() else []


def from_logs(arm_dir: Path, rule: dict = RULE) -> dict | None:
    train = read_jsonl(arm_dir / "logs" / "train.jsonl")
    diag = read_jsonl(arm_dir / "logs" / "diag.jsonl")
    spe = next((round(r["step"] / r["epoch"]) for r in train if r.get("epoch")), None)
    if not train or not spe:
        return None
    return verdict(replay(train, diag, rule), spe, rule)


def load(arm_dir: Path) -> dict | None:
    p = arm_dir / FILE
    return json.loads(p.read_text()) if p.exists() else None


def arm_epoch(div: dict | None, epoch: int) -> int:
    """The epoch an arm is reported at: its pre-divergence epoch if it diverged before `epoch`, else `epoch`."""
    ep = div.get("report_epoch") if div else None
    return ep if ep and ep < epoch else epoch


def reported_epoch(arm_dir: Path, epoch: int) -> int:
    return arm_epoch(load(arm_dir), epoch)


def record_at(recs: list[dict], div: dict | None, epoch: int) -> dict | None:
    """The downstream record an arm is reported with at `epoch` (its pre-divergence one if it diverged)."""
    ep = arm_epoch(div, epoch)
    return next((r for r in reversed(recs) if r["epoch"] == ep), None)


def describe(name: str, div: dict | None, epochs: int) -> str | None:
    """One report line for a diverged arm, or None."""
    if not div:
        return None
    ep = div.get("report_epoch")
    where = (f"reported at epoch {ep} of {epochs}, its last checkpoint before the onset" if ep
             else f"no healthy checkpoint before the onset, reported at epoch {epochs}")
    return f"`{name}` diverged at step {div['onset_step']:,} (epoch {div['onset_epoch']}; {div['reason']}): {where}."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm_dirs", nargs="+")
    p.add_argument("--write", action="store_true", help=f"write <arm>/{FILE} for diverged arms")
    args = p.parse_args()
    for d in map(Path, args.arm_dirs):
        v = from_logs(d)
        if v is None:
            print(f"{d.name}: no divergence")
            continue
        ep = v["report_epoch"]
        ckpt = d / f"backbone_ep{ep:03d}.pt" if ep else None
        where = (f"report epoch {ep} ({ckpt.name} {'found' if ckpt.exists() else 'MISSING: rerun with per-epoch checkpoints'})"
                 if ep else "no healthy epoch before the onset: reported at its final epoch")
        print(f"{d.name}: onset at step {v['onset_step']:,} (epoch {v['onset_epoch']}), {v['reason']}; {where}")
        if args.write:
            (d / FILE).write_text(json.dumps(v, indent=2) + "\n")


if __name__ == "__main__":
    main()
