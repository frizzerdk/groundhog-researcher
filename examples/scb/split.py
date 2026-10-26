"""Freeze the 12/12/12 problem split for the SCB harness task.

Each split gets 4 Easy, 4 Medium and 4 Hard problems. The four EVE problems
share one domain, so they all go to train: a harness tuned on EVE data must not
carry that knowledge into dev or test. Among the splits that satisfy this, the
script picks the one with the most even categories and checkpoint counts.

    python split.py            # writes splits.json; run once, then never again
"""

import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# name: (checkpoints, category, difficulty), from scb-problems config.yaml files
PROBLEMS = {
    "cfgpipe": (6, "configuration-management", "Easy"),
    "circuit_eval": (8, "simulation", "Medium"),
    "code_search": (5, "developer-tools", "Easy"),
    "dag_execution": (3, "dsl", "Hard"),
    "database_migration": (5, "databases", "Medium"),
    "datagate": (7, "web", "Easy"),
    "dynamic_buffer": (4, "data-processing", "Hard"),
    "dynamic_config_service_api": (4, "web", "Medium"),
    "env_manager": (5, "cli-tools", "Easy"),
    "etl_pipeline": (5, "data-processing", "Easy"),
    "eve_industry": (6, "data-processing", "Hard"),
    "eve_jump_planner": (3, "algorithms", "Medium"),
    "eve_market_tools": (4, "web", "Hard"),
    "eve_route_planner": (3, "algorithms", "Medium"),
    "execution_server": (6, "networking", "Easy"),
    "file_backup": (4, "file-systems", "Easy"),
    "file_merger": (4, "data-processing", "Medium"),
    "file_query_tool": (5, "data-processing", "Medium"),
    "forge": (8, "web", "Easy"),
    "l2m": (5, "developer-tools", "Easy"),
    "layered_config_synthesizer": (4, "configuration-management", "Medium"),
    "log_query": (5, "developer-tools", "Medium"),
    "meshctl": (8, "cli-tools", "Hard"),
    "metric_transform_lang": (5, "dsl", "Hard"),
    "migrate_configs": (5, "cli-tools", "Easy"),
    "mocked_http": (8, "web", "Hard"),
    "mvvault": (6, "cli-tools", "Medium"),
    "pwd_manager": (5, "cli-tools", "Medium"),
    "recli": (8, "developer-tools", "Hard"),
    "rejector": (5, "data-processing", "Hard"),
    "sheeteval": (7, "developer-tools", "Hard"),
    "sith": (6, "developer-tools", "Hard"),
    "test_translator": (8, "developer-tools", "Hard"),
    "textdrop": (6, "web", "Easy"),
    "trajectory_api": (5, "web", "Medium"),
    "xjq": (5, "developer-tools", "Easy"),
}
SPLITS = ("train", "dev", "test")
PINNED = {p: "train" for p in PROBLEMS if p.startswith("eve_")}


def draw(rng: random.Random) -> dict[str, list[str]]:
    out = {s: [] for s in SPLITS}
    for level in ("Easy", "Medium", "Hard"):
        names = [p for p, (_, _, d) in PROBLEMS.items() if d == level]
        for p in names:
            if p in PINNED:
                out[PINNED[p]].append(p)
        free = [p for p in names if p not in PINNED]
        rng.shuffle(free)
        for s in SPLITS:
            while sum(PROBLEMS[p][2] == level for p in out[s]) < 4:
                out[s].append(free.pop())
    return out


def imbalance(split: dict[str, list[str]]) -> float:
    cps = [sum(PROBLEMS[p][0] for p in names) for names in split.values()]
    cats = [Counter(PROBLEMS[p][1] for p in names) for names in split.values()]
    spread = sum(max(c[k] for c in cats) - min(c[k] for c in cats)
                 for k in {PROBLEMS[p][1] for p in PROBLEMS})
    return spread + (max(cps) - min(cps)) / 2


def main() -> None:
    rng = random.Random(20261026)
    best = min((draw(rng) for _ in range(20000)), key=imbalance)
    best = {s: sorted(names) for s, names in best.items()}
    for s, names in best.items():
        print(f"{s:<6} {sum(PROBLEMS[p][0] for p in names):>3} checkpoints | "
              + ", ".join(f"{k}={v}" for k, v in sorted(Counter(PROBLEMS[p][1] for p in names).items())))
    (HERE / "splits.json").write_text(json.dumps(best, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
