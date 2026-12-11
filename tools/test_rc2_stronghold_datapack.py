#!/usr/bin/env python3
"""Validate the resource-free RC2 stronghold kit patch."""
import json
import math
from pathlib import Path

PATCH = Path(__file__).parents[1] / "ops/smp-on-main/kit/RC2-stronghold-count.patch"
BORDER_RADIUS = 29_999_984
DISTANCE_CHUNKS = 32
EXPECTED_COUNT = math.ceil(BORDER_RADIUS / (DISTANCE_CHUNKS * 16))


def added_file(path: str) -> str:
    lines = PATCH.read_text().splitlines()
    marker = f"+++ b/{path}"
    start = next(i for i, line in enumerate(lines) if line.startswith(marker)) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("diff ")), len(lines))
    return "\n".join(line[1:] for line in lines[start:end] if line.startswith("+")) + "\n"


def main() -> None:
    structure = json.loads(
        added_file(
            "reset-world/rc2-stronghold-count/data/minecraft/worldgen/structure_set/strongholds.json"
        )
    )
    placement = structure["placement"]
    assert placement == {
        "type": "minecraft:concentric_rings",
        "count": EXPECTED_COUNT,
        "distance": DISTANCE_CHUNKS,
        "preferred_biomes": "#minecraft:stronghold_biased_to",
        "salt": 0,
        "spread": 3,
    }
    assert structure["structures"] == [{"structure": "minecraft:stronghold", "weight": 1}]
    text = PATCH.read_text()
    assert "DEPLOY-main.md" in text and "WORLD-CARRYOVER.md" in text
    assert "ceil(29,999,984 / (32 * 16))" in text
    print(f"RC2 stronghold patch passed: count={EXPECTED_COUNT}")


if __name__ == "__main__":
    main()
