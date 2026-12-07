from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmp.module_pool import (
    BlockSelector,
    BlockPool,
    ClientSpec,
    DimSpec,
    ParamDim,
    ParamMapping,
    PoolSchema,
    PoolTypeSpec,
)


class SequenceSelector(BlockSelector):
    def __init__(self, outputs: list[list[int]]) -> None:
        self.outputs = outputs
        self.idx = 0

    def select(self, n_want: int, n_total: int) -> list[int]:
        out = self.outputs[self.idx]
        self.idx += 1
        return out


def _build_tiny_pool() -> BlockPool:
    model = nn.Linear(4, 4, bias=False)
    schema = PoolSchema(
        pool_types={
            "w": PoolTypeSpec(
                name="w",
                dims=[
                    DimSpec(role=ParamDim.HIDDEN, full_size=4, block_size=2),
                    DimSpec(role=ParamDim.HIDDEN, full_size=4, block_size=2),
                ],
                is_layered=False,
            )
        },
        param_map={"weight": ParamMapping(pool_type="w", layer_idx=None)},
        n_layers=1,
    )
    return BlockPool.from_model(model, schema)


def test_submit_uses_assemble_selection_plan_for_mapping() -> None:
    pool = _build_tiny_pool()
    spec = ClientSpec(n_h=1, n_i=1, n_layers=1)

    selector = SequenceSelector(outputs=[[0], [0], [1], [1]])
    sub_sd, selection_plan = pool.assemble_with_plan(spec, block_selector=selector)

    updated_sd = {"weight": sub_sd["weight"] + 1.0}
    pool.submit(
        updated_sd,
        spec=spec,
        weight=1.0,
        block_selector=selector,
        selection_plan=selection_plan,
        current_round=1,
    )

    keys = set(pool._agg_buf["w"].keys())
    assert (0, 0) in keys
    assert (1, 1) not in keys


def main() -> int:
    tests = [
        test_submit_uses_assemble_selection_plan_for_mapping,
    ]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {fn.__name__}: {exc}")
            failed += 1
    print(f"passed={passed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
