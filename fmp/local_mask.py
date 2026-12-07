from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from fmp.fmp_resnet import LARGE_DEPTHS


def _expand_base_ranges_to_schema_indices(
    base_ranges: List[Tuple[int, int]], schema_current_g: int
) -> List[int]:
    selected: List[int] = []
    for start, end in base_ranges:
        selected.extend(range(start // schema_current_g, end // schema_current_g))
    return selected


def _context_from_param_name(param_name: str, selection_plan: Dict[str, Any]) -> str:
    if param_name.startswith("conv1.") or param_name.startswith("in1."):
        return "resnet_coupled:stem"
    if param_name.startswith("fc."):
        return "resnet_coupled:head"

    if param_name.startswith("layer"):
        prefix = param_name.split(".", 2)
        stage_idx = int(prefix[0][5:]) - 1
        block_idx = int(prefix[1])
        flat_offsets = [0]
        for depth in LARGE_DEPTHS[:-1]:
            flat_offsets.append(flat_offsets[-1] + depth)
        return f"resnet_coupled:layer{flat_offsets[stage_idx] + block_idx}"

    raise KeyError(f"Unable to resolve local-mask context for {param_name!r}.")


def build_local_mask_plan(selection_plan: Dict[str, Any]) -> Dict[str, Any]:
    context_metadata = selection_plan.get("context_metadata", {})
    context_selections = selection_plan.get("context_selections", {})
    param_selections = selection_plan.get("param_selections", {})
    schema_current_g = int(selection_plan["current_G"])

    contexts: Dict[str, Dict[str, Any]] = {}
    for context, meta in context_metadata.items():
        selected_blocks = list(context_selections.get(context, []))
        selected_base_slot_ranges = [
            tuple(meta["block_to_base_slot_range"][block_idx])
            for block_idx in selected_blocks
        ]
        current_g = int(meta["current_G"])
        channels_per_block = int(meta["channels_per_block"])
        stage_scale = channels_per_block // max(current_g, 1)
        contexts[context] = {
            "context": context,
            "current_G": current_g,
            "stage_idx": int(meta["stage_idx"]),
            "stage_scale": int(stage_scale),
            "channels_per_block": channels_per_block,
            "local_block_count": int(meta["n_g_blocks_used"]),
            "selected_blocks": selected_blocks,
            "selected_base_slot_ranges": selected_base_slot_ranges,
            "selected_schema_indices": _expand_base_ranges_to_schema_indices(
                selected_base_slot_ranges,
                schema_current_g,
            ),
        }

    params: Dict[str, Dict[str, Any]] = {}
    for param_name, sel_per_dim in param_selections.items():
        context = _context_from_param_name(param_name, selection_plan)
        context_plan = contexts[context]
        params[param_name] = {
            "context": context,
            "current_G": context_plan["current_G"],
            "channels_per_block": context_plan["channels_per_block"],
            "local_block_count": context_plan["local_block_count"],
            "selected_blocks": list(context_plan["selected_blocks"]),
            "selected_base_slot_ranges": list(
                context_plan["selected_base_slot_ranges"]
            ),
            "selected_schema_indices": list(context_plan["selected_schema_indices"]),
            "sel_per_dim": [list(dim_sel) for dim_sel in sel_per_dim],
        }

    return {
        "schema_current_G": schema_current_g,
        "contexts": contexts,
        "params": params,
    }


def _build_param_mask(
    param: torch.nn.Parameter, param_plan: Dict[str, Any]
) -> Optional[torch.Tensor]:
    sel_per_dim = param_plan.get("sel_per_dim", [])
    active_schema_indices = set(param_plan.get("selected_schema_indices", []))
    if not sel_per_dim or not active_schema_indices:
        return None

    mask = torch.ones_like(param.data)
    for dim_idx, dim_sel in enumerate(sel_per_dim):
        if len(dim_sel) <= 1 and list(dim_sel) == [0]:
            continue
        if param.shape[dim_idx] % len(dim_sel) != 0:
            continue

        chunk = param.shape[dim_idx] // len(dim_sel)
        dim_mask = torch.zeros(
            param.shape[dim_idx], device=param.device, dtype=param.dtype
        )
        for local_idx, schema_idx in enumerate(dim_sel):
            if schema_idx in active_schema_indices:
                start = local_idx * chunk
                dim_mask[start : start + chunk] = 1

        view_shape = [1] * param.ndim
        view_shape[dim_idx] = param.shape[dim_idx]
        mask = mask * dim_mask.view(*view_shape)

    return mask


def _mask_like(mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if mask.device == ref.device and mask.dtype == ref.dtype:
        return mask
    return mask.to(device=ref.device, dtype=ref.dtype)


def apply_local_mask(model, local_mask_plan: Optional[Dict[str, Any]]) -> None:
    if local_mask_plan is None:
        return
    mask_tensors: Dict[str, torch.Tensor] = {}
    hook_handles = []
    for param_name, param in model.named_parameters():
        param_plan = local_mask_plan.get("params", {}).get(param_name)
        if param_plan is None:
            continue
        mask = _build_param_mask(param, param_plan)
        if mask is None:
            continue
        param.data.mul_(mask)
        hook_handles.append(
            param.register_hook(lambda grad, mask=mask: grad * _mask_like(mask, grad))
        )
        mask_tensors[param_name] = mask

    setattr(model, "_local_mask_plan", local_mask_plan)
    setattr(model, "_local_mask_tensors", mask_tensors)
    setattr(model, "_local_mask_hooks", hook_handles)


def enforce_local_mask(model) -> None:
    mask_tensors = getattr(model, "_local_mask_tensors", None)
    if not mask_tensors:
        return
    for param_name, param in model.named_parameters():
        mask = mask_tensors.get(param_name)
        if mask is not None:
            param.data.mul_(_mask_like(mask, param))
