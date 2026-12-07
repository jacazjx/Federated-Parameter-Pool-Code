from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F


TIER_ORDER = ["tiny", "small", "base", "large"]

LOCAL_WIDTH_STUDENT_VARIANTS = {
    "tiny": [],
    "small": ["tiny"],
    "base": ["tiny", "small"],
    "large": ["tiny", "small", "base"],
    "w1": [],
    "w2": ["w1"],
    "w3": ["w1", "w2"],
    "w4": ["w1", "w2", "w3"],
    "wd1": [],
    "wd2": ["wd1"],
    "wd3": ["wd1"],
    "wd4": ["wd1", "wd2", "wd3"],
}


def get_teacher_variant(
    student_variant: str, mode: str = "small_from_large"
) -> Optional[str]:
    """Return the teacher tier for classic external-teacher KD.

    - ``small_from_large``: tiny/small/base use large as teacher.
    - ``next_tier``: tiny->small, small->base, base->large.
    """
    try:
        idx = TIER_ORDER.index(student_variant)
    except ValueError:
        return None

    if mode == "small_from_large":
        return "large" if student_variant != "large" else None
    if mode == "next_tier":
        return TIER_ORDER[idx + 1] if idx + 1 < len(TIER_ORDER) else None
    return None


def get_scheme_a_variant(student_variant: str) -> Optional[str]:
    """Return the next larger tier (Scheme A local expand)."""
    try:
        idx = TIER_ORDER.index(student_variant)
    except ValueError:
        return None
    return TIER_ORDER[idx + 1] if idx + 1 < len(TIER_ORDER) else None


def kd_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """KL divergence distillation loss scaled by T^2."""
    T = temperature
    kl = F.kl_div(
        F.log_softmax(logits_student / T, dim=-1),
        F.softmax(logits_teacher / T, dim=-1),
        reduction="batchmean",
    )
    return T * T * kl


def get_scheme_b_variant(student_variant: str) -> Optional[str]:
    """Return the smaller-tier variant for scheme-B, or None if already smallest."""
    try:
        idx = TIER_ORDER.index(student_variant)
    except ValueError:
        return None
    if idx <= 0:
        return None
    return TIER_ORDER[idx - 1]


def get_local_width_student_variants(
    teacher_variant: str, variant_specs: Optional[Dict[str, Any]] = None
) -> list[str]:
    """Return legal local width-student variants for W / WD groups."""
    if variant_specs is not None:
        teacher = variant_specs[teacher_variant]
        legal = [
            (spec.width_ratio, sum(spec.resnet_stage_depths), name)
            for name, spec in variant_specs.items()
            if spec.width_ratio < teacher.width_ratio
            and len(spec.resnet_stage_depths) == len(teacher.resnet_stage_depths)
            and all(s <= t for s, t in zip(spec.resnet_stage_depths, teacher.resnet_stage_depths))
        ]
        return [name for _, _, name in sorted(legal)]
    return list(LOCAL_WIDTH_STUDENT_VARIANTS.get(teacher_variant, []))


def sample_local_width_student_variant(
    teacher_variant: str,
    *,
    variant_specs: Optional[Dict[str, Any]] = None,
    generator: Optional[torch.Generator] = None,
) -> Optional[str]:
    """Sample one legal local width-student variant uniformly."""
    variants = get_local_width_student_variants(teacher_variant, variant_specs)
    if not variants:
        return None
    idx = int(torch.randint(len(variants), (1,), generator=generator).item())
    return variants[idx]


def should_distill(
    student_variant: str,
    mode: str,
    *,
    current_round: int,
    warmup_rounds: int,
    prob: float,
    generator: Optional[torch.Generator] = None,
) -> bool:
    """Gate classic distillation by teacher availability, warmup and Bernoulli."""
    if current_round <= warmup_rounds:
        return False
    if get_teacher_variant(student_variant, mode) is None:
        return False
    p = max(0.0, min(1.0, float(prob)))
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    return bool(torch.rand(1, generator=generator).item() < p)


def shallow_forward(
    model: nn.Module,
    x: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> Optional[torch.Tensor]:
    """Self-distill shallow forward: randomly exit each stage early.

    For each stage with depth > 1, randomly selects 1..(depth-1) blocks to run
    (always strictly fewer than the full depth). Stages with depth == 1 always
    run that single block.

    Returns None if every stage has depth == 1 (no early exit possible, i.e.
    shallow path would be identical to the full path).
    """
    # Detect stage structure from the model
    num_stages: int = getattr(model, "num_stages", 0)
    if num_stages == 0:
        return None

    # Check whether any stage has depth > 1
    stage_layers = [getattr(model, f"layer{i + 1}") for i in range(num_stages)]
    depths = [len(layer) for layer in stage_layers]
    if all(d <= 1 for d in depths):
        return None  # tiny variant: no early exit possible

    # Stem
    out = F.relu(model.in1(model.conv1(x)))

    for i, stage in enumerate(stage_layers):
        d = depths[i]
        if d > 1:
            # Strictly fewer than d blocks: exit_at in {1, ..., d-1}
            exit_at = int(torch.randint(1, d, (1,), generator=generator).item())
        else:
            exit_at = 1
        for j in range(exit_at):
            out = stage[j](out)

    out = model.avgpool(out)
    out = torch.flatten(out, 1)
    out = model.fc(out)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Shared-parameter width distillation (Eq.16)
# ═══════════════════════════════════════════════════════════════════════════


def _blocks_to_channel_indices(
    block_indices: List[int], block_size_G: int
) -> torch.Tensor:
    channels: List[int] = []
    for block_idx in sorted(block_indices):
        start = block_idx * block_size_G
        channels.extend(range(start, start + block_size_G))
    return torch.tensor(channels, dtype=torch.long)


def _channel_group_scores(
    params: List[torch.Tensor], n_channels: int, G: int
) -> List[float]:
    """Compute per-G-group RMS importance directly from parameter tensors.

    Each parameter tensor is sliced along dim-0 in groups of ``G`` channels.
    The RMS (L2 norm / sqrt(numel)) of each slice is computed and averaged
    across all parameter tensors.
    """
    n_groups = n_channels // G
    accum = torch.zeros(n_groups, dtype=torch.float64)
    count = 0
    for p in params:
        pf = p.detach().float()
        # Reshape dim-0 into (n_groups, G, ...) then flatten trailing dims
        rest_shape = pf.shape[1:]
        pf = pf.view(n_groups, G, *rest_shape)
        # Per-group: norm / sqrt(numel) = RMS
        per_group = pf.view(n_groups, -1).norm(dim=1) / (pf[0].numel() ** 0.5)
        accum += per_group.double()
        count += 1
    if count > 0:
        accum /= count
    return accum.tolist()


def _select_topk_groups(scores: List[float], n_want: int) -> List[int]:
    """Return the indices of the top-k groups sorted ascending."""
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(ranked[:n_want])


def _resolve_resnet_student_plan_metadata(
    teacher_model: nn.Module,
    student_variant: str,
    block_size_G: int,
    variant_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[List[int], List[int], Any]]:
    from fmp.fmp_resnet import resnet_variant_spec

    num_classes = int(getattr(teacher_model, "num_classes", 10))
    teacher_channels: List[int] = list(getattr(teacher_model, "stage_channels"))
    teacher_depths: List[int] = list(getattr(teacher_model, "stage_depths"))
    student_spec = (
        variant_specs[student_variant] if variant_specs is not None
        else resnet_variant_spec(student_variant, num_classes, block_size_G)
    )

    if all(
        sc >= tc for sc, tc in zip(student_spec.resnet_stage_channels, teacher_channels)
    ):
        return None
    for student_depth, teacher_depth in zip(
        student_spec.resnet_stage_depths, teacher_depths
    ):
        if student_depth > teacher_depth:
            raise ValueError(
                f"student variant {student_variant!r} exceeds teacher depth."
            )

    return teacher_channels, teacher_depths, student_spec


def _last_student_flat_idx(
    teacher_depths: List[int], student_stage_depths: List[int]
) -> int:
    stage_offset = 0
    last_flat_idx = 0
    for teacher_depth, student_depth in zip(teacher_depths, student_stage_depths):
        if student_depth > 0:
            last_flat_idx = stage_offset + student_depth - 1
        stage_offset += teacher_depth
    return last_flat_idx


def _select_groups_from_importance_snapshot(
    importance_snapshot: Dict[str, List[float]],
    *,
    context: str,
    n_want: int,
    n_total: int,
) -> List[int]:
    scores = importance_snapshot.get(context)
    if scores is None:
        raise ValueError(f"missing importance context: {context}")
    if len(scores) != n_total:
        raise ValueError(
            f"importance context {context!r} length mismatch: expected {n_total}, got {len(scores)}"
        )
    return _select_topk_groups([float(abs(v)) for v in scores], n_want)


def compute_student_channel_indices(
    teacher_model: nn.Module,
    student_variant: str,
    block_size_G: int,
    variant_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Compute a coupled teacher-view selection plan for a width student.

    Computes per-channel-group importance directly from the teacher's
    parameters (RMS norm), avoiding the overhead of deep copy + pool
    decomposition + block-level scoring.

    The returned plan mirrors the selection granularity of
    ``assemble_with_plan_coupled()``: stem and head are selected
    independently, and every BasicBlock gets its own width-selection context.
    """
    from fmp.fmp_resnet import NUM_STAGES, STAGE_SCALES, LARGE_WIDTHS

    metadata = _resolve_resnet_student_plan_metadata(
        teacher_model, student_variant, block_size_G, variant_specs
    )
    if metadata is None:
        return None
    teacher_channels, teacher_depths, student_spec = metadata

    G = block_size_G
    view_plan: Dict[str, Any] = {
        "stem": None,
        "head": None,
        "layers": {},
        "stage_depths": list(student_spec.resnet_stage_depths),
    }

    # ── Stem importance (stage 0) ────────────────────────────────────
    stem_eff_g = G * STAGE_SCALES[0]
    stem_n_total = teacher_channels[0] // stem_eff_g
    stem_n_want = student_spec.resnet_stage_channels[0] // stem_eff_g
    if stem_n_want >= stem_n_total:
        view_plan["stem"] = torch.arange(teacher_channels[0], dtype=torch.long)
    else:
        stem_params: List[torch.Tensor] = [teacher_model.conv1.weight]
        in1 = teacher_model.in1
        if in1.weight is not None:
            stem_params.append(in1.weight.unsqueeze(-1))
        if in1.bias is not None:
            stem_params.append(in1.bias.unsqueeze(-1))
        scores = _channel_group_scores(stem_params, teacher_channels[0], stem_eff_g)
        selected = _select_topk_groups(scores, stem_n_want)
        view_plan["stem"] = _blocks_to_channel_indices(selected, stem_eff_g)

    # ── Per-layer importance ─────────────────────────────────────────
    flat_idx = 0
    for s in range(NUM_STAGES):
        stage = getattr(teacher_model, f"layer{s + 1}")
        eff_g = G * STAGE_SCALES[s]
        n_total = teacher_channels[s] // eff_g
        n_want = student_spec.resnet_stage_channels[s] // eff_g

        for b_idx in range(teacher_depths[s]):
            if n_want >= n_total:
                view_plan["layers"][flat_idx] = torch.arange(
                    teacher_channels[s], dtype=torch.long
                )
            else:
                block = stage[b_idx]
                layer_params: List[torch.Tensor] = [
                    block.conv1.weight,
                    block.conv2.weight,
                ]
                for norm_name in ("in1", "in2"):
                    norm = getattr(block, norm_name)
                    if norm.weight is not None:
                        layer_params.append(norm.weight.unsqueeze(-1))
                    if norm.bias is not None:
                        layer_params.append(norm.bias.unsqueeze(-1))
                if len(block.downsample) > 0:
                    layer_params.append(block.downsample[0].weight)
                    ds_norm = block.downsample[1]
                    if ds_norm.weight is not None:
                        layer_params.append(ds_norm.weight.unsqueeze(-1))
                    if ds_norm.bias is not None:
                        layer_params.append(ds_norm.bias.unsqueeze(-1))

                scores = _channel_group_scores(layer_params, teacher_channels[s], eff_g)
                selected = _select_topk_groups(scores, n_want)
                view_plan["layers"][flat_idx] = _blocks_to_channel_indices(selected, eff_g)
            flat_idx += 1

    # ── Align head with last executed student layer ──────────────────
    last_student_flat_idx = _last_student_flat_idx(
        teacher_depths, list(student_spec.resnet_stage_depths)
    )
    view_plan["head"] = view_plan["layers"][last_student_flat_idx].clone()

    return view_plan


def compute_student_channel_indices_from_importance(
    teacher_model: nn.Module,
    student_variant: str,
    block_size_G: int,
    importance_snapshot: Dict[str, List[float]],
    variant_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build the exact width-student teacher-view plan from selector importance."""
    from fmp.fmp_resnet import NUM_STAGES

    metadata = _resolve_resnet_student_plan_metadata(
        teacher_model, student_variant, block_size_G, variant_specs
    )
    if metadata is None:
        return None
    teacher_channels, teacher_depths, student_spec = metadata

    from fmp.fmp_resnet import STAGE_SCALES, LARGE_WIDTHS

    G = block_size_G
    large_n_h = LARGE_WIDTHS[0] // G  # constant block count per stage

    view_plan: Dict[str, Any] = {
        "stem": None,
        "head": None,
        "layers": {},
        "stage_depths": list(student_spec.resnet_stage_depths),
    }

    # Stem uses stage-0 effective G
    stem_effective_g = G * STAGE_SCALES[0]
    stem_n_total = teacher_channels[0] // stem_effective_g
    stem_n_want = student_spec.resnet_stage_channels[0] // stem_effective_g
    if stem_n_want >= stem_n_total:
        view_plan["stem"] = torch.arange(teacher_channels[0], dtype=torch.long)
    else:
        stem_selected = _select_groups_from_importance_snapshot(
            importance_snapshot,
            context="resnet_coupled:stem",
            n_want=stem_n_want,
            n_total=stem_n_total,
        )
        view_plan["stem"] = _blocks_to_channel_indices(stem_selected, stem_effective_g)

    flat_idx = 0
    for stage_idx in range(NUM_STAGES):
        effective_g = G * STAGE_SCALES[stage_idx]
        n_total = teacher_channels[stage_idx] // effective_g
        n_want = student_spec.resnet_stage_channels[stage_idx] // effective_g
        for _ in range(teacher_depths[stage_idx]):
            if n_want >= n_total:
                view_plan["layers"][flat_idx] = torch.arange(
                    teacher_channels[stage_idx], dtype=torch.long
                )
            else:
                selected = _select_groups_from_importance_snapshot(
                    importance_snapshot,
                    context=f"resnet_coupled:layer{flat_idx}",
                    n_want=n_want,
                    n_total=n_total,
                )
                view_plan["layers"][flat_idx] = _blocks_to_channel_indices(selected, effective_g)
            flat_idx += 1

    last_student_flat_idx = _last_student_flat_idx(
        teacher_depths, list(student_spec.resnet_stage_depths)
    )
    view_plan["head"] = view_plan["layers"][last_student_flat_idx].clone()
    return view_plan


def _batch_norm_without_running_stats(
    norm: nn.BatchNorm2d,
    x: torch.Tensor,
    channel_idx: torch.Tensor,
) -> torch.Tensor:
    idx = channel_idx.to(x.device)
    return F.batch_norm(
        x,
        running_mean=None,
        running_var=None,
        weight=norm.weight.index_select(0, idx),
        bias=norm.bias.index_select(0, idx),
        training=True,
        momentum=0.1 if norm.momentum is None else float(norm.momentum),
        eps=norm.eps,
    )


def student_forward_through_teacher(
    teacher: nn.Module,
    x: torch.Tensor,
    stage_indices: Dict[str, Any],
    early_exit_depths: Optional[Dict[int, int]] = None,
) -> torch.Tensor:
    """Differentiable forward pass through teacher using student-selected channels.

    All operations use ``index_select`` on the teacher's live parameters,
    so gradients from the student loss naturally scatter back to the
    teacher via autograd (Eq.16: P_R^T).

    Parameters
    ----------
    teacher : nn.Module
        The teacher model (an :class:`FMPResNet` instance).
    x : torch.Tensor
        Input batch ``(B, C_in, H, W)``.
    stage_indices : dict[str, Any]
        Teacher-view selection plan from :func:`compute_student_channel_indices`.
    early_exit_depths : dict[int, int] or None
        Optional per-stage early-exit depth for WD-style depth+width distillation.
        ``{stage_idx: max_blocks_to_run}``.  If ``None``, all blocks run.

    Returns
    -------
    torch.Tensor
        Logits ``(B, num_classes)``.
    """
    device = x.device
    num_stages: int = getattr(teacher, "num_stages", 4)
    student_stage_depths = list(
        stage_indices.get(
            "stage_depths",
            [len(getattr(teacher, f"layer{i + 1}")) for i in range(num_stages)],
        )
    )

    stem_idx = stage_indices["stem"].to(device)
    layer_indices = stage_indices["layers"]

    # ── Stem: conv1 + in1 + relu ──────────────────────────────────────
    stem_w = teacher.conv1.weight.index_select(0, stem_idx)
    out = F.conv2d(x, stem_w, bias=None, stride=1, padding=1)
    out = _batch_norm_without_running_stats(teacher.in1, out, stem_idx)
    out = F.relu(out)

    # ── Stage loop ────────────────────────────────────────────────────
    flat_idx = 0
    prev_stage_last_idx = stem_idx
    for s in range(num_stages):
        stage = getattr(teacher, f"layer{s + 1}")
        stage_num_blocks = len(stage)
        max_blocks = min(stage_num_blocks, int(student_stage_depths[s]))
        if early_exit_depths is not None and s in early_exit_depths:
            max_blocks = min(early_exit_depths[s], max_blocks)
        stage_last_idx = prev_stage_last_idx
        stage_flat_idx = flat_idx
        prev_block_idx = prev_stage_last_idx

        for b in range(max_blocks):
            block = stage[b]
            cur_idx = layer_indices[stage_flat_idx + b].to(device)
            if b == 0:
                in_idx = prev_stage_last_idx
            else:
                in_idx = prev_block_idx
            identity = out

            # conv1 + in1 + relu
            c1_w = block.conv1.weight.index_select(0, cur_idx).index_select(1, in_idx)
            out = F.conv2d(
                out,
                c1_w,
                bias=None,
                stride=block.conv1.stride,
                padding=block.conv1.padding,
            )
            out = _batch_norm_without_running_stats(block.in1, out, cur_idx)
            out = F.relu(out)

            # conv2 + in2  (no relu here — relu applied after residual addition)
            c2_w = block.conv2.weight.index_select(0, cur_idx).index_select(1, cur_idx)
            out = F.conv2d(out, c2_w, bias=None, stride=1, padding=block.conv2.padding)
            out = _batch_norm_without_running_stats(block.in2, out, cur_idx)

            # Residual connection
            if len(block.downsample) > 0:
                # downsample = Sequential(Conv2d, BatchNorm2d)
                ds_conv = block.downsample[0]
                ds_norm = cast(nn.BatchNorm2d, block.downsample[1])
                ds_w = ds_conv.weight.index_select(0, cur_idx).index_select(1, in_idx)
                identity = F.conv2d(
                    identity,
                    ds_w,
                    bias=None,
                    stride=ds_conv.stride,
                    padding=ds_conv.padding,
                )
                identity = _batch_norm_without_running_stats(ds_norm, identity, cur_idx)

            out = F.relu(out + identity)
            stage_last_idx = cur_idx
            prev_block_idx = cur_idx

        prev_stage_last_idx = stage_last_idx
        flat_idx = stage_flat_idx + stage_num_blocks

    # ── Head: avgpool + fc ────────────────────────────────────────────
    out = teacher.avgpool(out)
    out = torch.flatten(out, 1)
    # Use the last actually executed stage output slice for FC input routing.
    # This preserves correctness when WD early exit stops before the final
    # block of the full student-depth plan.
    fc_input_idx = prev_stage_last_idx
    fc_w = teacher.fc.weight.index_select(1, fc_input_idx)
    out = F.linear(out, fc_w, teacher.fc.bias)
    return out
