"""Shared P0 client assembly, fixed CIFAR batches, and diagnostic local objectives."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fmp.datasets import get_cifar10
from fmp.distill import (compute_student_channel_indices_from_importance, kd_loss,
                         shallow_forward, student_forward_through_teacher)
from fmp.fmp_resnet import ResNetLayerSelector, set_resnet_block_importance
from fmp.fmp_train import (_build_pool, _build_submodel, _get_variant_spec,
                           _make_block_selector, _project_importance_snapshot_to_client_teacher)

OUT = ROOT / "outputs" / "paired_template" / "diagnostics"
CONFIGS = ROOT / "experiments" / "paired_template"


class Dispatch:
    def __init__(self, cfg, saved=None):
        self.cfg = cfg
        self.specs = {d["variant"]: _get_variant_spec(cfg, d["variant"], d)
                      for d in cfg.device_types}
        self.pool = _build_pool(cfg, backbone_state=saved["backbone"]) if saved else _build_pool(cfg)
        self.selector = _make_block_selector(cfg.block_selector, seed=cfg.seed + 2000,
                                             importance_smoothing=cfg.importance_smoothing,
                                             importance_smoothing_params=cfg.importance_smoothing_params)
        if saved is None:
            set_resnet_block_importance(self.pool, self.selector, norm_ord=cfg.importance_norm_ord)
        else:
            self.selector.load_state_dict(saved["_algo_state"]["blk_selector"])

    def teacher(self, name):
        spec = self.specs[name]
        state, plan = self.pool.assemble_with_plan_coupled(
            spec, block_selector=self.selector, layer_selector=ResNetLayerSelector(spec.resnet_stage_depths))
        model = _build_submodel(self.cfg, spec)
        model.load_state_dict(state)
        return model.train(), plan

    def width_view(self, model, plan, student):
        if student is None:
            return None
        importance = _project_importance_snapshot_to_client_teacher(self.selector, plan)
        return compute_student_channel_indices_from_importance(
            model, student, self.cfg.block_size_G, importance, variant_specs=self.specs)


def fixed_batches(dataset, indices, batch_size, steps, seed):
    gen = torch.Generator().manual_seed(seed)
    order = []
    while len(order) < steps * batch_size:
        order.extend(indices[i] for i in torch.randperm(len(indices), generator=gen).tolist())
    # Render each augmented batch once so every compared model receives identical pixels.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batches = []
        for i in range(steps):
            items = [dataset[j] for j in order[i*batch_size:(i+1)*batch_size]]
            batches.append((torch.stack([x for x, _ in items]), torch.tensor([y for _, y in items])))
    return batches


def student_logits(model, x, width_view, gen):
    shallow = shallow_forward(model, x, generator=gen)
    if shallow is not None:
        yield shallow
    if width_view is not None:
        yield student_forward_through_teacher(model, x, width_view,
                                              early_exit_depths={s: 1 for s in range(4)})


def backward_step(model, x, y, cfg, width_view, auxiliary, kd_weight, sequential, gen):
    """Accumulate gradients. Reverse KL differentiates only the re-evaluated teacher in Option B."""
    if not auxiliary:
        F.cross_entropy(model(x), y).backward()
        return
    weight = 0.5 * kd_weight
    if sequential:
        with torch.no_grad():
            target = model(x)
        detached_students = []
        for student in student_logits(model, x, width_view, gen):
            loss = cfg.distill_aux_ce_weight * F.cross_entropy(student, y)
            if weight:
                loss = loss + weight * kd_loss(student, target, cfg.distill_temp)
            loss.backward()
            detached_students.append(student.detach())
        teacher = model(x)
        loss = F.cross_entropy(teacher, y)
        for target_s in detached_students:
            loss = loss + weight * kd_loss(teacher, target_s, cfg.distill_temp)
    else:
        teacher = model(x)
        loss = F.cross_entropy(teacher, y)
        for student in student_logits(model, x, width_view, gen):
            loss = loss + cfg.distill_aux_ce_weight * F.cross_entropy(student, y)
            if weight:
                loss = loss + weight * kd_loss(student, teacher.detach(), cfg.distill_temp)
                loss = loss + weight * kd_loss(teacher, student.detach(), cfg.distill_temp)
    loss.backward()


def sgd(model, cfg, lr):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.momentum,
                           weight_decay=cfg.weight_decay)


