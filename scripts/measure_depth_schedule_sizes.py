"""Report CPU-side parameter budgets for the user-proposed depth schedules."""
from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'mycode'))
import torch
from fmp.fmp_train import load_fmp_config, _get_variant_spec, _build_submodel

torch.set_num_threads(4)
plan = json.loads((root/'experiments/revision_20261124/depth_schedule_plan.json').read_text())
records = []
for run in plan['runs']:
    for schedule_name, config_path in [('original', run['reference_configuration']),
                                       ('alternative', run['configuration'])]:
        cfg = load_fmp_config(root/config_path)
        for tier in cfg.device_types:
            spec = _get_variant_spec(cfg, tier['variant'], tier)
            model = _build_submodel(cfg, spec)
            row = {'setting': cfg.dataset, 'heterogeneity': run['heterogeneity'], 'schedule': schedule_name,
                   'variant': tier['variant'], 'depths': spec.resnet_stage_depths,
                   'width_ratio': spec.width_ratio,
                   'parameters': sum(p.numel() for p in model.parameters()),
                   'state_dict_bytes': sum(t.numel()*t.element_size() for t in model.state_dict().values())}
            records.append(row)
            print(json.dumps(row), flush=True)
            del model
output = root/'outputs/revision_20261124/depth_schedule_sizes.json'
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(records, indent=2)+'\n')
