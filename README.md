# FMP: Federated Module Pool

Official implementation of **Resource-Efficient Federated Learning for Heterogeneous Edge Devices via Module Pooling (FMP)**.

FMP decomposes heterogeneous sub-model extraction into three orthogonal axes (**block granularity $G$**, **block selection**, and **layer retention**) within a unified parameter pool. To stabilize training across heterogeneous widths and depths, FMP pairs **Nested Consistency Training (NCT)** (including periodic step triggering $\tau$ and sequential backward execution) with **width-calibrated block aggregation**.

## Repository Structure

```text
.
├── fmp/                           # Core FMP library
│   ├── module_pool.py             #   Canonical parameter pool, extraction, and conditional aggregation
│   ├── fmp_train.py               #   Federated training loop, NCT scheduling, width calibration
│   ├── fmp_resnet.py              #   ResNet-18 backbone adapter (W / D / W+D)
│   ├── fmp_decoder.py             #   GPT-2 Small decoder backbone adapter
│   ├── distill.py                 #   Nested student extraction and symmetric KL / auxiliary CE losses
│   ├── partition.py               #   Dirichlet non-IID partitioning utilities
│   ├── datasets.py                #   Dataset loaders (CIFAR-10/100, synthetic math/logic)
│   ├── revision_metrics.py        #   Equal, client-weighted, sample-weighted, and minimum-tier metrics
│   └── fedavg.py                  #   Homogeneous FedAvg reference
├── datasets/                      # Dataset root resolution and loaders
├── scripts/                       # Training, partitioning, and diagnostic CLI scripts
│   ├── create_partition.py        #   Generate Dirichlet client partitions
│   ├── run_fmp.py                 #   Run FMP federated training
│   ├── run_fedavg.py              #   Run FedAvg reference
│   ├── prepare_paired_experiments.py  # Deterministically prepare paired-template seeds (42/43/44)
│   ├── benchmark_nct_seq_backward.py  # Local training time & peak memory benchmark (tau=1/4, sim/seq)
│   └── diagnose_shared_update_cosine.py # Same-checkpoint shared-block update cosine diagnostic
├── experiments/                   # JSON experiment configurations
│   ├── paper_*.json               #   Main ResNet-18 benchmarks (CIFAR-10/100, W / D / W+D)
│   ├── fmp_decoder_math.json      #   GPT-2 Small decoder transfer benchmark
│   ├── p1*.json                   #   Ablation study configs (G, clipping, NCT direction, selector)
│   └── paired_template/           #   Aligned stage-template & periodic NCT (tau=4) configs
├── tests/                         # Unit tests
└── requirements.txt
```

## Installation

```bash
conda create -n fmp python=3.10 -y
conda activate fmp
pip install -r requirements.txt
```

By default, datasets are stored under `./data/<dataset>` (CIFAR-10 and CIFAR-100 download automatically via `torchvision`). To point to an existing dataset directory, export `FMP_DATA_ROOT`:

```bash
export FMP_DATA_ROOT=/path/to/datasets
```

## 1. Main Benchmark Experiments

### Step 1: Generate Non-IID Dirichlet Partitions (CIFAR-10 / CIFAR-100)

```bash
# CIFAR-10 (K=100 clients, alpha_Dir = 0.6 and 0.3)
python scripts/create_partition.py --dataset cifar10 --num-clients 100 --alpha 0.6 --seed 1
python scripts/create_partition.py --dataset cifar10 --num-clients 100 --alpha 0.3 --seed 1

# CIFAR-100 (K=100 clients, alpha_Dir = 0.6 and 0.3)
python scripts/create_partition.py --dataset cifar100 --num-clients 100 --alpha 0.6 --seed 1
python scripts/create_partition.py --dataset cifar100 --num-clients 100 --alpha 0.3 --seed 1
```

### Step 2: Run ResNet-18 Benchmarks (W / D / W+D)

```bash
# Width (W), Depth (D), and Coupled Width+Depth (W+D) on CIFAR-10 (alpha_Dir = 0.3)
python scripts/run_fmp.py \
    --config experiments/paper_W_cifar10_a03.json \
    --partition experiments/partitions/cifar10_train_dirichlet_K100_a0.3_seed1.json \
    --run-name fmp_W_cifar10_a03

python scripts/run_fmp.py \
    --config experiments/paper_D_cifar10_a03.json \
    --partition experiments/partitions/cifar10_train_dirichlet_K100_a0.3_seed1.json \
    --run-name fmp_D_cifar10_a03

python scripts/run_fmp.py \
    --config experiments/paper_WD_cifar10_a03.json \
    --partition experiments/partitions/cifar10_train_dirichlet_K100_a0.3_seed1.json \
    --run-name fmp_WD_cifar10_a03
```

Corresponding configurations for CIFAR-100 (`paper_main_{W,D,WD}_cifar100_a03.json`, `paper_{W,D,WD}_cifar100_a06.json`) and $\alpha_{\text{Dir}} = 0.6$ (`paper_{W,D,WD}_cifar10_a06.json`, `paper_main_*`) are included under `experiments/`. For the homogeneous full-model reference:

```bash
python scripts/run_fedavg.py \
    --config experiments/fedavg_resnet_cifar10_1000r.json \
    --partition experiments/partitions/cifar10_train_dirichlet_K100_a0.3_seed1.json \
    --run-name fedavg_cifar10_a03
```

### Step 3: GPT-2 Small Decoder Transfer Study

```bash
python scripts/run_fmp.py \
    --config experiments/fmp_decoder_math.json \
    --run-name fmp_decoder_math
```

## 2. Paired Aligned-Template Experiments & Periodic NCT ($\tau = 4$)

These experiments evaluate FMP under the uniform stage-preserving depth schedule `[1,1,1,1]`, `[2,2,1,1]`, `[2,2,2,1]`, `[2,2,2,2]` on CIFAR-10 ($\alpha_{\text{Dir}} = 0.3$, seeds `42, 43, 44`), comparing CE-only training, default NCT ($\tau = 1$), and periodic NCT ($\tau = 4$), while logging equal-tier, client-weighted (CW), sample-weighted (SW), and minimum-tier accuracy.

### Step 1: Generate Deterministic Shared Inputs (Seeds 42, 43, 44)

```bash
python scripts/prepare_paired_experiments.py
```

This creates per-seed Dirichlet partitions, client tier assignments (`client_variants.json`), round sampling rosters (`round_clients.json`), and initial ResNet-18 weights (`init_backbone.pt`) locally without storing binary checkpoints in the repository.

### Step 2: Run Paired FMP-D, FMP-WD, and Periodic NCT ($\tau = 4$)

```bash
for SEED in 42 43 44; do
  # FMP-D: CE only and NCT (tau = 1)
  python scripts/run_fmp.py \
      --config experiments/paired_template/fmp_d_ce_seed${SEED}.json \
      --output-dir outputs/paired_template/fmp/fmp_d_ce_seed${SEED}

  python scripts/run_fmp.py \
      --config experiments/paired_template/fmp_d_nct_seed${SEED}.json \
      --output-dir outputs/paired_template/fmp/fmp_d_nct_seed${SEED}

  # FMP-WD: CE only, default NCT (tau = 1), and periodic NCT (tau = 4)
  python scripts/run_fmp.py \
      --config experiments/paired_template/fmp_wd_ce_seed${SEED}.json \
      --output-dir outputs/paired_template/fmp/fmp_wd_ce_seed${SEED}

  python scripts/run_fmp.py \
      --config experiments/paired_template/fmp_wd_nct_seed${SEED}.json \
      --output-dir outputs/paired_template/fmp/fmp_wd_nct_seed${SEED}

  python scripts/run_fmp.py \
      --config experiments/paired_template/fmp_wd_periodic4_seed${SEED}.json \
      --output-dir outputs/paired_template/fmp/fmp_wd_periodic4_seed${SEED}
done
```

## 3. Overhead Mitigation & Shared-Block Update Diagnostics

### Local Step Latency & Peak Memory Benchmark ($\tau \in \{1, 4\}$, Simultaneous vs. Sequential Backward)

```bash
python scripts/benchmark_nct_seq_backward.py --repeats 5
```

This verifies gradient equivalence between simultaneous and sequential student/teacher backward passes and measures 50-step CUDA runtime and peak allocated memory across Small, Base, and Large tiers.

### Same-Checkpoint Shared-Block Update Cosine Diagnostic

After running the paired experiments above (which save checkpoints at rounds 100, 500, and 1000):

```bash
python scripts/diagnose_shared_update_cosine.py \
    --run-root outputs/paired_template/fmp \
    --output-dir outputs/paired_template/diagnostics/shared_updates
```

## Running Unit Tests

```bash
pytest tests/
```
