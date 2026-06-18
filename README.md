# CAM-Acq: Cost-Aware Active Acquisition for Budgeted Multimodal Diagnostic Resource Allocation

Reproducibility code and per-seed result summaries for the paper *"CAM-Acq: Cost-Aware
Active Acquisition for Budgeted Multimodal Diagnostic Resource Allocation"* (submitted to
*Knowledge-Based Systems*).

CAM-Acq is a knowledge-based, auditable decision-support framework that treats each
diagnostic observation as a costed action and selects the next action by expected
uncertainty reduction per unit cost.

## Contents
- `scripts/run_tcm_cost_acquisition.py` — controlled virtual-patient mechanism, the
  CAM-Acq uncertainty-per-cost policy, and the AFA baselines (information-reward,
  cost-sensitive VOI), with AUBC metrics and paired tests.
- `scripts/train_tcm_hypergraph_from_mappings.py` + `backend/models/tcm_hypergraph.py` —
  the optional hypergraph-neural-network posterior (knowledge-representation interface).
- `scripts/train_active_diagnosis_rl.py` + `backend/models/active_diagnosis_rl.py` —
  the optional learned (PPO) acquisition policy.
- `scripts/run_higher_order_separation.py` — the higher-order (parity-hyperedge)
  separation study: myopic vs. structure-aware acquisition.
- `scripts/run_real_higher_order_interaction.py` — pairwise interaction-information
  measurement on public datasets.
- `results/` — per-seed summary tables and metrics (JSON/CSV). Raw per-patient outputs,
  real TCM case records, and the TonguExpert tongue-phenotype data are **not** included:
  they are subject to access governance (see the paper's Data Availability statement).

## Reproduce
```bash
pip install -r requirements.txt
python scripts/run_tcm_cost_acquisition.py          # controlled mechanism + baselines
python scripts/run_higher_order_separation.py       # higher-order separation
python scripts/run_real_higher_order_interaction.py # real-data interaction (downloads OpenML)
```
Public proxy datasets (ABIDE, Heart-statlog, OpenML, gas-sensor) are fetched from their
original repositories at runtime.

## License
MIT (code). See `LICENSE`.
