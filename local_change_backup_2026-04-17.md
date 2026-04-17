# Local Change Backup (2026-04-17)

This file records the local modifications that were temporarily applied, then commented out in code to restore original behavior.

## GNN_model.py

### HCSPMMFunctionFixed32.backward
- Fallback logic used:
  - `d_input_prime = HCSPMM.forward_fixed32(...)[0]`
  - `d_input = torch.mm(d_input_prime, weights.transpose(0,1))`
- Original fused logic restored in code:
  - `tmp = HCSPMM.forward_fixed32_fused(...)`
  - `d_input, d_input_prime = tmp[0], tmp[1]`

### HCSPMMFunctionFinal.backward
- Fallback logic used:
  - `d_input_prime = HCSPMM.forward(...)[0]`
  - `d_input = torch.mm(d_input_prime, weights.transpose(0,1))`
- Original fused logic restored in code:
  - `tmp = HCSPMM.forward_final_fused(...)`
  - `d_input, d_input_prime = tmp[0], tmp[1]`

## HC-SpMM_main.py

### Output buffers
- Modified version split output into:
  - `output_hidden` shaped `[num_nodes, args.hidden]`
  - `output_final` shaped `[num_nodes, args.classes]`
- Original single output restored in code:
  - `output` shaped `[num_nodes, args.hidden]`

### Preprocess entry
- Modified version used:
  - `HCSPMM.preprocess(...)`
- Original version restored in code:
  - `HYGNN.preprocess(...)`

### Forward calls (GCN/GIN)
- Modified version passed:
  - `output_hidden` to hidden layers
  - `output_final` to final layer
- Original version restored in code:
  - `output` passed to all layers
