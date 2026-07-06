# Attention Recipe Audit

This note tracks the local attention baselines used for the BD3LM-faithful
debug sweep. The goal is to separate architectural effects from implementation
effects while preserving the memory-safe tiled LM-head cross entropy.

| Component | Legacy `old_baseline` | Default `ddit_attention` | MDLM/BD3LM DDiT target |
| --- | --- | --- | --- |
| Block mixer | Full attention in every layer | Full attention in every layer | Full attention in every layer |
| Pre-norm | RMSNorm | fp32 LayerNorm with learned scale and no bias | fp32 LayerNorm with learned scale and no bias |
| Q/K normalization | Enabled | Disabled | Disabled |
| Transformer block conditioning | AdaLN from local timestep embedding | AdaLN from `silu(timestep_embedding)` | AdaLN from noise/timestep embedding |
| No-timestep behavior | Hard zero conditioning vector | Learned constant zero-timestep embedding | Constant/noise-free conditioning when timestep is disabled |
| Final layer | final RMSNorm + LM head | final LayerNorm + final AdaLN + LM head | final LayerNorm + final AdaLN + LM head |
| LM-head CE | Tiled linear CE by default | Tiled linear CE by default | Upstream code may use standard CE; local runs keep tiled CE for memory safety |

`ddit_attention` is now the default attention recipe inside the local training
stack, not a literal vendored copy of the upstream repositories. It keeps the local
optimizer, distributed launcher, data loader, RoPE length defaults, and fused
tiled CE implementation, but removes the main attention-baseline differences
that could plausibly depress masked accuracy: RMSNorm, Q/K normalization, and a
hard-zero no-timestep conditioning vector.

The same recipe is applied to the DiffuMamba-family variants
(`diffumamba_h` and `diffumamba_h_partial_bwd`): their block norms use DDiT LayerNorm, sparse
attention layers disable Q/K normalization, no-timestep runs use the learned
zero-timestep embedding rather than a hard zero vector, and the output path uses
final LayerNorm plus final AdaLN before the LM head. The legacy `old_baseline`
variant remains available for loading old checkpoints and for controlled
audits. New paper-facing `full_attention` and `bdlm_attention` launcher rows
map to `ddit_attention`; use `legacy_full_attention` or
`legacy_bdlm_attention` only when reproducing the older RMSNorm/QK-normalized
control.

The tiled CE path remains the default for both controls. The objective asks the
model for hidden states (`project_logits=False`) and applies
`tiled_linear_cross_entropy(hidden, output_proj.weight, labels)` over masked
tokens, so the training loss does not materialize `[batch, seq, vocab]` logits.
