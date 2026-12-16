# Does a token shortcut need to learn its source?

13 December 2026. Written before fitting the three new arms. Use the first eight paired starts in [the local study](LOCAL_DESIGN.md), its fixed training batches, optimizer and two evaluation domains. Existing scores are known. Compare with the saved ungated and current-only runs. The ordinary network, both recipient gates and all their contextual inputs stay trainable in every new arm.

1. Block only the direct return gradient through the current-token copy. The source still evolves through ordinary learning.
2. Freeze the copy at initialization. Store the initial current-only value for every input byte in a nontrainable table. This keeps token identity while eliminating evolution of the source and all direct return gradients.
3. Give every byte one fixed vector instead. Use the direction of the vocabulary mean per head, rescaled to the root mean squared initial head length over the uniform vocabulary. This provides a gate-controlled signal without token identity in the copy. Its directional distribution necessarily changes.

Primary paired contrast is loss with the single vector minus loss with the frozen token table. A positive lower 95% Student bound suggests a benefit of token-specific codes in this comparison. Secondary contrasts are frozen minus blocked (source evolution), blocked minus current (direct feedback) and each against ungated. Report paired deletion costs too. Compare each new arm to current following the previous joint rule (upper cost below 0.010 bits per byte and lower benefit over ungated above zero). Use equal domain means within each seed. Unadjusted intervals, no pooling documents as seeds. This screen alone cannot prove equivalence, efficiency or a universal need for token identity. Frozen storage is extra. No selection using test documents.

If frozen passes the joint rule, repeat frozen and single-vector on the second panel of eight starts to check the primary contrast and joint rule. Otherwise repeat blocked on the second panel if it passes. Report failures and avoid pooling the two studies.
