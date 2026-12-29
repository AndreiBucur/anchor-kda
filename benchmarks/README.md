# Incremental decoding

[Read the NVIDIA L4 measurements](BENCHMARK_L4.md) · [Timing code](decode.py) · [Absorbed MLA implementation](../anchor_kda/decode.py)

Run `python3 -m scripts.quickstart` from the repository root to compare one cached step with a full forward pass on CPU. The example uses random weights. Load trained weights before constructing the decoder because it takes a snapshot of the projections.

For timing, the eager mode reprojects cached latents each step. The fused mode groups projections and preallocates storage. Absorption also moves the query and output projections outside the scan over past tokens, storing one inverse RMS scalar per head per token.
