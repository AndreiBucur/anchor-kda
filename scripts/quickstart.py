"""One prefill and one cached decode step, using random weights."""

import argparse
import torch

from anchor_kda import FastKDADecoder, create_model


@torch.inference_mode()
def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    model = create_model(size="68m", variant="signed", seed=42).eval()
    tokens = torch.arange(16)[None, :]
    decoder = FastKDADecoder(model, max_seq_len=64, absorb_mla=True)
    _, state, _ = model(tokens)
    cache = decoder.init_state_from_prefill(state)
    token = torch.tensor([42])
    logits, _ = decoder.step(token, cache)
    expected = model(torch.cat((tokens, token[:, None]), dim=1))[0][:, -1]
    continued, _, _ = model(token[:, None], state=state)
    torch.testing.assert_close(continued[:, 0], expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)
    print(f"Cached and full logits agree. Shape {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
