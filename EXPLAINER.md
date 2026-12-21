# AnchorKDA in three minutes

[Paper](paper/anchor_kda.pdf) · [Results by seed](paper/KDA_EVIDENCE.md) · [Reproduction guide](paper/README.md) · [Repository overview](README.md)

## Why send feedback to the first layer?

Imagine a language model predicting the next word. An early layer produces a vector of information about the current token. Later layers can use a shortcut to read that vector directly. A small learned gate decides how much of it to add or subtract.

During training, information travels the other way too. When a prediction is poor, the model computes a gradient that tells each part of the network how changing it would affect the loss. The shortcut gives later layers a direct way to influence what the first layer learns to produce.

**Would the shortcut still help if later layers could read the vector but could never send feedback through that copy?**

## Change one thing during training

We trained a small language model on Python and English. For each of three random seeds, we held the shared starting weights, sequence of training examples and learning-rate schedule fixed across three versions.

| Version | Can later layers read the copy? | Can feedback travel through the copy? |
|---|:---:|:---:|
| Baseline | No | No |
| Detached | Yes | No |
| Signed | Yes | Yes |

Detached and Signed make identical predictions at identical weights. In Detached, the gate can still learn and the first layer still receives feedback through the rest of the network. Only the direct route through the copy is blocked. After training starts, the weights can diverge.

## The answer changes with training time

![Across three seeds, both models initially outperform baseline. By 200M tokens the detached model is near baseline and the signed model retains its advantage.](paper/figures/trajectory.png)

The dashed line is the baseline. Below it, a model predicts the same text more accurately on average. We measured loss in bits per byte, which accounts for the amount of text scored.

At **40 million tokens**, both versions with the shortcut beat the baseline. At **200 million tokens**, the detached version was back near baseline. The signed version still used **1.53% fewer bits per byte**. It beat the baseline in both Python and English on all three seeds.

Some evaluation passages also appeared in the training archive. We removed every window with an exact match of 129 consecutive tokens and repeated the comparison. The reduction was **1.56%**. Shorter matches and paraphrases can still slip through.

## Is a bigger gradient enough?

We returned to saved models at 40 million and 195 million tokens. For two seeds at each point, we continued training for 153 updates with the same examples and optimizer state.

One intervention restored the **direction** of the full feedback signal while keeping the original magnitude. Another changed only the **magnitude**, keeping the original direction. Restoring direction gave lower loss in all four comparisons. This points to the information carried by the feedback. It leaves open how the optimizer turns that signal into changes to the weights.

## What remains open?

The 68-million-parameter study stopped one fifth of the way through a longer schedule. The learning rate was still at 91.84% of its peak. A longer matched experiment could tell us whether the advantage survives as the learning rate falls.

We also tested whether the model could retrieve a number buried in a long passage of code. At 16K context with sliding windows and fixed query scaling, Signed got zero of 90 prompts right on every seed. The baseline got zero, zero and five. Better average prediction can coexist with poor recall.

[Earlier work on value reuse](https://aclanthology.org/2025.acl-long.1375/) already established that layers can reuse early values. Our experiment asks how much the return path matters while a model learns to use them. The clearest evidence appears in [the training curves](paper/trajectory.json) and [the short continuation experiments](paper/continuation_results.json).
