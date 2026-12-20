"""Build the original note or its expanded edition (--expanded)."""

import json
import sys
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
expanded = "--expanded" in sys.argv
dest = (
    HERE.parents[1]
    / "output/pdf"
    / (
        "feedback_and_value_reuse_expanded.pdf"
        if expanded
        else "feedback_and_value_reuse.pdf"
    )
)
pages = 22 if expanded else 5
if expanded:
    A = json.loads((HERE / "steady_summary.json").read_text())
    U = json.loads((HERE / "reuse_summary.json").read_text())
    RESILIENCE = (
        "The joint criterion was met."
        if U["training"]["decisions"]["resilience"]
        else "The joint criterion was not met."
    )
dest.parent.mkdir(exist_ok=True, parents=True)
S = json.loads((HERE / "route_summary.json").read_text())
R = S["confirm_200"]
C = S["clip"]
fonts = Path("/System/Library/Fonts/Supplemental")
for alias, f in (
    ("Sans", "Arial"),
    ("Bold", "Arial Bold"),
    ("Serif", "Georgia"),
    ("Title", "Georgia Bold"),
):
    pdfmetrics.registerFont(TTFont(alias, str(fonts / (f + ".ttf"))))
ink = "#132D3F"
muted = "#445D6B"
teal = "#006D66"
orange = "#B74923"
pale = "#EAF4F1"
line = "#CBDAD9"
W, H = 612, 792
p = canvas.Canvas(str(dest), pagesize=(W, H), invariant=True)
p.setTitle("Learning to rely on an early value in a recurrent language model")
p.setAuthor("Andrei Bucur")


def text(x, y, s, size=10, font="Sans", color=ink, right=False):
    p.setFillColor(HexColor(color))
    p.setFont(font, size)
    assert pdfmetrics.stringWidth(s, font, size) <= (x - 36 if right else W - 36 - x), s
    (p.drawRightString if right else p.drawString)(x, H - y, s)


def rect(x, y, w, h, c):
    p.setFillColor(HexColor(c))
    p.rect(x, H - y - h, w, h, stroke=0, fill=1)


def para(y, s, size=11, leading=16, color=ink, font="Serif", x=48, width=516):
    pp = Paragraph(
        s,
        ParagraphStyle(
            "body",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=HexColor(color),
        ),
    )
    _, h = pp.wrap(width, 750)
    assert y + h < 744, (y, h, s)
    pp.drawOn(p, x, H - y - h)
    return y + h


def header(n, topic):
    text(
        48,
        38,
        "ANCHORKDA    /    RESEARCH NOTE     •     13 DEC 2026",
        8.5,
        "Bold",
        teal,
    )
    text(564, 38, topic.upper(), 8.5, "Bold", muted, True)
    rect(48, 49, 516, 1, line)
    rect(48, 750, 516, 1, line)
    text(
        48,
        767,
        "Andrei Bucur     /     Independent research     /     Working draft",
        8.6,
        "Sans",
        muted,
    )
    text(564, 767, f"{n}   /   {pages}", 9, "Bold", teal, True)


def title(y, s):
    text(48, y, s, 21, "Title")


def heading(y, s):
    text(48, y, s, 13, "Bold", teal)


def table(y, heads, rows, widths, height=23, size=10):
    assert sum(widths) == 516
    for i, row in enumerate([heads] + rows):
        rect(48, y, 516, height, ink if not i else ("#F0F5F5" if i % 2 else "#FAFBFB"))
        x = 48
        for j, (s, w) in enumerate(zip(row, widths)):
            font = "Bold" if not i or not j else "Sans"
            assert pdfmetrics.stringWidth(s, font, size) < w - 10, (w, s)
            text(
                x + w - 8 if j else x + 8,
                y + height / 2 + 3.4,
                s,
                size,
                font,
                "#FFFFFF" if not i else ink,
                bool(j),
            )
            x += w
        y += height
    return y


def avg(q):
    return q["mean"]["avg"]


def ci(r, d=3):
    return f"[{r['lo']:.{d}f}, {r['hi']:.{d}f}]"


def number(v, d=4):
    return f"{v:.{d}f}"


def barplot(y):
    text(48, y, "Increase in prediction loss after editing the shortcut", 12, "Bold")
    for x, c, s in [(48, teal, "Full feedback"), (194, orange, "Blocked feedback")]:
        rect(x, y + 12, 9, 9, c)
        text(x + 15, y + 20, s, 9, "Bold", c)
    text(564, y + 20, "Bits per byte   /   lower is better", 9, "Sans", muted, True)
    for i, (k, label) in enumerate(
        [
            ("0.0", "Removed"),
            ("0.5", "Half strength"),
            ("direction", "Keep direction"),
            ("norm", "Keep length"),
        ]
    ):
        yy = y + 37 + i * 34
        text(48, yy + 13, label, 10, "Bold")
        for j, (key, c) in enumerate([("full_cost", teal), ("blocked_cost", orange)]):
            value = avg(R[k][key])
            w = value * 720
            rect(147, yy + 12 * j, w, 8, c)
            text(153 + w, yy + 8 + 12 * j, f"{value:.3f}", 8.7, "Bold", c)
    return yy + 26


header(1, "Training feedback and reliance")
text(48, 89, "Learning to rely on an early value", 25, "Title")
text(48, 122, "in a recurrent language model", 25, "Title")
text(48, 150, "ANDREI BUCUR     /     INDEPENDENT RESEARCH", 9, "Bold", teal)
f, b = (avg(R["0.0"][k]) for k in ("full_cost", "blocked_cost"))
ex = R["0.0"]["excess"]
benefit = avg(R["1.0"]["benefit"])
y = para(
    169,
    f"Two language models can have the same shortcut and learn to depend on it differently. We trained paired KDA hybrids with and without a direct gradient through reused values. After 200 million training tokens, full feedback lowered intact prediction loss by {benefit:.4f} bits per byte on a reserved sample. Removing the shortcut then cost {f:.3f} bits per byte with full feedback and {b:.3f} with the direct gradient blocked. Both training seeds showed this reversal.",
    11.4,
    16.3,
)
y = barplot(y + 29)
y = para(
    y + 3,
    "Figure 1. Each bar compares a modified model with its own intact prediction on the same 192 windows. Two seeds receive equal weight. The last two edits keep one property of the mixed value at each of eight layers. Their perturbation sizes differ.",
    9.3,
    12.6,
    muted,
    "Sans",
)
heading(y + 30, "A shortcut has two jobs")
y = para(
    y + 41,
    "During prediction, later layers can reuse a representation from the first layer. During training, the same connection also carries corrections directly back to the source. Blocking those corrections leaves every forward operation available. Training can then adapt the weights in different ways.",
)
y = para(
    y + 12,
    f"The extra deletion cost was {avg(ex):.3f} bits per byte, with a paired document interval of {ci(ex['mean'])}. This measures vulnerability to an intervention. It cannot be read as the portion of the training improvement caused by the shortcut. Only two training pairs were available at 68M.",
)
if expanded:
    y = para(
        y + 14,
        "On 180 windows after removing exact archive matches, deletion lowered top-one accuracy by 9.27 percentage points with feedback and 5.80 with blocking. The difference came almost entirely from losing more correct predictions. Eight small-model pairs also showed greater loss sensitivity under direct feedback.",
        10.8,
        15.2,
    )
else:
    y = para(
        y + 14,
        "The large deletion effect motivates a stricter control. Preserving the direction of the mixed value retained most of the model’s performance. When angular and radial edits were matched in size at the final recipient, the gap became small and uncertain.",
        10.8,
        15.2,
    )
p.showPage()

header(2, "Design and replication")
title(86, "One forward path, two training rules")
y = para(
    105,
    "The local hybrid has 67,643,720 parameters. Nine Kimi Delta Attention (KDA) blocks [7] are interleaved with three softmax attention blocks. Let s be the first KDA block’s value after causal convolution. At a later recurrent layer, a signed gate selects how much of s each head adds to its own raw value r.",
)
rect(48, y + 13, 516, 57, pale)
text(63, y + 36, "Full feedback", 10.5, "Bold", teal)
text(213, y + 36, "m = r + tanh(W h + b) × s", 11, "Serif")
text(63, y + 56, "Blocked feedback", 10.5, "Bold", teal)
text(213, y + 56, "m = r + tanh(W h + b) × stopgrad(s)", 11, "Serif")
y = para(
    y + 83,
    "Both rules allow the gate to learn. The ordinary path through the first block stays active. We compare seeds 42 and 137 in pairs with matched initialization and training batches. Archived checkpoints have 1,220 and 6,103 updates. At inference we multiply only the reused source by 0, 0.5 or 1. We never retrain after editing.",
)
heading(y + 28, "How much more does removal hurt after full feedback?")
rows = []
for k, label in [
    ("screen_40", "40M screen"),
    ("screen_200", "200M screen"),
    ("confirm_200", "200M confirmation"),
    ("confirm_200_clean", "200M filtered"),
]:
    z = S[k]["0.0"]["excess"]
    rows.append(
        [
            label,
            number(z["42"]["avg"]),
            number(z["137"]["avg"]),
            number(avg(z)),
            ci(z["mean"]),
        ]
    )
y = table(
    y + 40,
    ["Training / sample", "Seed 42", "Seed 137", "Mean", "95% interval"],
    rows,
    [155, 74, 79, 71, 137],
)
y = para(
    y + 9,
    "Table 1. For each seed subtract the blocked model’s deletion cost from the full model’s deletion cost. Positive values mean greater sensitivity after full feedback. The filtered row removes exact matches to the training archive. It reuses the confirmation sample.",
    9.4,
    12.6,
    muted,
    "Sans",
)
y = para(
    y + 13,
    f"On the confirmation sample, the excess cost was {ex['mean']['code']:.3f} for Python and {ex['mean']['eng']:.3f} for English. The seed-specific intervals were {ci(ex['42'])} and {ci(ex['137'])}. At half strength the pooled difference was just {avg(R['0.5']['excess']):.4f} {ci(R['0.5']['excess']['mean'], 4)}. Complete removal probes an extreme regime.",
)
heading(y + 28, "Connection to the earlier training experiment")
y = para(
    y + 39,
    "On a separate 1K evaluation at 200M tokens, full, blocked and ungated models scored 0.99638, 1.01214 and 1.01127 bits per byte. At 40M and 195M, restoring the gradient’s direction at fixed activation-gradient norm beat restoring its norm alone in four paired five-million-token branches. Those tests changed learning. The present edits change prediction at frozen weights.",
)
p.showPage()

header(3, "Forward interventions")
title(86, "Direction, length and edit size")
y = para(
    104,
    "At each recipient and for each token and head, we replace the mixed vector m by one of two alternatives. D keeps its direction and restores the raw length. N keeps its length and restores the raw direction. Here unit(x) divides by the vector norm with a floor of 1e−12. Later layers recompute their own inputs after each intervention.",
)
rect(48, y + 11, 516, 37, pale)
text(63, y + 35, "D = unit(m) × length(r)", 11, "Title", teal)
text(302, y + 35, "N = unit(r) × length(m)", 11, "Title", teal)
rows = []
for k, label in [("full", "Full feedback"), ("blocked", "Blocked feedback")]:
    z = R["geometry"][k + "_gap"]
    rows.append(
        [label]
        + [number(avg(R[e][k])) for e in ("1.0", "direction", "norm")]
        + [number(avg(z)), ci(z["mean"])]
    )
y = table(
    y + 65,
    ["Training", "Intact", "D", "N", "N − D", "95% interval"],
    rows,
    [125, 65, 58, 58, 66, 144],
)
y = para(
    y + 9,
    "Table 2. Lower loss is better. Retaining direction preserves much more of the intact result. Both the raw and mixed values are computed on the current forward pass. D and N carry different information and generally move the vector different distances.",
    9.4,
    12.6,
    muted,
    "Sans",
)
heading(y + 28, "A stricter test at one site")
y = para(
    y + 39,
    "At the final KDA layer only, all incoming activations are identical across edits. From m we move toward r’s direction on a sphere or toward r’s length along a radius. The shared distance is the smaller of the two straight-line distances to D and N. We skip degenerate directions. Positive gaps below mean the angular edit hurt more.",
)
rows = []
for age in (40, 200):
    for k, label in (("full", "full"), ("blocked", "blocked")):
        v = S[f"distance_{age}"]["matched"][k + "_gap"]
        rows.append(
            [f"{age}M  /  {label}"]
            + [number(1000 * v[j]["avg"], 2) for j in ("42", "137", "mean")]
            + [ci({j: 1000 * w for j, w in v["mean"].items()}, 2)]
        )
y = table(
    y + 12,
    ["Training", "Seed 42", "Seed 137", "Mean", "95% interval"],
    rows,
    [129, 77, 82, 72, 156],
    21,
)
y = para(
    y + 8,
    "Table 3. Angular minus radial loss in bits per 1,000 bytes, using the screening documents again. Both full-feedback gaps are positive at 200M, but the paired interval includes zero. The point estimates alone cannot establish greater sensitivity to angle. This control also changes the number and location of edited layers.",
    9.4,
    12.6,
    muted,
    "Sans",
)
heading(y + 26, "Why normalization matters")
y = para(
    y + 37,
    "For fixed keys, queries, decay and write coefficients, the recurrent state is linear in the sequence of values. Starting at zero, multiplying every value in one head by a constant c &gt; 0 scales every readout by c. RMS normalization then cancels that gain up to its stabilizer. Token-dependent gains still change the relative weight of earlier writes. This symmetry alone cannot predict the measured gap.",
    10.7,
    15,
)
p.showPage()

header(4, "A separate falsification test")
title(86, "Does gradient clipping explain transfer?")
y = para(
    106,
    "The earlier small scalar-decay model sometimes lost performance with direct feedback. Its gradients were clipped often, while the short 68M training interventions never reached the clipping threshold. We tested this explanation directly in the small model.",
)
heading(y + 27, "Six paired starts and 36 training runs")
y = para(
    y + 38,
    "Each start crossed three training rules with two clipping policies. The ungated model had 548,976 parameters. Both gated variants had 550,140. We matched shared initial tensors, batches and first losses. A four-layer byte model with width 96 and four heads trained for 240 updates of two 128-byte sequences. Each run saw 61,440 target bytes. Muon and AdamW used peak rates of 0.015 and 0.002, a 32-step warmup and cosine decay.",
)
rows = []
for rule, label in (("clip", "Norm limit 1"), ("free", "Unclipped")):
    v = C[rule]
    rows.append(
        [label]
        + [number(v["means"][j]) for j in ("base", "detached", "signed")]
        + [number(v["feedback"]["both"]["avg"])]
    )
y = table(
    y + 14,
    ["Policy", "Ungated", "Blocked", "Full", "Blocked − full"],
    rows,
    [111, 90, 90, 86, 139],
)
y = para(
    y + 9,
    "Table 4. Mean bits per byte on a separate panel of 256 Python and 256 English windows. Positive values in the final column favor direct feedback. Each policy favored direct feedback on three of the six starts.",
    9.4,
    12.6,
    muted,
    "Sans",
)
heading(y + 28, "Change in feedback benefit when clipping is removed")
y += 46
for i, (seed, v) in enumerate(
    zip((157, 307, 593, 827, 1151, 1543), C["interaction"]["both"]["seeds"])
):
    yy = y + 18 * i
    text(48, yy + 8, f"Seed {seed}", 9, "Sans", muted)
    rect(307, yy - 3, 1, 18, line)
    rect(307 + min(0, v * 2600), yy, abs(v * 2600), 9, teal if v > 0 else orange)
    text(564, yy + 8, f"{1000 * v:+.1f}", 9.5, "Bold", ink, True)
y = para(
    y + 114,
    "Figure 2. Bits per 1,000 bytes. Positive bars favor the hypothesis. Each observation is a difference of two paired loss gaps. Repeated evaluation windows do not increase the number of training seeds.",
    9.4,
    12.6,
    muted,
    "Sans",
)
q = C["interaction"]["both"]
y = para(
    y + 15,
    f"Clipping affected {100 * C['clipped_fraction']:.1f}% of updates under the norm limit. Removing it changed the feedback benefit by {q['avg']:.4f} bits per byte, with paired 95% Student interval {ci(q, 4)}. Only two seeds moved in the predicted direction. This wide interval leaves meaningful effects of either sign possible.",
)
y = para(
    y + 10,
    "The first value-projection update had almost identical direction across policies. Mean cosine fell to 0.019 over steps 81–240. This includes accumulated divergence between training trajectories. The test leaves scale, tokenizer, optimizer history and hybrid attention as open explanations.",
    10.6,
    15,
)
p.showPage()

if expanded:
    header(5, "Location of the effect")
    title(86, "Which layers rely on the shortcut?")
    y = para(
        104,
        "At eight recurrent layers, the model can add an early value to the current write. We remove that input at either the first four or the last four recipients, keeping all other computation live. We also try alternating recipients. The new interventions reuse the 200M checkpoints and 180 confirmation windows after archive filtering.",
    )
    D = U["depth"]["filtered"]
    heading(y + 28, "Loss increase after removing four of eight inputs")
    y += 46
    for i, (k, label) in enumerate(
        (
            ("early", "First four"),
            ("late", "Last four"),
            ("odd", "Odd sites"),
            ("even", "Even sites"),
        )
    ):
        yy = y + 36 * i
        text(48, yy + 14, label, 10, "Bold")
        for j, (group, c) in enumerate((("full", teal), ("blocked", orange))):
            value = avg(D[k][group])
            w = value * 940
            rect(140, yy + 12 * j, w, 8, c)
            text(145 + w, yy + 8 + j * 12, f"{value:.4f}", 9, "Bold", c)
    y = para(
        yy + 30,
        "Figure 3. Upper bars show full feedback. Lower bars show blocked feedback. Values are mean bits per byte over both training pairs. The first four and last four refer to the order of the eight destinations, excluding the source and the three softmax layers.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 26, "When both halves are removed")
    y = para(
        y + 36,
        "Define interaction as the cost of removing all eight inputs minus the two partial costs. A positive interaction means the full deletion is more damaging than adding the two separate penalties. The change in interaction between training rules is our primary test for this partition.",
    )
    rows = []
    for k, label in (
        ("early", "First four"),
        ("late", "Last four"),
        ("depth_interaction", "Interaction"),
        ("all", "All eight"),
    ):
        z = D[k]
        rows.append(
            [
                label,
                number(avg(z["full"])),
                number(avg(z["blocked"])),
                number(avg(z["excess"])),
                ci(z["excess"]["mean"]),
            ]
        )
    y = table(
        y + 12,
        ["Deleted sites", "Full", "Blocked", "Full − blocked", "95% interval"],
        rows,
        [125, 66, 74, 114, 137],
        22,
    )
    q = D["parity_interaction"]["excess"]
    y = para(
        y + 10,
        f"Table 5. The first three entries sum to the last in each numeric column before rounding, apart from the intervals. With alternating sites the interaction difference is {avg(q):+.4f} {ci(q['mean'])}. Each interval resamples documents with training runs fixed.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 14,
        "The large late-layer effect identifies where removal does the most damage. It leaves several explanations open. Gates may be larger there, later layers have fewer opportunities to compensate and the final loss is nonlinear. Joint removal alone cannot demonstrate active self-repair [8].",
    )
    p.showPage()

    header(6, "Local content of the shortcut")
    title(86, "What does the first layer send?")
    T = U["taps"]["filtered"]
    y = para(
        104,
        "The first recurrent block uses a causal convolution over four positions. We left its ordinary output intact and rebuilt only the copy sent to the other layers. In one version we kept the current token’s projection. In the other we kept the previous three. Both preserve the original bias and SiLU nonlinearity.",
    )
    rect(48, y + 13, 516, 55, pale)
    text(63, y + 34, "Intact copy", 10, "Bold", teal)
    text(
        193,
        y + 34,
        "SiLU(current projection × weight + past terms + bias)",
        10.5,
        "Serif",
    )
    text(63, y + 55, "Current token only", 10, "Bold", teal)
    text(193, y + 55, "SiLU(current projection × weight + bias)", 10.5, "Serif")
    y = para(
        y + 82,
        "With the past terms removed, the copied vector is a fixed function of the input token at that position. The gate is still context dependent. The remaining recurrent state and attention layers can still use the full preceding sequence. A token-specific value input also has precedents [9].",
    )
    heading(y + 26, "Loss increase on 91 archive-filtered screening windows")
    rows = []
    for k, label in (
        ("current", "Current only"),
        ("past", "Past only"),
        ("cut", "No copy"),
        ("short_current", "Toward current"),
        ("short_past", "Toward past"),
    ):
        z = T[k]
        rows.append(
            [
                label,
                number(avg(z["full"]), 5),
                number(avg(z["blocked"]), 5),
                ci(z["full"]["mean"], 5),
            ]
        )
    y = table(
        y + 38,
        ["Reused value", "Full", "Blocked", "Full, 95% interval"],
        rows,
        [132, 91, 92, 201],
        22,
    )
    y = para(
        y + 9,
        "Table 6. Changes in bits per byte relative to intact predictions. The last two rows take equal-length steps from the original toward each alternative. For each token and head the step is the smaller of the two edit lengths. The ordinary path never changes at the source.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    q = T["short_gap"]["full"]
    y = para(
        y + 14,
        f"For full feedback, mean squared edit distance divided by squared source length was {100 * T['current']['full_energy']:.2f}% for current only and {100 * T['past']['full_energy']:.1f}% for past only. After matching distances, the past-minus-current loss gap was {avg(q):+.5f} {ci(q['mean'], 5)}. The dramatic difference between the two complete edits reflects very different perturbations.",
        10.7,
        15,
    )
    heading(y + 26, "The initialization already favors the current token")
    y = para(
        y + 37,
        "The current coefficient starts at one, while each earlier tap starts with standard deviation 0.05. At 200M, earlier taps held 0.71% of first-value convolution weight energy under full feedback, 2.22% under blocking and 1.55% in the ungated models. These descriptive coefficients are distinct from activation energy. Neither the initialization nor the edit establishes a learned memory horizon.",
        10.7,
        15,
    )
    p.showPage()

    header(7, "Independent small-model training")
    title(86, "Can practice without the shortcut help?")
    V = U["training"]
    y = para(
        104,
        "Eight new paired starts tested a four-layer KDA hybrid with three recurrent blocks and one attention block. We trained six versions per start on the same byte batches. Each ran for 240 updates with the schedule on page 4. We checked equal shared weights and initial predictions. The gated models have 520,604 parameters, compared with 519,828 in the original.",
    )
    y = para(
        y + 10,
        "For each start, a mask removed the shortcut on 120 of 480 training sequences, shared across both recipients and all positions. There was no rescaling. A constant multiplier of 0.75 controlled for the average multiplier. Related work includes structured dropout [10]. We measured all gated versions at full strength and after removal on 512 new windows.",
    )
    rows = []
    for k, label in (
        ("base", "Original, ungated"),
        ("signed", "Full"),
        ("detached", "Blocked"),
        ("missing", "Full, 25% removed"),
        ("blocked_missing", "Blocked, 25% removed"),
        ("steady", "Full, fixed 0.75"),
    ):
        z = V[k]
        rows.append(
            [label, number(z["1.0"]["both"]["avg"])]
            + (
                ["—", "—"]
                if k == "base"
                else [
                    number(z["0.0"]["both"]["avg"]),
                    number(z["penalty"]["both"]["avg"]),
                ]
            )
        )
    y = table(
        y + 15,
        ["Training rule", "Intact", "Removed", "Penalty"],
        rows,
        [224, 93, 99, 100],
        22,
    )
    y = para(
        y + 9,
        "Table 7. Mean loss in bits per byte across eight starts. The original has no removable shortcut. The fixed 0.75 model is evaluated here at full strength, with its matched inference scale reported separately in the supplement.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 25, "Did the larger model’s feedback effect transfer?")
    q = V["excess"]["both"]
    y = para(
        y + 36,
        f"The additional deletion cost under full feedback was {q['avg']:+.5f} bpb {ci(q, 5)}. Full feedback increased the penalty on {q['wins']} of eight starts. The interval is a paired Student interval over training starts. The small test changes tokenization, training exposure and depth together. It cannot provide a third seed at 68M.",
    )
    heading(y + 26, "A smaller penalty can conceal a worse model")
    a = V["missing_intact_cost"]["both"]
    b = V["missing_cut_benefit"]["both"]
    y = para(
        y + 37,
        f"Training with removal changed intact loss by {a['avg']:+.5f} {ci(a, 5)} and saved {b['avg']:+.5f} {ci(b, 5)} when the shortcut was absent. We required a positive lower bound for the saving and an upper bound below +0.010 bpb for the intact cost. {RESILIENCE}",
        10.8,
        15.2,
    )
    p.showPage()

    header(8, "Independent confirmation")
    title(86, "Does a weaker shortcut help?")
    y = para(
        104,
        "The fixed 0.75 control looked promising in the first experiment. With the shortcut removed, it saved 0.00711 bits per byte compared with full training. This comparison emerged after looking at the data. We tested the same prediction again with eight further starts and a separate evaluation panel.",
    )
    y = para(
        y + 10,
        "We trained the ungated original and both feedback models on equal batches. The attenuated version multiplied the shared value by 0.75 during training and ordinary prediction. The full model used 1. We then removed the shortcut from each at prediction time. The 512 windows come from the earlier scalar-decay study and have no ID overlap with the selection panel.",
    )
    heading(y + 26, "Absolute improvement after the shortcut is removed")
    y += 39
    for i, (seed, delta) in enumerate(
        zip(
            (2609, 2683, 2741, 2819, 2887, 2963, 3011, 3083),
            A["cut_saving"]["both"]["seeds"],
        )
    ):
        yy = y + 18 * i
        text(48, yy + 9, f"Seed {seed}", 9.2, "Sans", muted)
        rect(306, yy - 3, 1, 18, line)
        w = delta * 174 / max(map(abs, A["cut_saving"]["both"]["seeds"]))
        rect(306 + min(0, w), yy, abs(w), 10, teal if w > 0 else orange)
        text(564, yy + 9, f"{delta * 1000:+.2f}", 9.5, "Bold", ink, True)
    y = para(
        yy + 25,
        "Figure 4. Positive values favor attenuation. Units are bits saved per 1,000 bytes. Each start pairs models on shared initial weights and training batches. These eight starts are independent of selection.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    rows = []
    for k, label in (
        ("cut_saving", "Saving after removal"),
        ("ordinary_cost", "Cost with shortcut intact"),
        ("ordinary_vs_base", "Intact saving over original"),
        ("cut_vs_base", "Cut saving over original"),
    ):
        d = A[k]["both"]
        rows.append([label, number(d["avg"], 5), ci(d, 5), f"{d['wins']}/8"])
    y = table(
        y + 13,
        ["Comparison", "Mean", "95% interval", "Positive"],
        rows,
        [190, 84, 165, 77],
        22,
    )
    y = para(
        y + 9,
        "Table 8. Paired confirmation results in bits per byte. We required a positive lower bound for the first row and an upper bound below +0.010 bpb for the second. Evidence for an intact upgrade additionally requires lower loss than both the full and ungated models.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 26, "Decision")
    verdict = (
        "Attenuation passed the joint resilience test."
        if A["resilient"]
        else "Attenuation failed to meet the joint resilience criterion."
    )
    verdict += (
        " It also improved ordinary prediction over both controls."
        if A["upgrade"]
        else " The comparison did not establish an ordinary prediction gain over both controls."
    )
    y = para(
        y + 37,
        verdict + " The selection and confirmation results stay separate.",
        10.7,
        15,
    )
    y = para(
        y + 10,
        "The full shortcut beat the ungated original on all eight new starts, saving 0.01343 bpb [0.00593, 0.02093]. This secondary comparison changes both forward access and training feedback.",
        10.7,
        15,
    )
    p.showPage()

    header(9, "Training the simplified connection")
    title(86, "Can we simplify the shortcut from day one?")
    L = json.loads((HERE / "local_summary.json").read_text())
    y = para(
        104,
        "A trained model tolerated removing the preceding three inputs from its reused value. A separate experiment showed greater sensitivity to losing later destinations. We trained three variants from initialization to test whether those observations translate into a simpler model.",
    )
    y = para(
        y + 10,
        "We used the same eight starts, training batches and evaluation windows as on page 7. We reused the full and ungated runs and added 24 runs. These are exploratory comparisons. All versions keep the complete first-layer convolution on the ordinary path. Only the copy and its destinations change.",
    )
    heading(y + 27, "Two choices for the source and two for the destinations")
    opts = (
        ("signed", "Four positions, both"),
        ("current", "Current token, both"),
        ("late", "Four positions, final"),
        ("current_late", "Current token, final"),
    )
    rows = []
    for key, label in opts:
        r = L[key]
        rows.append(
            [label]
            + [
                number(r[k]["both"]["avg"], 5)
                for k in ("intact", "cut", "penalty", "cost")
            ]
        )
    y = table(
        y + 39,
        ["Source and recipients", "Intact", "Cut", "Penalty", "Cost vs full"],
        rows,
        [175, 81, 78, 82, 100],
    )
    y = para(
        y + 9,
        "Table 9. Loss in bits per byte. Both recipients are the second and third recurrent blocks. The last two variants remove one gate, reducing the parameter count by 388 to 520,216. The current-only variants reuse the source projection and its gradient. No speedup was measured.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 26, "How much quality did each restriction preserve?")
    y = para(
        y + 37,
        "A candidate had to beat the ungated control and stay within 0.010 bpb of full training using paired 95% bounds. The control matters because the tolerance exceeds the mean improvement of the full model over the original in this panel.",
    )
    rows = []
    for key, label in opts[1:]:
        r = L[key]
        rows.append([label, ci(r["cost"]["both"], 5), ci(r["benefit"]["both"], 5)])
    y = table(
        y + 12, ["Variant", "Cost vs full", "Saving vs ungated"], rows, [168, 173, 175]
    )
    y = para(
        y + 9,
        "Table 10. Paired 95% intervals. The upper cost bound must be below +0.010 and the lower saving bound above zero. Restricting destinations also removes one feedback path during training. These data cannot separate its forward and backward contributions.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 25, "Check on the second panel")
    passed = [label.lower() for key, label in opts[1:] if L[key]["passes"]]
    assert len(passed) == 3
    check = json.loads((HERE / "current_summary.json").read_text())["current"]
    cost = check["cost"]["both"]
    benefit2 = check["benefit"]["both"]
    verdict = "met" if check["passes"] else "did not meet"
    y = para(
        y + 36,
        f"All three variants met both criteria on the first panel. None was clearly better than full training. We selected the current-only copy with both recipients for eight additional fits on the second panel. Its cost versus full was {cost['avg']:+.5f} {ci(cost, 5)}. It beat the ungated model in {benefit2['wins']} of eight starts, saving {benefit2['avg']:.5f} {ci(benefit2, 5)}. It {verdict} both criteria there. The second panel’s reference outcomes were already known.",
        10.6,
        14.4,
    )
    p.showPage()

    header(10, "Control study   /   fixed token codes")
    title(86, "Does a fixed code for each token suffice?")
    first = json.loads((HERE / "codebook_summary.json").read_text())
    second = json.loads((HERE / "codebook_check.json").read_text())
    y = para(
        104,
        "We trained three controls on the first eight starts. Blocking stops direct feedback while the source still learns in the ordinary network. Frozen codes store each byte’s initial value. A single vector gives every byte the same code, matching the initial root mean square length per head.",
    )
    y = para(
        y + 10,
        "All models keep contextual gates and 520,604 trainable parameters. Frozen codes add 24,576 fixed scalars and the shared vector adds 96. Prior studies froze inputs. We change only the copy.",
    )
    heading(y + 27, "The primary comparison was inconclusive")

    def score_line(panel, arm, label):
        r = panel[arm]
        gain = r["benefit"]["both"]
        return [
            label,
            number(gain["avg"], 5),
            ci(gain, 5),
            f"{gain['wins']}/8",
            number(r["penalty"]["both"]["avg"], 5),
        ]

    rows = [
        score_line(first, a, t)
        for a, t in [
            ("current", "Live"),
            ("blocked", "Blocked"),
            ("frozen", "Frozen codes"),
            ("shared", "Single vector"),
        ]
    ]
    y = table(
        y + 38,
        ["First panel", "Saving", "95% interval", "Wins", "Cut cost"],
        rows,
        [125, 78, 157, 65, 91],
    )
    y = para(
        y + 9,
        "Table 11. Savings over the ungated model and deletion costs in bits per byte. Intervals use eight paired starts without multiplicity adjustment. Both panels reuse known live and ungated scores.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    q = first["identity"]["both"]
    e = first["evolution"]["both"]
    y = para(
        y + 11,
        f"Single-vector loss minus frozen-code loss was {q['avg']:+.6f} {ci(q, 6)}. The interval spans gains and harms comparable to the live shortcut’s entire benefit. The frozen table also trailed the evolving blocked source by {e['avg']:.5f} {ci(e, 5)} on average. Neither difference resolves which source property matters.",
    )
    heading(y + 27, "A second test of the blocked copy")
    y = para(
        y + 38,
        "Only blocking met both first-panel bounds, a positive saving and a cost below 0.010 bpb relative to live. The written rule selected it for eight more runs.",
    )
    rows = []
    for label, study in (("First", first), ("Second", second)):
        r = study["blocked"]
        rows.append(
            [
                label,
                ci(r["benefit"]["both"], 5),
                ci(r["cost"]["both"], 5),
                "Yes" if r["passes"] else "No",
            ]
        )
    y = table(
        y + 11,
        ["Panel", "Saving vs ungated", "Cost vs live", "Pass"],
        rows,
        [88, 177, 177, 74],
    )
    y = para(
        y + 9,
        "Table 12. Paired 95% intervals. The second panel uses other starts and documents.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 11,
        "The blocked model beat the ungated control in only four second-panel starts. Live beat blocked in seven of eight on each panel, with uncertain mean gains. In an exploratory comparison, live training increased removal cost by 0.00333 bpb [0.00106, 0.00560] and 0.00206 [0.00025, 0.00387] respectively. Reliance was more consistent than the average accuracy gain.",
        10.6,
        14.4,
    )
    for x, label, url in [
        (
            48,
            "Frozen embeddings • EMNLP 2020",
            "https://aclanthology.org/2020.emnlp-main.696/",
        ),
        (288, "Fixed token codes • Bochkov 2026", "https://arxiv.org/abs/2610.04002"),
    ]:
        text(x, y + 20, label, 9.2, "Bold", teal)
        p.linkURL(url, (x, H - y - 24, x + 210, H - y - 9), relative=0, thickness=0)
    assert y + 20 < 743
    p.showPage()

    header(11, "Evidence from top choices")
    title(86, "Does removal change the predicted token?")
    ch = json.loads((HERE / "choice_summary.json").read_text())
    tm = json.loads((HERE / "choice_time_summary.json").read_text())
    q = ch["200"]

    def value_at(group, key, scale=100):
        return q[group][key]["mean"]["avg"] * scale

    def points(row):
        return (
            f"{100 * row['avg']:+.2f} [{100 * row['lo']:+.2f}, {100 * row['hi']:+.2f}]"
        )

    y = para(
        104,
        "A model can assign the target less probability while keeping the same first choice. We replayed the 200M checkpoints to distinguish these effects. The 180 confirmation windows without exact archive matches contain 23,040 next-token decisions per model. The same targets are used in each condition.",
    )
    heading(y + 26, "Top-one accuracy and changes of first choice")
    rows = []
    for group, label in (("full", "Full"), ("blocked", "Blocked")):
        rows.append(
            [label]
            + [f"{value_at(group, k):.2f}%" for k in ("acc1", "acch", "acc0", "flip")]
            + [f"{value_at(group, 'accuracy_cost'):.2f}"]
        )
    y = table(
        y + 37,
        ["Feedback", "Intact", "Half", "Removed", "Changed", "Drop (pp)"],
        rows,
        [98, 72, 70, 95, 89, 92],
    )
    y = para(
        y + 9,
        "Table 13. Changed counts any change in the top token after removal, including wrong-to-wrong changes. Drop is the loss of correct choices in percentage points. Equal weight per domain and per pair.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    extra = q["excess"]["accuracy_cost"]
    y = para(
        y + 11,
        f"The extra accuracy drop under full feedback was {points(extra['mean'])} points. The two pairs gave {extra['42']['avg'] * 100:+.2f} and {extra['137']['avg'] * 100:+.2f}. The prespecified sign and interval rule {'passed' if ch['passes'] else 'failed'}. Intervals resample documents only. The original aggregate losses were known when we designed the test.",
    )
    heading(y + 27, "Which predictions account for the loss increase?")
    rows = []
    for k, label in (
        ("retained", "Still correct"),
        ("lost", "Correct to wrong"),
        ("gained", "Wrong to correct"),
        ("same_wrong", "Same wrong choice"),
        ("changed_wrong", "Different wrong choice"),
    ):
        rows.append(
            [label]
            + [f"{value_at(g, k):.2f}%" for g in ("full", "blocked")]
            + [f"{value_at(g, k + '_loss', 1):+.4f}" for g in ("full", "blocked")]
        )
    y = table(
        y + 38,
        ["Transition", "Full share", "Blocked share", "Full loss", "Blocked loss"],
        rows,
        [152, 82, 102, 83, 97],
        height=21,
        size=9.6,
    )
    y = para(
        y + 9,
        "Table 14. Loss columns are contributions in bits per byte. Each divides the group’s change in target log loss by the whole window’s target bytes. Columns sum to each model’s total removal cost before rounding.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 26, "Did the feedback difference grow with training?")
    g = tm["growth"]["excess"]["accuracy_cost"]
    y = para(
        y + 37,
        f"On 91 separate screening windows, the extra accuracy drop was {points(tm['40']['excess']['accuracy_cost']['mean'])} points at 40M tokens and {points(tm['200']['excess']['accuracy_cost']['mean'])} at 200M. The paired change was {points(g['mean'])} points. The growth criterion {'passed' if tm['passes'] else 'failed'}. These snapshots share a training trajectory within each model.",
    )
    p.showPage()

    header(12, "Interpreting the loss curve")
    title(86, "Why does the second half hurt more?")
    y = para(
        104,
        "Halving the copy changes an internal signal. It need not move the final prediction scores, or logits, halfway between their endpoints. Even if it does, log loss is convex in those scores. A curved loss by itself cannot tell us how much the network changed.",
    )
    heading(y + 27, "A control using exactly the same predictions")
    y = para(
        y + 38,
        "Let L1, Lh and L0 be the losses with the copy intact, halved and removed. Form one more prediction from the arithmetic mean of the intact and removed logits for each prefix. Call its loss Lm. This requires two forward passes and serves only as a diagnostic.",
    )
    rect(48, y + 13, 516, 63, pale)
    text(63, y + 38, "Total curvature", 10.5, "Bold", teal)
    text(221, y + 38, "(L1 + L0) / 2 − Lh", 11, "Serif")
    text(63, y + 61, "Log loss + path", 10.5, "Bold", teal)
    text(221, y + 61, "[(L1 + L0) / 2 − Lm]  +  [Lm − Lh]", 11, "Serif")
    y = para(
        y + 89,
        "The first term is the Bhattacharyya distance in bits between the two predicted distributions, summed over targets and divided by target bytes. It depends only on the endpoint distributions. The second compares the actual half-strength prediction with the logit midpoint. It can be negative.",
    )
    heading(y + 27, "Curvature on the 180 confirmation windows")
    rows = []
    for group, label in (
        ("full", "Full"),
        ("blocked", "Blocked"),
        ("excess", "Difference"),
    ):
        rows.append(
            [label]
            + [f"{value_at(group, k, 1):+.5f}" for k in ("bend", "convex", "path")]
            + [ci(q[group]["path"]["mean"], 4)]
        )
    y = table(
        y + 38,
        ["Feedback", "Total", "Log loss", "Path", "Path, 95% interval"],
        rows,
        [100, 76, 80, 78, 182],
    )
    y = para(
        y + 9,
        "Table 15. All terms are in bits per byte. The difference row subtracts the blocked-feedback model within each seed. The two terms are an accounting identity. They do not measure separate training mechanisms.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 13,
        "With full feedback, the convexity of log loss accounts for 63% of the observed curvature. Halving the shortcut also beats the logit midpoint by 0.072 bits per byte. Convexity alone therefore leaves a substantial part of this effect unexplained.",
    )
    heading(y + 27, "What about confidence on unchanged mistakes?")
    u, v = q["full"]["confidence"], q["blocked"]["confidence"]
    y = para(
        y + 38,
        f"When the same wrong token remained on top, its mean probability moved from {u['before'] * 100:.2f}% to {u['after'] * 100:.2f}% with full feedback and from {v['before'] * 100:.2f}% to {v['after'] * 100:.2f}% with blocking. The subsets differ between models. These conditional means cannot establish calibration.",
    )
    text(
        48,
        y + 24,
        "Identity   /   Nielsen and Boltz, The Burbea-Rao and Bhattacharyya centroids",
        9.2,
        "Bold",
        teal,
    )
    p.linkURL(
        "https://arxiv.org/abs/1004.5049",
        (48, H - y - 29, 528, H - y - 12),
        relative=0,
        thickness=0,
    )
    assert y + 24 < 744
    p.showPage()

    header(13, "Choosing a recipient")
    title(86, "Can we choose which layer relies on the copy?")
    steer = json.loads((HERE / "steer_summary.json").read_text())
    y = para(
        104,
        "We trained six versions of the small hybrid from each of eight new starts. Within a start they shared initial weights and 61,440 training targets. We reused the evaluation windows on page 7.",
    )
    y = para(
        y + 10,
        "The second and fourth blocks receive a copy of the first block’s value. We either allow the copy to send feedback from just one recipient, or penalize the other recipient’s squared gate output. All versions keep both forward connections and 520,604 trainable parameters.",
    )
    heading(y + 26, "Cost of removing each input after training")
    rows = []
    for arm, label in [
        ("full", "Both returns"),
        ("neither", "Neither return"),
        ("return_early", "Early return only"),
        ("return_late", "Late return only"),
        ("favor_early", "Penalize late gate"),
        ("favor_late", "Penalize early gate"),
    ]:
        d = steer["arms"][arm]
        rows.append(
            [label]
            + [
                number(d[k]["both"]["avg"], 5)
                for k in (
                    "intact",
                    "early_penalty",
                    "late_penalty",
                    "both_penalty",
                    "both",
                )
            ]
        )
    y = table(
        y + 37,
        ["Training", "Intact", "Early cost", "Late cost", "Joint cost", "Both cut"],
        rows,
        [141, 71, 77, 75, 78, 74],
        height=21,
        size=9.4,
    )
    y = para(
        y + 9,
        "Table 16. Intact and both cut are absolute losses in bits per byte. Costs subtract each variant’s own intact loss. The joint cost can differ from the sum of the two single cuts. Penalty training adds 0.1 times the discouraged gate’s mean squared output to cross-entropy in nats.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 26, "Swap the assignment and measure both directions")
    y = para(
        y + 37,
        "For each recipient, compare its removal cost when favored with the cost when the other site is favored. Both lower bounds must be positive. Both intact losses must also stay within 0.010 bits per byte of ordinary full feedback by the upper bounds. The tolerance is pragmatic and can absorb small harms.",
    )
    rows = []
    for method, label in (("return", "Return"), ("favor", "Penalty")):
        for site in ("early", "late"):
            d = steer[method]
            rows.append(
                [
                    label + " • " + site,
                    ci(d[site + "_shift"]["both"], 5),
                    ci(d[site + "_cost"]["both"], 5),
                ]
            )
    y = table(
        y + 12,
        ["Method and favored site", "Shift in removal cost", "Intact cost vs full"],
        rows,
        [150, 182, 184],
        height=21,
    )
    y = para(
        y + 9,
        "Table 17. Paired 95% Student intervals over training starts. The shift compares opposite training assignments. The intact cost compares each version with full feedback.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 12,
        "Only the penalty reversed which input hurt more to remove. Both methods failed the quality criterion. Selective feedback increased average intact loss in both directions.",
        10.6,
        14.4,
    )
    p.showPage()

    header(14, "Suppression and adaptation")
    title(86, "Does the remaining layer take over?")
    y = para(
        104,
        "Making one connection nearly silent could reverse the model’s preference even if the remaining layer learned nothing new. A stronger test asks whether the favored layer becomes more consequential than it was under ordinary full feedback.",
    )
    heading(y + 26, "Comparison with the unmodified model")
    rows = []
    for method, label in (("return", "Return"), ("favor", "Penalty")):
        for site, other in (("early", "late"), ("late", "early")):
            d = steer[method]
            rows.append(
                [
                    label + " • " + site,
                    ci(d[site + "_increase"]["both"], 5),
                    ci(d[other + "_decrease"]["both"], 5),
                ]
            )
    y = table(
        y + 37,
        ["Method and favored site", "Favored increase", "Other site decrease"],
        rows,
        [150, 182, 184],
        height=21,
    )
    y = para(
        y + 9,
        "Table 18. Positive values mean that the favored site gained sensitivity or the other site lost sensitivity. The stronger redistribution claim requires all four lower bounds for a method to exceed zero. Units are bits per byte.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 12,
        "The discouraged gate became nearly silent. The favored input did not reliably gain influence versus full feedback in either direction. A change of preference is therefore compatible with suppression alone.",
    )
    heading(y + 27, "Give both models access to exactly one site")
    y = para(
        y + 38,
        "After inspecting two starts, we specified a control for the remaining six. We removed the discouraged site in both the penalty-trained model and the ordinary model. We also compared them with both sites removed to check for gains unrelated to the retained site.",
    )
    rows = []
    for site in ("early", "late"):
        d = steer["restricted"][site]
        rows.append(
            [site.title()]
            + [
                ci(d[k]["both"], 4)
                for k in ("matched_saving", "general_saving", "selective")
            ]
        )
    y = table(
        y + 13,
        ["Retained", "Matched saving", "Neither available", "Difference"],
        rows,
        [84, 143, 145, 144],
        height=22,
        size=9.2,
    )
    y = para(
        y + 9,
        "Table 19. Positive savings favor the trained intervention. The last column subtracts savings when neither input is available. These six starts overlap the primary experiment. The intervals are exploratory.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 12,
        "Neither direction showed a clear advantage over simply switching off the same input at evaluation. This control found no evidence that training taught the remaining layer to take over.",
    )
    heading(y + 26, "Limits on the claim")
    y = para(
        y + 37,
        "These measurements concern dependence on a particular input in small byte models. Neither intervention identifies where particular facts are stored or demonstrates faster inference. Prior work includes gradient masking and residual gate regularization.",
        10.6,
        14.4,
    )
    for x, label, url in [
        (48, "Gradient Routing • 2024", "https://arxiv.org/abs/2410.04332"),
        (280, "What Layers When • ICLR 2026", "https://arxiv.org/abs/2510.13876"),
    ]:
        text(x, y + 21, label, 9.2, "Bold", teal)
        p.linkURL(url, (x, H - y - 25, x + 206, H - y - 10), relative=0, thickness=0)
    assert y + 21 < 744
    p.showPage()

    header(15, "Follow-up on a second panel")
    title(86, "Does the gate penalty hold up on new starts?")
    rep = json.loads((HERE / "steer_repeat_summary.json").read_text())
    y = para(
        104,
        "After the first four complete starts, the version leaving the late gate free looked promising. We recorded a follow-up before fitting any new starts. Eight more initializations, different evaluation documents and the same training pool gave 24 new fits. We kept both directions and the 0.1 penalty unchanged. Both evaluation panels had been used in earlier work.",
    )
    heading(y + 27, "Removal costs and ordinary prediction quality")
    rows = []
    for arm, label in [
        ("full", "Both returns"),
        ("favor_early", "Penalize late gate"),
        ("favor_late", "Penalize early gate"),
    ]:
        d = rep["arms"][arm]
        rows.append(
            [label]
            + [
                number(d[k]["both"]["avg"], 5)
                for k in (
                    "intact",
                    "early_penalty",
                    "late_penalty",
                    "both_penalty",
                    "both",
                )
            ]
        )
    y = table(
        y + 38,
        ["Training", "Intact", "Early cost", "Late cost", "Joint cost", "Both cut"],
        rows,
        [141, 71, 77, 75, 78, 74],
        height=22,
        size=9.4,
    )
    y = para(
        y + 9,
        "Table 20. Definitions and units match Table 16. The same 512 windows are used in each follow-up condition. The pairs within a panel share their training draws. We keep the panels separate.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    rows = []
    for site in ("early", "late"):
        d = rep["favor"]
        rows.append(
            [
                site.title(),
                ci(d[site + "_shift"]["both"], 5),
                ci(d[site + "_cost"]["both"], 5),
            ]
        )
    y = table(
        y + 16,
        ["Favored input", "Shift in removal cost", "Intact cost vs full"],
        rows,
        [136, 188, 192],
        height=22,
    )
    y = para(
        y + 9,
        "Table 21. Paired 95% intervals over the second set of eight starts. Each shift compares the named site under opposite assignments. Positive intact cost means worse predictions.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 12,
        "Both shifts were positive on all eight new starts and the preference reversed again. The intact upper bound was 0.00643 for favoring early but 0.01596 for favoring late. Only the former fell below 0.010. Neither direction showed selective adaptation with matched access.",
    )
    heading(y + 27, "Can the model do better when both inputs are gone?")
    rows = []
    for panel, label in [(steer, "First"), (rep, "Second")]:
        d = panel["favor"]
        rows.append(
            [
                label,
                ci(d["late_cut_saving"]["both"], 5),
                ci(d["late_penalty_reduction"]["both"], 5),
            ]
        )
    y = table(
        y + 38,
        ["Panel", "Both cut, absolute saving", "Reduction in removal cost"],
        rows,
        [96, 210, 210],
        height=22,
    )
    y = para(
        y + 9,
        "Table 22. Leaving the late gate free. A smaller removal cost can result from worse ordinary predictions. We required positive lower bounds in both columns and an upper intact cost below 0.010 bits per byte.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 12,
        "The relative removal cost shrank on both panels. Neither interval for absolute savings excluded zero. The selected candidate failed the robustness rule. The experiment demonstrates control by suppression, with no established transfer or guarantee of preserved quality.",
    )
    p.showPage()

    header(16, "Frozen model repair")
    title(86, "Can one connection compensate for another?")
    replay = json.loads((HERE / "repair_summary.json").read_text())
    fresh = json.loads((HERE / "repair_new_summary.json").read_text())
    y = para(
        104,
        "We removed the early or late input and trained the other connection to imitate the intact model. We froze everything else. Every repair started at the same predictions as the damaged model.",
    )
    heading(y + 27, "Three repairs from the same teacher")
    y = para(
        y + 38,
        "We adjusted the surviving gate’s 388 parameters or added a separate 24 × 24 matrix A to each of four heads. The new value v + vA passes through the original gate. All 2,304 new parameters start at zero. Both variants minimize forward KL from the intact model. A third fits the same matrices using true next-byte labels.",
    )
    y = para(
        y + 10,
        "We used AdamW for 64 updates at 0.003 with no weight decay. The batches replay 16,384 targets from the teacher’s training data. The first eight teachers reproduced the earlier scores exactly. Eight new teachers used different starts on the second panel. Neither evaluation panel was fresh.",
    )
    heading(y + 26, "Held-out loss saved with one input missing")
    rows = []
    for panel, label in ((replay, "Replay"), (fresh, "Fresh")):
        for site in ("early", "late"):
            d = panel[site]
            rows.append(
                [label, site.title(), number(d["original_gap"]["both"]["avg"], 5)]
                + [
                    number(d[m]["saving"]["both"]["avg"], 5)
                    for m in ("gate", "matrix", "labels")
                ]
            )
    y = table(
        y + 37,
        ["Starts", "Survivor", "Original gap", "Gate", "Matrix", "Labels"],
        rows,
        [79, 83, 100, 80, 87, 87],
        height=22,
        size=9.6,
    )
    y = para(
        y + 9,
        "Table 23. The gap is the cost of losing the other input. Positive savings mean lower loss than the same model with that input removed. All values are bits per byte. Removing the repaired input as well exactly reproduced the unmodified model’s logits at that access for every evaluated position.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 27, "Does the teacher-trained matrix qualify?")
    rows = []
    for panel, label in ((replay, "Replay"), (fresh, "Fresh")):
        for site in ("early", "late"):
            d = panel[site]["matrix"]
            rows.append(
                [label + " • " + site]
                + [ci(d[k]["both"], 5) for k in ("saving", "kl_saving", "intact_cost")]
            )
    y = table(
        y + 38,
        ["Surviving input", "Loss saved", "KL reduced", "Restored cost"],
        rows,
        [112, 132, 134, 138],
        height=21,
        size=9.2,
    )
    y = para(
        y + 9,
        "Table 24. Paired 95% intervals over eight starts. Partial repair requires positive lower bounds for both savings and an upper cost below 0.010 after restoration. Full replacement also requires a residual upper bound below 0.001 relative to the intact teacher.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 10,
        "Only the late survivor on fresh starts passed. Its saving barely cleared zero, and its upper restored cost of 0.00528 exceeded the stricter 0.005 limit. No case met the replacement rule.",
        10.4,
        14,
    )
    p.showPage()

    header(17, "Imitation and prediction")
    title(86, "Imitating a model and predicting the next byte")
    y = para(
        104,
        "We trained identical matrices on teacher predictions or true next bytes. Both methods used the same prefixes and update count. Generating teacher predictions cost extra compute.",
    )
    heading(y + 26, "Teacher targets versus true labels")
    rows = []
    for panel, label in ((replay, "Replay"), (fresh, "Fresh")):
        for site in ("early", "late"):
            d = panel[site]
            rows.append(
                [
                    label + " • " + site,
                    ci(d["matrix"]["over_labels"]["both"], 5),
                    number(d["matrix"]["agreement_gain"]["both"]["avg"] * 100, 3),
                    number(d["labels"]["agreement_gain"]["both"]["avg"] * 100, 3),
                ]
            )
    y = table(
        y + 37,
        [
            "Surviving input",
            "Loss saving, teacher vs labels",
            "Teacher (pp)",
            "Labels (pp)",
        ],
        rows,
        [119, 197, 105, 95],
        height=22,
        size=9.5,
    )
    y = para(
        y + 9,
        "Table 25. Negative loss differences favor labels. The final columns give changes in agreement with the intact model’s top choice after each repair, in percentage points. Agreement differs from accuracy against the true byte.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 11,
        "Labels beat imitation on loss in both directions for every teacher. The 32 comparisons share 16 teachers. Imitation reduced divergence in every pair, even when prediction loss rose.",
    )
    heading(y + 26, "Is the improvement specific to the missing input?")
    y = para(
        y + 37,
        "We restored the missing input and kept the repair. Extra saving subtracts the improvement after restoration from the improvement under damage. We excluded the two replay starts that prompted this check.",
    )
    rows = []
    for panel, label in ((replay, "Six"), (fresh, "Eight")):
        for site in ("early", "late"):
            d = panel["specificity"][site]
            rows.append(
                [label + " • " + site]
                + [ci(d[m]["extra"]["both"], 4) for m in ("matrix", "labels")]
                + [ci(d["labels"]["restored"]["both"], 4)]
            )
    y = table(
        y + 11,
        ["Starts and site", "Teacher extra", "Labels extra", "Labels restored"],
        rows,
        [110, 133, 134, 139],
        height=21,
        size=9.2,
    )
    y = para(
        y + 9,
        "Table 26. Paired 95% intervals in bits per byte. The final column measures the saving from the label-trained matrix when both sites are available. These exploratory intervals are unadjusted.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 11,
        "Imitation had greater extra saving than labels in every retained pair. A loss after restoration can inflate that measure. We required both savings to clear zero and the upper restored cost to stay below 0.010. Only the late survivor on fresh starts passed for imitation.",
    )
    y = para(
        y + 10,
        "We knew which input failed. Automatic recovery and speed gains remain untested.",
        10.4,
        14,
    )
    for x, label, url in [
        (48, "Knowledge distillation • 2015", "https://arxiv.org/abs/1503.02531"),
        (239, "APT • ICML 2024", "https://proceedings.mlr.press/v235/zhao24g.html"),
        (396, "SHIFT-LLM • 2026", "https://arxiv.org/abs/2608.25068"),
    ]:
        text(x, y + 21, label, 9.2, "Bold", teal)
        p.linkURL(url, (x, H - y - 25, x + 151, H - y - 10), relative=0, thickness=0)
    assert y + 21 < 744
    p.showPage()

    header(18, "Matched training control")
    title(86, "Does it help to practice with one input missing?")
    y = para(
        104,
        "We varied which inputs were present during adaptation. We then evaluated both versions with the same access. This isolates the benefit of practicing with a missing input.",
    )
    heading(y + 26, "One change during training")
    y = para(
        y + 38,
        "We reproduced the same 16 teachers and checked their histories, losses and accuracies against the earlier runs. For each teacher we trained two more matrices, one per site. Both inputs stayed available during these updates. Labels, prefixes, initialization, optimizer and update count matched the runs on page 16.",
    )
    heading(y + 26, "Ordinary adaptation with both inputs present during training")
    practice = [
        (json.loads((HERE / (prefix + "_practice.json")).read_text()), name)
        for prefix, name in (("repair", "Replay"), ("repair_new", "Fresh"))
    ]
    rows = []
    for panel, label in practice:
        for site in ("early", "late"):
            d = panel[site]
            rows.append(
                [label + " • " + site]
                + [
                    ci(d[k]["both"], 5)
                    for k in ("ordinary_missing", "ordinary_restored")
                ]
            )
    y = table(
        y + 37,
        [
            "Adapted site",
            "Saving with other input missing",
            "Saving with both inputs present",
        ],
        rows,
        [114, 201, 201],
        height=21,
        size=9.5,
    )
    y = para(
        y + 9,
        "Table 27. Saving relative to the frozen model evaluated under identical access. Each interval uses eight paired starts and reports bits per byte. Positive savings indicate improved prediction.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    heading(y + 26, "Advantage of practicing with the other input missing")
    rows = []
    for panel, label in practice:
        for site in ("early", "late"):
            d = panel[site]
            rows.append(
                [label + " • " + site]
                + [ci(d[k]["both"], 5) for k in ("missing", "restored", "interaction")]
            )
    y = table(
        y + 37,
        ["Adapted site", "Missing at test", "Intact at test", "Interaction"],
        rows,
        [105, 137, 137, 137],
        height=21,
        size=9.45,
    )
    y = para(
        y + 9,
        "Table 28. Loss after ordinary adaptation minus loss after adaptation under damage. Positive values favor practicing under damage. Interaction is the first difference minus the second. Intervals are paired 95% Student intervals with no multiplicity correction.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 12,
        "Ordinary adaptation delivered 72–92% of mean savings under damage. Practice helped more under damage than after restoration in both directions for every teacher. The size varied enough that all four interaction intervals included zero. We required positive lower bounds for the advantage under damage and the interaction. No setting met both.",
    )
    y = para(
        y + 10,
        "We designed this exploratory comparison after seeing early repair results. The 32 extra fits share the original teachers and data. A comparison with full-model updates remains open.",
        10.4,
        14,
    )
    p.showPage()

    header(19, "Training time and repair")
    title(86, "Do ordinary gains shrink with training?")
    age = json.loads((HERE / "repair_age_summary.json").read_text())
    y = para(
        104,
        "We reproduced the eight models in the second group and continued each with its existing optimizer to 960 updates. The learning rate stayed at its step-240 floor. The two checkpoints saw 61,440 and 245,760 target bytes. Both used the same 512 evaluation windows.",
    )
    y = para(
        y + 10,
        "At each checkpoint we fit the same small matrix on the first 64 batches. We averaged the two sites within each start before pairing the checkpoints. This compares later training with earlier training on one trajectory per start. It does not establish convergence.",
    )
    heading(y + 26, "Prediction under damage")

    def age_values(step, key):
        return age[step]["average"][key]["both"]

    rows = []
    for name, key in [
        ("Intact teacher loss", "teacher"),
        ("Cost of losing the other input", "damage"),
        ("Ordinary label training", "ordinary"),
        ("Labels with one input missing", "labels"),
        ("Imitation with one input missing", "matrix"),
    ]:
        rows.append(
            [
                name,
                number(age_values("240", key)["avg"], 5),
                number(age_values("960", key)["avg"], 5),
                ci(age_values("change", key), 5),
            ]
        )
    y = table(
        y + 37,
        ["Quantity", "Step 240", "Step 960", "240 minus 960, 95% CI"],
        rows,
        [205, 78, 78, 155],
        height=21,
        size=9.6,
    )
    y = para(
        y + 8,
        "Table 29. The last three rows measure savings versus the unadapted model with the same input missing. Units are bits per target byte. A positive change means that the quantity decreased as training continued.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 10,
        "Ordinary gains showed no clear decline as the models improved. Removing one input raised average loss by 0.01214 bits per byte at step 240 and by 0.02948 at step 960, a factor of 2.43.",
    )
    heading(y + 26, "Does training under damage give a specific benefit?")
    rows = []
    for name, key in [
        ("Labels over imitation", "label_lead"),
        ("Practice advantage under damage", "practice"),
        ("Practice advantage after restoration", "restored"),
        ("Difference of advantages", "interaction"),
    ]:
        rows.append([name] + [ci(age_values(step, key), 5) for step in ("240", "960")])
    y = table(
        y + 37,
        ["Contrast", "Step 240, 95% CI", "Step 960, 95% CI"],
        rows,
        [220, 148, 148],
        height=21,
        size=9.6,
    )
    y = para(
        y + 8,
        "Table 30. Practice advantage compares fitting to correct labels with one input missing versus both present. The last row subtracts the restored advantage from the advantage under damage. Intervals use eight starts without multiplicity adjustment.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 10,
        "At step 960, practicing with the input missing saved an extra 0.00293 bits per byte. After restoration it trailed ordinary training by 0.00103. Label repair still left a gap of 0.01663 to the intact teacher.",
    )
    y = para(
        y + 10,
        "The original adaptation examples were older at step 960. The test reuses known models and data. A change across these checkpoints may depend on the schedule or on which examples were replayed.",
        10.3,
        14,
    )
    p.showPage()

    header(20, "Choice of replay examples")
    title(86, "Do recent examples improve repair?")
    replay = json.loads((HERE / "replay_summary.json").read_text())
    y = para(
        104,
        "The previous repairs used the first 64 training batches. We kept each model fixed and changed which 64 batches we replayed. Each matrix again learned the correct next byte with the other input either missing or present. Both versions saw identical examples in the same order.",
    )
    y = para(
        y + 10,
        "We used the same eight models, both sites and the same 512 held-out windows. The first-batch results are from the previous study. We added 96 fits. Each comparison averages sites within a model before estimating uncertainty across the eight starts.",
    )
    heading(y + 26, "How much loss did adaptation recover?")
    rows = []
    for step, ends in [("240", ["64", "240"]), ("960", ["64", "240", "960"])]:
        for end in ends:
            d = replay[step + "_" + end]["average"]
            rows.append(
                [step, str(int(end) - 63) + "–" + end]
                + [
                    number(d[k]["both"]["avg"], 5)
                    for k in ("ordinary", "saving", "residual")
                ]
            )
    y = table(
        y + 37,
        ["Step", "Batches", "Ordinary saving", "Repair saving", "Remaining gap"],
        rows,
        [65, 84, 125, 120, 122],
        height=20,
        size=9.6,
    )
    y = para(
        y + 8,
        "Table 31. Both savings compare with no adaptation under the same damage. Ordinary training kept both inputs present. Repair training removed the other input. The gap compares the repaired model under damage with the intact original. All quantities are bits per target byte.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 10,
        "At step 960, all eight models recovered less with the last 64 batches than with the first 64. The mean loss saving fell by 0.00128 bits per byte, about 10% of the original repair gain.",
    )
    heading(y + 26, "Does the result depend on which examples we use?")
    rows = []
    for key, label in (
        ("recent", "897–960 at step 960"),
        ("earlier", "177–240 at step 240"),
        ("fixed", "177–240 at step 960"),
        ("fade", "Earlier minus later¹"),
    ):
        d = replay[key]["average"]
        rows.append(
            [label] + [ci(d[k]["both"], 5) for k in ("saving", "ordinary", "practice")]
        )
    y = table(
        y + 37,
        ["Replay vs first 64", "Repair change", "Ordinary change", "Extra benefit"],
        rows,
        [132, 128, 128, 128],
        height=21,
        size=9.3,
    )
    y = para(
        y + 8,
        "Table 32. Positive values favor the listed batches over the first 64. Extra benefit subtracts the ordinary change from the repair change. Paired 95% intervals are unadjusted. ¹ The final row subtracts the third row from the second to keep the two texts fixed across checkpoints.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 10,
        "Ordinary training also lost ground. With the texts fixed across checkpoints, the change in relative repair benefit was close to zero and its interval included both signs.",
    )
    y = para(
        y + 9,
        "Recency and content vary together in the primary comparison. The same-text comparison also changes model weights. These observations cannot isolate a general effect of example age.",
        10.2,
        14,
    )
    p.showPage()

    header(21, "Exploratory text control")
    title(86, "Were the recent examples easier for everyone?")
    text_control = json.loads((HERE / "replay_content_summary.json").read_text())
    y = para(
        104,
        "We added this diagnostic after inspecting the first four later models. Each intact model scored the same training examples as the other seven models. This lets us compare how well two models predict the same text when only one drew that batch in its own training stream.",
    )
    heading(y + 26, "Prediction on the replay examples before fitting")
    rows = []
    for step, ends in [("240", ["64", "240"]), ("960", ["64", "240", "960"])]:
        for end in ends:
            d = text_control[step + "_" + end]
            rows.append(
                [step, str(int(end) - 63) + "–" + end]
                + [number(d[k], 5) for k in ("own", "peer", "advantage")]
                + [str(d["matches"])]
            )
    y = table(
        y + 37,
        ["Step", "Batches", "Own loss", "Peer loss", "Advantage", "Matches"],
        rows,
        [65, 82, 92, 92, 100, 85],
        height=21,
        size=9.6,
    )
    y = para(
        y + 8,
        "Table 33. Own loss is the loss of the model trained on the source stream. Peer loss averages the other seven models on the same text. Advantage is peer loss minus own loss in bits per byte. Matches count exact 129-byte windows in the other training streams out of 7,168 comparisons per row. Partial overlap can remain.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 10,
        "At step 960, the model trained on each recent block had a 0.288 bit per byte advantage over its peers. On the first block that advantage was 0.001. The peers found the two blocks about equally difficult.",
    )
    heading(y + 26, "Holding text fixed as the models continue training")
    rows = []
    for key, label in (
        ("earlier", "At step 240"),
        ("fixed", "At step 960"),
        ("fade", "Step 240 minus step 960"),
    ):
        d = text_control[key]
        omitted = d["without_one"]
        rows.append(
            [
                label,
                number(d["advantage"], 5),
                number(min(omitted), 5) + " to " + number(max(omitted), 5),
            ]
        )
    y = table(
        y + 37,
        ["Comparison", "Relative advantage", "Omit one trajectory"],
        rows,
        [204, 147, 165],
        height=21,
        size=9.6,
    )
    y = para(
        y + 8,
        "Table 34. Own advantage on batches 177–240 minus own advantage on batches 1–64. Both sets of text are identical across checkpoints. Ranges exclude one training stream and its model at a time. These descriptive ranges are not confidence intervals.",
        9.4,
        12.6,
        muted,
        "Sans",
    )
    y = para(
        y + 10,
        "For batches 177–240, the advantage relative to the first block fell from 0.135 to 0.029 bits per byte. The same texts showed little change in their relative value for repair on held-out examples.",
    )
    y = para(
        y + 10,
        "Prior work studies forgetting of training examples and concentration of reliance on internal sources. We measured loss on replay examples and transfer to held-out text after one specific input was removed. These tests do not locate where a fact is stored.",
        10.3,
        14,
    )
    for x, label, url in [
        (48, "Jagielski et al. • Forgetting", "https://arxiv.org/abs/2207.00099"),
        (
            291,
            "Kim et al. • Knowledge entropy, ICLR 2025",
            "https://proceedings.iclr.cc/paper_files/paper/2025/hash/f8f3250f3f31387906e49aec41602f36-Abstract-Conference.html",
        ),
    ]:
        text(x, y + 21, label, 9.2, "Bold", teal)
        p.linkURL(url, (x, H - y - 25, x + 230, H - y - 10), relative=0, thickness=0)
    assert y + 21 < 744
    p.showPage()

header(pages, "Methods and limitations")
title(86, "What the evidence can support")
y = para(
    105,
    "The strongest result is a reproducible difference in sensitivity to deleting the shortcut in these trained pairs. Whether the accuracy advantage persists with more training, new seeds or longer sequences remains open. An independent 68M training pair would test a more important uncertainty than additional edits to existing models.",
)
heading(y + 27, "Data and uncertainty")
y = para(
    y + 38,
    "We reconstructed the earlier validation prefix of CodeParrot Clean and FineWeb-Edu (sample-10BT), excluded previously sampled IDs and selected one central window per new repository or document ID. The original three panels contain 512 byte windows, 96 screening windows and 192 confirmation windows. The latter two use GPT-2 tokenization with 128 targets. Window loss is summed negative log likelihood in bits divided by decoded target bytes. We average windows within domain, then domains and seeds equally.",
)
y = para(
    y + 11,
    "A full scan of the 1,010,004,790-token training archive matched 5 screening windows and 12 confirmation windows exactly. Archive membership does not prove a window was used during training. The filtered analyses exclude all 17 and keep equal domain weights. Near duplicates can remain. The small panel separately excludes exact matches to its byte training pool.",
)
y = para(
    y + 11,
    "For each checkpoint contrast, 10,000 paired bootstrap draws resample documents within each domain using shared indices across conditions and seeds. Percentile intervals are conditional on fixed weights and the sampled source distribution. They omit training variation. Secondary comparisons have no multiplicity correction. Protocols were recorded locally. The geometry test followed the screen, and the distance control followed the first geometry result.",
)
heading(y + 27, "Relation to prior work")
y = para(
    y + 38,
    "First-layer value reuse, recurrent gating and selective access are established [1–3]. Our contribution is the paired comparison of training feedback and later reliance on the same connection. Activation scaling and norm-preserving interventions also have precedents [4–5]. The marked difference between attenuation and deletion reinforces the importance of intervention choice [6].",
)
refs = [
    (
        "Zhou et al. Value Residual Learning. ACL, 2025.",
        "https://aclanthology.org/2025.acl-long.1375/",
    ),
    (
        "Peng et al. RWKV-7 ‘Goose’ with expressive dynamic state evolution. COLM, 2025.",
        "https://arxiv.org/abs/2503.14456",
    ),
    ("Gunasekaran et al. SATFormer. TMLR, 2026.", "https://arxiv.org/pdf/2605.03953"),
    (
        "Activation Scaling for Steering and Interpreting Language Models. Findings of EMNLP, 2024.",
        "https://aclanthology.org/2024.findings-emnlp.479/",
    ),
    (
        "Multi-Attribute Steering of Language Models via Targeted Intervention. ACL, 2025, Eq. 9.",
        "https://aclanthology.org/2025.acl-long.1007/",
    ),
    (
        "Zhang & Nanda. Towards Best Practices of Activation Patching in Language Models, 2023.",
        "https://arxiv.org/abs/2309.16042",
    ),
    (
        "Kimi Linear. Architecture and Kimi Delta Attention, 2025.",
        "https://arxiv.org/abs/2510.26692",
    ),
]
if expanded:
    refs.extend(
        [
            (
                "McGrath et al. The Hydra Effect. 2023.",
                "https://arxiv.org/abs/2307.15771",
            ),
            (
                "Value embeddings in modded-nanoGPT. Technical write-up, 2025.",
                "https://snimu.github.io/2025/10/07/modded-nanogpt-value-embeddings.html",
            ),
            (
                "Fan et al. Reducing Transformer Depth on Demand with Structured Dropout. ICLR, 2020.",
                "https://arxiv.org/abs/1909.11556",
            ),
        ]
    )
for i, (s, url) in enumerate(refs, 1):
    y += 14 if expanded else 16
    text(48, y, f"[{i}]   {s}", 9.15, "Sans", teal)
    p.linkURL(url, (48, H - y - 3, 560, H - y + 10), relative=0, thickness=0)
materials = (
    "the route, reuse, choice, steering, repair and replay reports in paper/"
    if expanded
    else "paper/ROUTE_RESULTS.md"
)
y = para(
    y + 13,
    f"Replication materials   /   See {materials} for protocols, raw scores and code. Checkpoint interventions used archived local models. The follow-up incurred no new GPU rental.",
    9.2,
    12.5,
    muted,
    "Sans",
)
p.showPage()
p.save()
print(dest)
