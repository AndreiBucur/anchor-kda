"""Print the study supplement to stdout from route_summary.json."""
import json
from paper.archive_probes.clip_probe import HERE, RULES, SEEDS
s=json.loads((HERE/'route_summary.json').read_text())
c=s['clip']
def fmt(q):
    return f"{q['avg']:+.5f} [{q['lo']:+.5f}, {q['hi']:+.5f}]"
def contrast(z,label):
    print(f"| {label} | {z['42']['avg']:+.5f} | {z['137']['avg']:+.5f} | {z['mean']['code']:+.5f} | {z['mean']['eng']:+.5f} | {fmt(z['mean'])} |")
def heads():
    print("\n| Test | 42 | 137 | Python | English | Mean [95% interval] |\n|---|---:|---:|---:|---:|---:|")
print('''# Supplementary results · 13 December 2026

All entries use bits per target byte. The checkpoint tables condition on fixed weights and give paired document intervals. Each seed column averages both domains equally. Each domain column averages both seeds equally. See the [report](ROUTE_RESULTS.md) for interpretation and exclusions. Unrounded numbers with seed-specific intervals and domains are in the [summary](route_summary.json).

## Extra loss from removing or attenuating the connection

Subtract the blocked model’s intervention cost from the full model’s cost. A positive value means greater reliance under full feedback. Filtered rows remove exact 129-token matches to the training archive.''')
heads()
for panel in ('screen_40','screen_200','confirm_200'):
    for suff in ('','_clean'):
        for k,l in [('0.0','cut'),('0.5','half')]:
            contrast(s[panel+suff][k]['excess'],(panel+suff).replace('_',' ').replace('clean','filtered')+' '+l)
print('\n## Intact and edited loss at 200M on the confirmation panel\n\n| Condition | Full | Blocked | Blocked minus full [95% interval] |\n|---|---:|---:|---:|')
for suff in ('','_clean'):
    for k,l in [('1.0','Intact'),('0.5','Half'),('0.0','Cut'),('direction','Keep direction'),('norm','Keep length')]:
        r=s['confirm_200'+suff][k]
        print(f"| {l}{' filtered' if suff else ''} | {r['full']['mean']['avg']:.5f} | {r['blocked']['mean']['avg']:.5f} | {fmt(r['benefit']['mean'])} |")
for name,studies,key in [('All eight layers, keep length minus keep direction',['confirm_200'],'geometry'),('Final recipient, angular minus radial loss at equal distance',['distance_40','distance_200'],'matched')]:
    print('\n## '+name)
    heads()
    for study in studies:
        for suff in ('','_clean'):
            for v in ('full_gap','blocked_gap','gap_difference'):
                contrast(s[study+suff][key][v],(study+suff+' '+v).replace('_',' ').replace('clean','filtered'))
print('''\n## Small scalar-decay training runs

Positive signs favor the first named training rule. Estimates use paired t intervals across six starts. The interaction is the unclipped feedback benefit minus the clipped benefit.

| Contrast | Python | English | Both [95% interval] | Positive seeds |
|---|---:|---:|---:|---:|''')
for key,v in [(rule+' '+l,c[rule][k]) for rule in RULES for k,l in [('feedback','full vs blocked'),('full_vs_base','full vs original'),('blocked_vs_base','blocked vs original')]]+[('Interaction',c['interaction'])]:
    print(f"| {key} | {v['code']['avg']:+.5f} | {v['eng']['avg']:+.5f} | {fmt(v['both'])} | {v['both']['wins']}/6 |")
print('\n| Seed | Clipped benefit | Free benefit | Change | Change in Python | Change in English |\n|---|---:|---:|---:|---:|---:|')
for i,seed in enumerate(SEEDS):
    v=[c[r]['feedback']['both'] for r in RULES]+[c['interaction'][d] for d in ('both','code','eng')]
    print('|',seed,'|',' | '.join(f"{z['seeds'][i]:+.6f}" for z in v),'|')
