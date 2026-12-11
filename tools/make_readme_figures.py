"""Regenerate the README figures from a pipeline run (needs matplotlib).

    python tools/make_readme_figures.py --run output_videos
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEAM = {1: ('#d9d9d9', 'White'), 2: ('#2b59c3', 'Blue')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='output_videos')
    ap.add_argument('--out', default='assets')
    ap.add_argument('--fps', type=float, default=25.0)
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.run, 'player_ratings.csv'))
    df = df.sort_values('Rating (0-10)')
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(df['Player ID'].astype(str), df['Rating (0-10)'] - 5, left=5,
            color=[TEAM[t][0] for t in df['Team']], edgecolor='#333')
    ax.axvline(5, color='#666', lw=1, ls='--')
    dev = max(0.5, float((df['Rating (0-10)'] - 5).abs().max())) + 0.3
    ax.set_xlim(5 - dev, 5 + dev)
    ax.set_xlabel('Rating (0-10), shrunk toward 5.0 by sample size')
    ax.set_ylabel('Player')
    ax.set_title('Player ratings — sample clip (all "low" confidence: 30 s of play)')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'player_ratings.png'), dpi=120)

    ctrl = json.load(open(os.path.join(a.run, 'team_ball_control.json')))
    pf = np.array(ctrl['per_frame'])
    t = np.arange(len(pf)) / a.fps
    fig, ax = plt.subplots(figsize=(10, 2.8))
    for team, (col, name) in TEAM.items():
        ax.fill_between(t, 0, 1, where=pf == team, color=col, step='mid',
                        label=f"{name} {ctrl[f'team_{team}_percent']:.0f}%")
    ax.fill_between(t, 0, 1, where=pf == 0, color='#f2c14e', alpha=0.5,
                    step='mid', label=f"loose / unknown {ctrl['no_possession_percent']:.0f}%")
    ax.set_yticks([])
    ax.set_xlabel('time (s)')
    ax.set_xlim(0, t[-1])
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.75), ncol=3, frameon=False)
    ax.set_title('Possession over time')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'possession_timeline.png'), dpi=120)
    print('figures written to', a.out)


if __name__ == '__main__':
    main()
