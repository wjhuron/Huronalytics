"""Does AAA hpERA help rank free-agent AAA pitchers? (2026-11-17, per Wally: "backtest first").

rank_backtest.py unchanged, with its extra-grade slot ('stuff') filled by AAA hpERA (sign flipped,
higher is better) from hpera_aaa_build.py, the same way rank_pitcherplus.py tested Pitcher+. In the
second table every row named "Stuff+" reads "hpERA": 'Stuff+ alone' is hpERA alone, 'SHIPPED +
Stuff+' is the shipped projection with hpERA as a seventh input. Same pool (AAA-primary, age 25+),
same objective (within-role weighted r with Y+1 all-level RA9), same three Hawk-Eye pairs.
Variant via argv: 'aaa' (z against the AAA season pool, default) or 'mlbsd' (2026 MLB pool SDs).
    PYTHONHASHSEED=0 python3 scripts/research/milb_fa/rank_hpera.py [aaa|mlbsd]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rank_backtest as RB  # noqa: E402

v = (sys.argv[1:] or ['aaa'])[0]
name = {'aaa': 'aaa_hpera.json', 'mlbsd': 'aaa_hpera_mlbsd.json'}[v]
RB.STUFF_SRC = os.path.join('_hpera', name)
RB.OUT = os.path.join(RB.D, '_hpera', f'rank_backtest_hpera_{v}.json')

if __name__ == '__main__':
    RB.main()
