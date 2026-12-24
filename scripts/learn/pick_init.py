"""続きの学習の初めの重みを、1 対 1 の試験（duel_diag.py の summary.md）の倒れた数で選ぶ。新しい重み（前から順に見る）のうち、倒れた数
（相手のそば＋離れて、1 体・1 分あたり）が元の重み（最後に書く）の RATIO 倍（1.2）以下の最初のものを、なければ元の重みを出す
（順番待ちの中で、前の学習の結果を見てから次を始めるため）。
    .venv/bin/python scripts/learn/pick_init.py out/train/p2w/model_300.pth out/train/p2w/model_100.pth out/train/p2g/model_300.pth
"""
import sys, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RATIO = 1.2


def falls(w):
    p = Path(w)
    s = (ROOT / "out" / "eval" / f"duel_{p.parent.name}_{p.stem.split('_')[-1]}" / "summary.md").read_text(encoding="utf-8")
    m = re.search(r"倒れた（1 体・1 分あたり）：相手の 0.6 m 以内で・離れて \| ([\d.]+)・([\d.]+)", s)
    return float(m.group(1)) + float(m.group(2))


*news, old = sys.argv[1:]
pick = old
try:
    fo = falls(old)
    for n in news:
        try:
            fn = falls(n)
        except Exception as e:            # 試験がない・読めない重みは飛ばす
            print(f"pick_init：{n} 読めない（{e}）", file=sys.stderr)
            continue
        print(f"pick_init：{n} {fn:.2f}（元 {old} {fo:.2f}）", file=sys.stderr)
        if fn <= RATIO * fo:
            pick = n
            break
except Exception as e:                    # 元の試験が読めない時は元の重み
    print(f"pick_init：元が読めない（{e}）", file=sys.stderr)
print(f"pick_init → {pick}", file=sys.stderr)
print(pick)
