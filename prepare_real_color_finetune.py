"""构建「真实异色/偏色 + 漏检难例」增量微调数据集。

只从外部 train（1978 张）中挑样本，外部 val/test 严格保留为干净评测集；
合并原始 2000 + 温和增强 2000 + 外部 train 1978 + 真实难例过采样，
输出 dataset_real_color/ft.yaml 与 train_list.txt。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
OUT = PROJECT_ROOT / "dataset_real_color"


def _lines(p: Path) -> list[str]:
    return [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odd-ratio", type=float, default=0.15, help="真实偏色阈值")
    ap.add_argument("--repeat", type=int, default=3, help="难例/偏色样本过采样倍数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    diag = json.loads((OUT / "diag.json").read_text(encoding="utf-8"))
    rows = [r for r in diag["per_image"] if r["split"] == "train"]
    color_set = {Path(r["image"]) for r in rows if r["odd_ratio"] >= args.odd_ratio}
    miss_set = {Path(r["image"]) for r in rows if r["misses"]}
    hard = sorted(color_set | miss_set)
    print(f"[真实难例] 偏色 {len(color_set)} + 漏检 {len(miss_set)} = 合并 {len(hard)} 张（仅来自 train）")

    base = _lines(PROJECT_ROOT / "dataset_aug_mild" / "train_aug_mild.txt")
    train_list = [str(Path(p).resolve()) for p in base]
    extra = [str(p.resolve()) for p in hard]
    for _ in range(args.repeat):
        train_list.extend(extra)

    rng = random.Random(args.seed)
    rng.shuffle(train_list)
    list_txt = OUT / "train_list.txt"
    list_txt.write_text("\n".join(train_list) + "\n", encoding="utf-8")
    yaml_path = OUT / "ft.yaml"
    yaml_path.write_text(
        "# 真实异色/偏色难例增量微调：原始 2000 + 温和增强 2000 + 外部 train 1978 + 真实难例过采样\n"
        f"path: {PROJECT_ROOT.as_posix()}\n"
        f"train: {list_txt.relative_to(PROJECT_ROOT).as_posix()}\n"
        "val: dataset/images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: cig_butt\n",
        encoding="utf-8",
    )
    summary = {
        "base": len(base), "hard_unique": len(hard),
        "color": len(color_set), "miss": len(miss_set),
        "repeat": args.repeat, "train_total": len(train_list),
        "hard_files": [str(p) for p in hard],
        "yaml": str(yaml_path),
    }
    (OUT / "ft_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[数据集] {len(base)} + {len(hard)}×{args.repeat} = {len(train_list)} 张 -> {yaml_path}")


if __name__ == "__main__":
    main()
