"""Single entry point for rebuilding Matchmakers Milestones 2 through 5 and add-ons."""

from __future__ import annotations

import argparse
from pathlib import Path

from .m2_eda import build_milestone_2
from .m3_actor_baseline import build_milestone_3
from .m4_tree_forest_comparison import build_milestone_4
from .milestone_common import AUDIT_V5, RAW_DATA
from .interpretation import build_interpretation
from .m5_sensitivity import build_milestone_5
from .stretch_gender_split import build_gender_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--milestone",
        choices=("2", "3", "4", "5", "interpretation", "gender", "all"),
        default="all",
        help=(
            "Milestone to rebuild; interpretation = proposal coefficient and trait tables; "
            "gender = exploratory gender-split stretch goal; default: all."
        ),
    )
    parser.add_argument("--input", type=Path, default=RAW_DATA)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_V5)
    parser.add_argument(
        "--jobs",
        type=int,
        default=-1,
        help="Parallel outer waves for Milestone 4; results do not depend on it.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace existing milestone artifacts."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written: list[Path] = []
    if args.milestone in {"2", "all"}:
        written.extend(
            build_milestone_2(
                input_path=args.input,
                audit_dir=args.audit_dir,
                force=args.force,
            )
        )
    if args.milestone in {"3", "all"}:
        written.extend(
            build_milestone_3(
                input_path=args.input,
                audit_dir=args.audit_dir,
                force=args.force,
            )
        )
    if args.milestone in {"4", "all"}:
        written.extend(
            build_milestone_4(
                input_path=args.input,
                audit_dir=args.audit_dir,
                force=args.force,
                jobs=args.jobs,
            )
        )
    if args.milestone in {"5", "all"}:
        written.extend(
            build_milestone_5(
                input_path=args.input, audit_dir=args.audit_dir, force=args.force
            )
        )
    if args.milestone in {"interpretation", "all"}:
        written.extend(
            build_interpretation(
                input_path=args.input, audit_dir=args.audit_dir, force=args.force
            )
        )
    if args.milestone in {"gender", "all"}:
        written.extend(
            build_gender_split(
                input_path=args.input,
                audit_dir=args.audit_dir,
                force=args.force,
            )
        )
    print(f"wrote {len(written)} milestone artifacts")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()

