"""C3 Resumable Deep Model Training & Chunked Train+Val Export Pipeline (v005: M03-M06 support).

Research use only.
Never accesses split_test_v001.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import dl_models_v002
import c3_train_and_eval_v004 as c3_base

# Bind v002 model factory so c3_base uses AttentionUNet & UNetPlusPlus
c3_base.build_dl_model = dl_models_v002.build_dl_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "export"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=140.0)
    parser.add_argument("--max-epochs-chunk", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=110)
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    c3_cfg = yaml.safe_load((BASE_DIR / "configs" / "c3_deep_models_v002.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c3_run_v001.log"

    if args.stage == "train":
        c3_base.stage_train(proto_cfg, c3_cfg, args.model, args.seed, args.max_seconds, args.max_epochs_chunk, log_path)
    else:
        c3_base.stage_export_chunk(proto_cfg, c3_cfg, args.model, args.chunk_size, log_path)


if __name__ == "__main__":
    main()
