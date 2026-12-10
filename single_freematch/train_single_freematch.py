#!/usr/bin/env python
"""Train independent single-label FreeMatch; the original train.py is unchanged."""
import argparse

from single_freematch.engine import load_config, train


def boolean(value):
    normalized = value.lower()
    if normalized not in ("true", "false"):
        raise argparse.ArgumentTypeError("use true or false")
    return normalized == "true"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--c", default="configs/freematch_single_label_lowmem.yaml")
    for name in ("data_dir", "output_dir", "save_name", "backbone", "device", "split_mode", "selection_metric"):
        parser.add_argument("--" + name, default=None)
    for name in ("img_size", "batch_size", "uratio", "eval_batch_size", "num_workers", "max_steps",
                 "eval_interval", "log_interval", "patience", "seed"):
        parser.add_argument("--" + name, type=int, default=None)
    for name in ("labeled_ratio", "lr", "lambda_u", "lambda_f"):
        parser.add_argument("--" + name, type=float, default=None)
    for name in ("pretrained", "amp", "deterministic"):
        parser.add_argument("--" + name, type=boolean, default=None)
    parser.add_argument("--resume", default=None, help="this independent trainer's last.pth")
    parser.add_argument("--dry_run", action="store_true", help="validate data/config without downloading weights")
    args = vars(parser.parse_args())
    path, resume, dry_run = args.pop("config"), args.pop("resume"), args.pop("dry_run")
    train(load_config(path, args), resume=resume, dry_run=dry_run)


if __name__ == "__main__":
    main()
