"""Portable entry point for MRT's original training implementation.

Benchmark defaults specify dataset names and model class count. All original
main.py hyperparameter arguments remain available, for example --epoch and
--epoch_lr_drop. Use the preserved configs as references for training schedules.
"""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from benchmarks import BENCHMARKS
import main as mrt


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    selector.add_argument("--stage", choices=["source_only", "cross_domain_mae", "teaching", "inpaint_da"],
                          required=True)
    selected, _ = selector.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    mrt.get_args_parser(parser)
    defaults = dict(BENCHMARKS[selected.benchmark])
    defaults["mode"] = "single_domain" if selected.stage == "source_only" else selected.stage
    if selected.stage == "inpaint_da":
        defaults.update(mode="teaching", oracle=1, teach_box_loss=1,
                        target_dataset="inpaintda_" + selected.benchmark)
    parser.set_defaults(**defaults)
    parser.add_argument("--data-root", dest="data_root", required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--checkpoint", dest="resume")
    parser.add_argument("--init-weights-dir", dest="init_weights_dir")
    parser.add_argument("--source-dataset", dest="source_dataset")
    parser.add_argument("--target-dataset", dest="target_dataset")
    args = parser.parse_args()
    if args.device != "cuda" and not args.device.startswith("cuda:"):
        parser.error("Original MRT training uses CUDA prefetch streams; select a CUDA device")
    if args.mode in ["cross_domain_mae", "teaching"] and args.resume is None:
        parser.error("This stage requires --checkpoint from the preceding MRT stage")
    if args.resume is not None and not Path(args.resume).is_file():
        parser.error("Checkpoint does not exist: " + args.resume)
    if args.init_weights_dir is not None and not Path(args.init_weights_dir).is_dir():
        parser.error("Initialization directory does not exist: " + args.init_weights_dir)
    mrt.args = args
    mrt.output_dir = Path(args.output_dir)
    mrt.logs_dir = mrt.output_dir / "data_logs"
    mrt.logs_dir.mkdir(parents=True, exist_ok=True)
    mrt.writer = mrt.SummaryWriter(str(mrt.logs_dir))
    try:
        mrt.main()
    finally:
        mrt.writer.close()


if __name__ == "__main__":
    main()
