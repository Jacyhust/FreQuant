from __future__ import annotations

import argparse
from pathlib import Path

from common import OPENAI_DIMS, PROCESSED_DATA_DIR, ensure_work_dirs
from prepare_local_data_new import prepare_local_dataset
from prepare_openai_dbpedia import prepare_openai_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the four CPU datasets used in the local RaBitQ vs TurboQuant comparison."
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--openai-sample-size", type=int, default=101000)
    parser.add_argument("--openai-test-size", type=int, default=1000)
    parser.add_argument("--openai-seed", type=int, default=42)
    parser.add_argument("--openai-gt-k", type=int, default=100)
    parser.add_argument("--openai-gt-batch-size", type=int, default=32)
    parser.add_argument("--audio-input", type=Path, default=Path("/home/xizhao/dataset/audio.data_new"))
    parser.add_argument("--audio-max-base", type=int, default=None)
    parser.add_argument("--audio-max-query", type=int, default=None)
    parser.add_argument("--audio-gt-k", type=int, default=100)
    parser.add_argument("--audio-gt-batch-size", type=int, default=32)
    parser.add_argument("--gist-input", type=Path, default=Path("/home/xizhao/dataset/gist.data_new"))
    parser.add_argument("--gist-max-base", type=int, default=None)
    parser.add_argument("--gist-max-query", type=int, default=None)
    parser.add_argument("--gist-gt-k", type=int, default=100)
    parser.add_argument("--gist-gt-batch-size", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_work_dirs()

    prepare_local_dataset(
        input_path=args.audio_input,
        dataset_key="audio_192",
        output_dir=args.processed_dir,
        max_base=args.audio_max_base,
        max_query=args.audio_max_query,
        gt_k=args.audio_gt_k,
        gt_batch_size=args.audio_gt_batch_size,
        force=args.force,
    )

    prepare_local_dataset(
        input_path=args.gist_input,
        dataset_key="gist1m_960",
        output_dir=args.processed_dir,
        max_base=args.gist_max_base,
        max_query=args.gist_max_query,
        gt_k=args.gist_gt_k,
        gt_batch_size=args.gist_gt_batch_size,
        force=args.force,
    )

    for dim in OPENAI_DIMS:
        prepare_openai_dataset(
            dim=dim,
            output_dir=args.processed_dir,
            sample_size=args.openai_sample_size,
            test_size=args.openai_test_size,
            seed=args.openai_seed,
            gt_k=args.openai_gt_k,
            gt_batch_size=args.openai_gt_batch_size,
            force=args.force,
        )


if __name__ == "__main__":
    main()
