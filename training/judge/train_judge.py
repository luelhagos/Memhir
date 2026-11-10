"""LoRA fine-tune of a Qwen3.5 model on Tinker as the step judge: text in, JSON verdicts out.

Rows are {"prompt": ..., "response": ...} from gen_judge_data.py. The loop, renderer
and checkpointing are the reader's (train_lora.py), without images.

    python judge/train_judge.py --train data/judge_train.jsonl --test data/judge_test.jsonl --model Qwen/Qwen3.5-9B --batch 16 --run-name judge-9b
    python judge/train_judge.py --smoke
"""

import argparse
import asyncio
import json
import math
import random
import sys
from pathlib import Path

import chz
import tinker
from tinker_cookbook.renderers import Message, TrainOnWhat, get_renderer
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

HERE = Path(__file__).resolve().parent.parent   # training/
sys.path.insert(0, str(HERE))
from eval import renderer_name  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class JudgeDataset(SupervisedDataset):
    def __init__(self, rows: list[dict], model_name: str, batch_size: int, max_length: int = 2048, seed: int = 0):
        self.rows, self.batch_size, self.max_length = rows, batch_size, max_length
        self.renderer = get_renderer(name=renderer_name(model_name), tokenizer=get_tokenizer(model_name))
        self.set_epoch(seed)

    def example(self, row: dict) -> tinker.Datum:
        messages = [Message(role="user", content=row["prompt"]), Message(role="assistant", content=row["response"])]
        model_input, weights = self.renderer.build_supervised_example(messages=messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        return datum_from_model_input_weights(model_input, weights, max_length=self.max_length)

    def get_batch(self, index: int) -> list[tinker.Datum]:
        return [self.example(self.rows[i]) for i in self.order[index * self.batch_size:(index + 1) * self.batch_size]]

    def __len__(self) -> int:
        return math.ceil(len(self.rows) / self.batch_size)

    def set_epoch(self, seed: int = 0) -> None:
        self.order = list(range(len(self.rows)))
        random.Random(seed).shuffle(self.order)


@chz.chz
class JudgeDatasetBuilder(SupervisedDatasetBuilder):
    model_name: str
    train_path: str
    test_path: str
    batch_size: int = 16
    limit: int | None = None

    def __call__(self):
        train_rows = load_jsonl(HERE / self.train_path)[: self.limit]
        test_rows = load_jsonl(HERE / self.test_path)[: 256]
        return (JudgeDataset(train_rows, self.model_name, self.batch_size),
                JudgeDataset(test_rows, self.model_name, self.batch_size) if test_rows else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--train", default="data/judge_train.jsonl")
    ap.add_argument("--test", default="data/judge_test.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--smoke", action="store_true", help="2 steps on 8 rows")
    args = ap.parse_args()
    import time
    run_name = args.run_name or ("smoke-judge-" if args.smoke else "judge-") + time.strftime("%Y%m%d-%H%M%S")
    builder = JudgeDatasetBuilder(model_name=args.model, train_path=args.train, test_path=args.test,
                                  batch_size=4 if args.smoke else args.batch, limit=8 if args.smoke else args.limit)
    print(f"log folder: logs/{run_name}  (rows: {len(load_jsonl(HERE / args.train))}, limit: {args.limit})")
    config = train.Config(log_path=str(HERE / "logs" / run_name), model_name=args.model, recipe_name="memhir-judge",
                          renderer_name=renderer_name(args.model), dataset_builder=builder, learning_rate=args.lr,
                          lora_rank=args.rank, num_epochs=1, save_every=args.save_every, eval_every=100,
                          max_steps=2 if args.smoke else None)
    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()
