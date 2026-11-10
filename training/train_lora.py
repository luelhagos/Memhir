"""LoRA fine-tune of a Qwen vision model on Tinker: handwritten math line crop -> plain text.

Built on the tinker-cookbook supervised loop and renderer, the same machinery as
the VLM classifier recipe, with three changes: our JSONL dataset, a free-text
target instead of a class label, and the non-thinking Qwen3.5 renderer.

    export TINKER_API_KEY=...
    python train_lora.py --model Qwen/Qwen3.5-4B --rank 16 --epochs 1 --lr 1e-4 --batch 8
    python train_lora.py --smoke            # 2 steps on a few lines, to prove the pipeline end to end
    python train_lora.py --train data/train2.jsonl --resume-from tinker://<run>/weights/final --run-name more-data
                                             # continue from an earlier run's weights on new lines only

Checkpoints: sampler weights every --save-every steps and at the end, under
log_path (printed), as tinker://<run_id>/sampler_weights/<name>.
"""

import argparse
import asyncio
import json
import math
import random
from pathlib import Path

import chz
import tinker
from PIL import Image, ImageOps
from tinker_cookbook.image_processing_utils import get_image_processor, resize_image
from tinker_cookbook.renderers import ImagePart, Message, TextPart, TrainOnWhat, get_renderer
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
from eval import fit_line  # noqa: E402
PROMPT = "Read this handwritten math line and write it as plain keyboard text, exactly as written. Reply with the text only."
RENDERER = "qwen3_5_disable_thinking"   # default; --renderer or the model name (Nemotron) can change it
MAX_IMAGE_SIDE = 640   # default; --image-side changes it (evaluate and serve with the same value)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class LineDataset(SupervisedDataset):
    """One handwritten line crop in, its plain text out."""

    def __init__(self, rows: list[dict], model_name: str, batch_size: int, max_length: int = 2048, seed: int = 0, renderer: str = RENDERER, image_side: int = MAX_IMAGE_SIDE, line_height: int = 0):
        self.rows = rows
        self.batch_size = batch_size
        self.image_side = image_side
        self.line_height = line_height
        self.max_length = max_length
        tokenizer = get_tokenizer(model_name)
        self.renderer = get_renderer(name=renderer, tokenizer=tokenizer, image_processor=get_image_processor(model_name))
        self.set_epoch(seed)

    def example(self, row: dict) -> tinker.Datum:
        image = fit_line(ImageOps.exif_transpose(Image.open(HERE / row["image"])).convert("RGB"), self.line_height, self.image_side)
        messages = [
            Message(role="user", content=[ImagePart(type="image", image=image), TextPart(type="text", text=PROMPT)]),
            Message(role="assistant", content=[TextPart(type="text", text=row["text"] + "\n")]),
        ]
        model_input, weights = self.renderer.build_supervised_example(messages=messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        return datum_from_model_input_weights(model_input, weights, max_length=self.max_length)

    def get_batch(self, index: int) -> list[tinker.Datum]:
        rows = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        return [self.example(self.rows[i]) for i in rows]

    def __len__(self) -> int:
        return math.ceil(len(self.rows) / self.batch_size)

    def set_epoch(self, seed: int = 0) -> None:
        self.order = list(range(len(self.rows)))
        random.Random(seed).shuffle(self.order)


@chz.chz
class LineDatasetBuilder(SupervisedDatasetBuilder):
    model_name: str
    train_path: str
    test_path: str
    batch_size: int = 8
    limit: int | None = None
    renderer: str = RENDERER
    image_side: int = MAX_IMAGE_SIDE
    line_height: int = 0

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        train_rows = load_jsonl(HERE / self.train_path)[: self.limit]
        test_rows = load_jsonl(HERE / self.test_path)[: self.limit]
        return (LineDataset(train_rows, self.model_name, self.batch_size, renderer=self.renderer, image_side=self.image_side, line_height=self.line_height),
                LineDataset(test_rows, self.model_name, self.batch_size, renderer=self.renderer, image_side=self.image_side, line_height=self.line_height) if test_rows else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--run-name", default=None, help="log folder name; default: a timestamp (a fresh run never resumes an old one)")
    ap.add_argument("--limit", type=int, default=None, help="train on the first N lines of train.jsonl only")
    ap.add_argument("--smoke", action="store_true", help="2 steps on 8 lines: proves the pipeline, trains nothing useful")
    ap.add_argument("--image-side", type=int, default=MAX_IMAGE_SIDE, help="crops are shrunk to this many px on the long side (640 so far); evaluate and serve with the same value")
    ap.add_argument("--line-height", type=int, default=0, help="scale every crop to this height in px before training (0 = native size; the app's crops are about 180 px tall, HME100K's 55)")
    ap.add_argument("--renderer", default=None, help="cookbook renderer; default by model: qwen3_5_disable_thinking, or nemotron3_disable_thinking for Nemotron")
    ap.add_argument("--resume-from", default=None, help="tinker://<run>/weights/<name>: start from these LoRA weights (fresh optimiser) instead of the base model")
    args = ap.parse_args()
    renderer = args.renderer or ("nemotron3_disable_thinking" if "nemotron" in args.model.lower() else RENDERER)

    builder = LineDatasetBuilder(model_name=args.model, train_path=args.train, test_path=args.test,
                                 batch_size=4 if args.smoke else args.batch, limit=8 if args.smoke else args.limit, renderer=renderer, image_side=args.image_side, line_height=args.line_height)
    import time
    run_name = args.run_name or ("smoke-" if args.smoke else "run-") + time.strftime("%Y%m%d-%H%M%S")
    print(f"log folder: logs/{run_name}  (training lines: {len(load_jsonl(HERE / args.train))}, limit: {args.limit}, image side: {args.image_side} px, line height: {args.line_height or "native"})")
    config = train.Config(
        log_path=str(HERE / "logs" / run_name),
        model_name=args.model,
        load_checkpoint_path=args.resume_from,
        recipe_name="memhir-handwriting",
        renderer_name=renderer,
        dataset_builder=builder,
        learning_rate=args.lr,
        lora_rank=args.rank,
        num_epochs=args.epochs,
        save_every=args.save_every,
        eval_every=50,
        max_steps=2 if args.smoke else None,
    )
    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()
