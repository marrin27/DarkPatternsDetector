#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the region detector (Faster R-CNN) on the annotated boxes.

The detector is class-agnostic: it only learns where a dark pattern candidate is,
including elements without text. The multimodal classifier then assigns the
category. The result (detector.pth) is picked up by the app automatically.

    python training/train_detector.py
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.ops import box_iou
from torchvision.transforms.functional import to_tensor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # project root, for model.py and config/

from config.constants import DETECTOR_SCORE_THR
from model import build_region_detector


class BoxDataset(Dataset):
    """One item per annotated image: (image tensor, {"boxes", "labels"})."""
    def __init__(self, image_root, items, augment=False):
        self.root = Path(image_root)
        self.items = items
        self.jitter = T.ColorJitter(0.2, 0.2, 0.15) if augment else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        file_name, boxes = self.items[i]
        image = Image.open(self.root / file_name).convert("RGB")
        if self.jitter is not None:
            image = self.jitter(image)
        boxes = torch.tensor(boxes, dtype=torch.float32)
        target = {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}
        return to_tensor(image), target


def read_items(ann_path):
    """[(file_name, [[x1, y1, x2, y2], ...])] from the COCO-like JSON."""
    data = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    boxes = defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if w > 1 and h > 1:
            boxes[a["image_id"]].append([x, y, x + w, y + h])
    return [(im["file_name"], boxes[im["id"]]) for im in data["images"] if boxes[im["id"]]]


@torch.no_grad()
def evaluate(model, loader, device, score_thr):
    """Precision and recall at IoU 0.5 (greedy one-to-one matching)."""
    model.eval()
    hits = predicted = total = 0
    for images, targets in loader:
        for out, target in zip(model([im.to(device) for im in images]), targets):
            keep = out["scores"] >= score_thr
            boxes = out["boxes"][keep].cpu()      # already sorted by score
            total += len(target["boxes"])
            predicted += len(boxes)
            if not len(boxes):
                continue
            used = set()
            for row in box_iou(boxes, target["boxes"]):
                for j in torch.argsort(row, descending=True).tolist():
                    if row[j] < 0.5:
                        break
                    if j not in used:
                        used.add(j)
                        break
            hits += len(used)
    return hits / max(1, predicted), hits / max(1, total)


def main():
    p = argparse.ArgumentParser(description="Train the Faster R-CNN region detector.")
    p.add_argument("--image_root", default=str(HERE / "images"))
    p.add_argument("--ann", default=str(HERE / "annotations.json"))
    p.add_argument("--out", default=str(HERE.parent / "detector.pth"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--val_split", type=float, default=0.20)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_pretrained", action="store_true",
                   help="Do not start from COCO weights (only useful to test the script)")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items = read_items(args.ann)
    random.shuffle(items)
    n_val = max(1, int(round(len(items) * args.val_split)))
    train_dl = DataLoader(BoxDataset(args.image_root, items[n_val:], augment=True),
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, collate_fn=collate_batch)
    val_dl = DataLoader(BoxDataset(args.image_root, items[:n_val]),
                        batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate_batch)
    print(f"Device: {device} | images: {len(items) - n_val} train, {n_val} validation")

    model = build_region_detector(pretrained=not args.no_pretrained).to(device)
    params = [x for x in model.parameters() if x.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, args.epochs // 3), gamma=0.3)

    best_f1 = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for images, targets in train_dl:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            loss_sum += loss.item()
        scheduler.step()

        precision, recall = evaluate(model, val_dl, device, DETECTOR_SCORE_THR)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        print(f"[{epoch}/{args.epochs}] loss={loss_sum / max(1, len(train_dl)):.4f} "
              f"| val precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), out_path)
            print(f"Saved: {out_path}")


def collate_batch(batch):
    """Module-level so DataLoader workers can pickle it on Windows."""
    images, targets = zip(*batch)
    return list(images), list(targets)


if __name__ == "__main__":
    main()
