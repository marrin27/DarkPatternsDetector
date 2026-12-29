#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multimodal ROI training (image + text) of the region classifier, with:
- Split by image_id from a single JSON (--ann), or two JSON files (--train_ann/--val_ann).
- Optional balanced sampler, Class-Balanced Loss (Cui) and class-weighted Focal Loss.
- Logit Adjustment (Menon) with a scheduled tau.
- AMP (mixed precision) on CUDA only, grad clipping, ReduceLROnPlateau, early stopping on macroF1, and SWA + BN recalibration.
- Automatic device: CUDA -> MPS -> CPU, unless --device is given.

Defaults: text_dropout 0.05, text_context 0.25, tau 0.60 -> 0.10 with logit adjustment,
and --text_case "preserve" to keep the casing for mBERT cased.
"""

import os, sys, json, time, random, argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from contextlib import nullcontext

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # project root, for model.py and config/

# ---------------------------------------
# AMP: autocast + GradScaler with fallback
# ---------------------------------------
try:
    from torch.amp import autocast as _autocast_modern
    _HAS_TORCH_AMP = True
except Exception:
    _HAS_TORCH_AMP = False
try:
    from torch.cuda.amp import autocast as _autocast_cuda, GradScaler as _GradScaler_cuda
    _HAS_CUDA_AMP = True
except Exception:
    _HAS_CUDA_AMP = False

def seed_everything(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class AverageMeter:
    def __init__(self): 
        self.sum = 0.0
        self.cnt = 0
    def update(self, v, n=1): 
        self.sum += float(v) * n
        self.cnt += n
    @property
    def avg(self): 
        return self.sum / max(1, self.cnt)

def human_time(sec): 
    return f"{sec:.1f}s"

# -------------------- Class-Balanced weights (Cui) --------------------
def effective_num_weights(class_counts, beta=0.9999):
    counts = torch.tensor(class_counts, dtype=torch.float32)
    eff_num = (1.0 - torch.pow(beta, counts)) / (1.0 - beta)
    w = 1.0 / torch.clamp(eff_num, min=1e-8)
    # Scale so the mean weight equals the number of classes (avoids a very low effective lr)
    w = w / w.mean() * len(class_counts)
    return w

# -------------------- Logit Adjustment (Menon) -----------------------
def make_log_prior(priors):
    priors = torch.clamp(priors, 1e-8, 1.0)
    return torch.log(priors)

# -------------------- Dataset helpers --------------------------------
def split_indices_by_image(dataset, val_split=0.2, seed=42):
    """
    Split by image_id to avoid leakage between train and validation.
    Uses the .anns attribute of the base dataset.
    """
    anns = dataset.anns  # list of annotations
    img2idxs = defaultdict(list)
    for i, a in enumerate(anns):
        img2idxs[int(a.get("image_id", -1))].append(i)
    image_ids = list(img2idxs.keys())
    rnd = random.Random(seed); rnd.shuffle(image_ids)
    n_val = max(1, int(round(len(image_ids) * float(val_split))))
    val_ids = set(image_ids[:n_val]); train_ids = set(image_ids[n_val:])
    train_idx = [i for img in train_ids for i in img2idxs[img]]
    val_idx   = [i for img in val_ids   for i in img2idxs[img]]
    return train_idx, val_idx

def read_coco_counts(json_path, C_hint=None):
    try:
        data = json.load(open(json_path, "r", encoding="utf-8"))
        anns = data.get("annotations", [])
        if not anns: 
            return None, None
        counts = Counter(int(a["category_id"]) for a in anns if "category_id" in a)
        if not counts: 
            return None, None
        C = (max(counts.keys()) + 1) if C_hint is None else C_hint
        vec = torch.zeros(C, dtype=torch.float32)
        for k, v in counts.items():
            if 0 <= k < C: 
                vec[k] = float(v)
        priors = vec / max(1.0, vec.sum().item())
        return vec.tolist(), priors
    except Exception:
        return None, None

def collate(batch):
    imgs, labels, texts = [], [], []
    for x, y, t in batch:
        imgs.append(x); labels.append(int(y)); texts.append(t)
    return torch.stack(imgs, 0), torch.tensor(labels, dtype=torch.long), texts

def labels_from_subset(subset):
    """Read .anns whether it is a Subset or the base dataset."""
    if isinstance(subset, Subset):
        anns = subset.dataset.anns
        return [int(anns[i]["category_id"]) for i in subset.indices]
    anns = subset.anns
    return [int(a["category_id"]) for a in anns]

# -------------------- Build datasets/loaders -------------------------
def build_datasets(args):
    from region_dataset import DarkPatternRegionDataset

    # Stronger augmentation with --strong_aug
    aug_strength = args.aug_strength
    post_erase_p = args.post_erase_p
    if args.strong_aug:
        aug_strength = max(aug_strength, 0.80)
        post_erase_p = max(post_erase_p, 0.20)

    if args.ann is not None:
        # Single JSON -> split by image_id
        base_dataset = DarkPatternRegionDataset(
            json_path=args.ann,
            image_root=args.image_root,
            image_size=args.image_size,
            context=args.text_context,          # default 0.25
            text_dropout_p=args.text_dropout,   # default 0.05
            text_case=args.text_case,           # "preserve" by default
            augment=True,
            aug_strength=aug_strength,
            post_erase_p=post_erase_p,
            max_text_len=args.max_text_len,
            seed=args.seed
        )
        train_idx, val_idx = split_indices_by_image(base_dataset, args.val_split, seed=args.seed)
        train_ds = Subset(base_dataset, train_idx)
        # Validation uses a second dataset without augmentation
        val_dataset = DarkPatternRegionDataset(
            json_path=args.ann,
            image_root=args.image_root,
            image_size=args.image_size,
            context=args.text_context,
            text_dropout_p=0.0,         # no text dropout in validation
            text_case=args.text_case,
            augment=False,              # no augmentation in validation
            aug_strength=aug_strength,
            post_erase_p=0.0,           # no random erasing in validation
            max_text_len=args.max_text_len,
            seed=args.seed
        )
        val_ds = Subset(val_dataset, val_idx)
        num_classes = base_dataset.num_classes
    else:
        # Separate JSON files for train and validation
        train_ds = DarkPatternRegionDataset(
            json_path=args.train_ann,
            image_root=args.image_root,
            image_size=args.image_size,
            context=args.text_context,
            text_dropout_p=args.text_dropout,
            text_case=args.text_case,
            augment=True,
            aug_strength=aug_strength,
            post_erase_p=post_erase_p,
            max_text_len=args.max_text_len,
            seed=args.seed
        )
        val_ds = DarkPatternRegionDataset(
            json_path=args.val_ann,
            image_root=args.image_root,
            image_size=args.image_size,
            context=args.text_context,
            text_dropout_p=0.0,
            text_case=args.text_case,
            augment=False,
            aug_strength=aug_strength,
            post_erase_p=0.0,
            max_text_len=args.max_text_len,
            seed=args.seed
        )
        num_classes = train_ds.num_classes
    return train_ds, val_ds, num_classes

def make_dataloaders(args, train_ds, val_ds, num_classes):
    # Optional balanced sampler (inverse frequency)
    sampler = None
    if args.sampler == "balance":
        y_train = labels_from_subset(train_ds)
        cnt = Counter(y_train)
        inv = {c: 1.0 / max(1, cnt[c]) for c in cnt}
        weights = [inv[y] for y in y_train]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None),
        sampler=sampler, num_workers=args.workers, pin_memory=True,
        collate_fn=collate, drop_last=True
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, collate_fn=collate
    )

    # Class counts and priors
    y_train = labels_from_subset(train_ds)
    class_counts = [0] * num_classes
    for y in y_train:
        if 0 <= y < num_classes: 
            class_counts[y] += 1
    priors = torch.tensor(class_counts, dtype=torch.float32)
    priors = priors / max(1.0, priors.sum().item())
    return train_dl, val_dl, class_counts, priors

# -------------------- Model --------------------
def load_model(args, num_classes):
    """
    Build the MultimodalFasterRCNN_EfficientB0 defined in model.py.
    """
    from model import MultimodalFasterRCNN_EfficientB0
    model = MultimodalFasterRCNN_EfficientB0(
        num_classes=num_classes,
        text_model_name=args.text_encoder,
        text_dropout_p=args.text_dropout,
        text_max_len=args.max_text_len
    )
    return model

# -------------------- Training / evaluation --------------------
def train_one_epoch(model, loader, optimizer, device, scaler, epoch,
                    loss_kind, class_weights, logit_prior, tau_now,
                    amp_ctx, clip_grad=1.0):
    model.train()
    meter = AverageMeter()
    for images, labels, texts in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx():
            logits = model.mm_infer(images, texts, device=device)
            # Logit Adjustment (optional)
            if logit_prior is not None and tau_now is not None:
                logits = logits + (tau_now * logit_prior.to(logits.device))
            # Loss according to --loss
            if loss_kind == "ce":
                # Cross-entropy with light smoothing (could be 0.0 on small datasets)
                loss = F.cross_entropy(
                    logits, labels,
                    weight=(class_weights.to(logits.device) if class_weights is not None else None),
                    label_smoothing=0.05
                )
            elif loss_kind == "cbce":
                # Class-Balanced Cross-Entropy (Cui), effective-number weights
                loss = F.cross_entropy(
                    logits, labels,
                    weight=(class_weights.to(logits.device) if class_weights is not None else None)
                )
            elif loss_kind == "focal":
                # Focal Loss + class_weights => Class-Balanced Focal
                gamma = 2.0
                ce = F.cross_entropy(
                    logits, labels,
                    reduction="none",
                    weight=(class_weights.to(logits.device) if class_weights is not None else None)
                )
                pt = torch.exp(-ce)
                loss = ((1.0 - pt) ** gamma * ce).mean()
            else:
                raise ValueError(f"Unknown loss kind: {loss_kind}")

        scaler.scale(loss).backward()
        if clip_grad and clip_grad > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()
        meter.update(loss.item(), images.size(0))
    return meter.avg

@torch.no_grad()
def evaluate(model, loader, device, amp_ctx, loss_kind, class_weights):
    model.eval()
    meter = AverageMeter()
    all_preds, all_labels = [], []

    for images, labels, texts in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with amp_ctx():
            logits = model.mm_infer(images, texts, device=device)
            # Validation loss with the same criterion (no logit adjustment), for logging
            if loss_kind == "focal":
                gamma = 2.0
                ce = F.cross_entropy(
                    logits, labels, reduction="none",
                    weight=(class_weights.to(logits.device) if class_weights is not None else None)
                )
                pt = torch.exp(-ce)
                loss = ((1.0 - pt) ** gamma * ce).mean()
            elif loss_kind == "ce":
                loss = F.cross_entropy(
                    logits, labels,
                    weight=(class_weights.to(logits.device) if class_weights is not None else None),
                    label_smoothing=0.05
                )
            else:  # "cbce"
                loss = F.cross_entropy(
                    logits, labels,
                    weight=(class_weights.to(logits.device) if class_weights is not None else None)
                )
            preds = torch.argmax(logits, dim=1)

        meter.update(loss.item(), images.size(0))
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = accuracy_score(y_true, y_pred)
    macroF1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, digits=3, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return meter.avg, acc, macroF1, report, cm

@torch.no_grad()
def update_bn_with_mm(loader, model, device, amp_ctx):
    # Recalibrate BN: run the model in train mode over the data, updating only BN statistics
    was_training = model.training
    model.train()
    # Reset the running statistics of every BN layer
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm2d)):
            m.reset_running_stats()
    for images, _, texts in loader:
        images = images.to(device, non_blocking=True)
        with amp_ctx():
            _ = model.mm_infer(images, texts, device=device)
    model.train(was_training)

# -------------------- Main --------------------
def main():
    p = argparse.ArgumentParser()

    # Data
    p.add_argument("--image_root", type=str, default=str(HERE / "images"))
    p.add_argument("--ann", type=str, default=None, help="Single COCO-like JSON (default: training/annotations.json).")
    p.add_argument("--val_split", type=float, default=0.20)
    p.add_argument("--train_ann", type=str, default=None, help="Training JSON (manual split)")
    p.add_argument("--val_ann", type=str, default=None, help="Validation JSON (manual split)")
    p.add_argument("--image_size", type=int, default=224)
    # Augmentation
    p.add_argument("--strong_aug", action="store_true", help="Stronger data augmentation")
    p.add_argument("--aug_strength", type=float, default=0.50)
    p.add_argument("--post_erase_p", type=float, default=0.00)
    # Text / OCR
    p.add_argument("--text_context", type=float, default=0.25, help="Context around the bbox (0-1)")
    p.add_argument("--text_dropout", type=float, default=0.05, help="Probability of dropping the text (simulates OCR failure)")
    p.add_argument("--text_case", type=str, default="preserve", choices=["auto", "preserve", "lower"], help="Casing of the input OCR text")
    p.add_argument("--max_text_len", type=int, default=128)
    # Pretrained model
    p.add_argument("--text_encoder", type=str, default="bert-base-multilingual-cased")
    # Training
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--sampler", type=str, default="none", choices=["none", "balance"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--clip_grad", type=float, default=1.0)
    # Loss / imbalance
    p.add_argument("--loss", type=str, default="cbce", choices=["ce", "focal", "cbce"])
    p.add_argument("--cb_beta", type=float, default=0.999)
    p.add_argument("--use_logit_adj", action="store_true")
    p.add_argument("--tau_start", type=float, default=0.60)  # initial tau for logit adjustment
    p.add_argument("--tau_end", type=float, default=0.10)    # final tau for logit adjustment
    # Early stopping / scheduler / SWA
    p.add_argument("--monitor", type=str, default="macroF1", choices=["acc", "macroF1"])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--min_delta", type=float, default=0.001)
    p.add_argument("--plateau_factor", type=float, default=0.5)
    p.add_argument("--plateau_patience", type=int, default=5)
    p.add_argument("--swa", action="store_true")
    p.add_argument("--swa_start", type=float, default=0.75,
                   help="SWA start: an epoch if >= 1, a fraction of --epochs if < 1.")
    p.add_argument("--out", type=str, default="runs/multimodal_frcnn_efficientb0_full.pth", help="Where to save the best model")
    p.add_argument("--seed", type=int, default=42)
    # Device
    p.add_argument("--amp", action="store_true", help="Use AMP (mixed precision) if CUDA is available")
    p.add_argument("--device", type=str, default="auto", help="Device: auto|cuda|cpu|mps. 'auto' picks cuda->mps->cpu.")

    args = p.parse_args()

    # Accept the context as a percentage (>1)
    if args.text_context > 1.0: 
        args.text_context /= 100.0
    args.text_context = max(0.0, min(1.0, float(args.text_context)))

    # AUTO-DEVICE
    if args.device == "auto":
        if torch.cuda.is_available():
            device_str = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_str = "mps"
        else:
            device_str = "cpu"
    else:
        device_str = args.device
    device = torch.device(device_str)

    # AMP only if requested and supported by the GPU
    amp_enabled = bool(args.amp and device_str == "cuda" and _HAS_CUDA_AMP)
    print(f"\n[Device] Using '{device_str}'. AMP={'ON' if amp_enabled else 'OFF'}")

    def make_amp_ctx():
        if not amp_enabled:
            return nullcontext
        if _HAS_TORCH_AMP:
            return lambda: _autocast_modern(device_type="cuda", enabled=True)
        else:
            return lambda: _autocast_cuda(enabled=True)

    amp_ctx = make_amp_ctx()
    class _DummyScaler:
        def scale(self, x): return x
        def unscale_(self, opt): return None
        def step(self, opt): opt.step()
        def update(self): return None
    scaler = _GradScaler_cuda(enabled=True) if amp_enabled else _DummyScaler()

    # ----------------------------------------------------------------
    seed_everything(args.seed)

    # Datasets and DataLoaders
    if args.ann is None and args.train_ann is None and args.val_ann is None:
        args.ann = str(HERE / "annotations.json")
    if args.ann is None and (args.train_ann is None or args.val_ann is None):
        raise SystemExit("Provide --ann <json>, or both --train_ann and --val_ann.")
    train_ds, val_ds, num_classes = build_datasets(args)
    train_dl, val_dl, class_counts, priors = make_dataloaders(args, train_ds, val_ds, num_classes)

    print(f"\nPreset: sampler=({args.sampler}) | AMP={amp_enabled} | loss={args.loss} | logit_adj={'ON' if args.use_logit_adj else 'OFF'}")
    print("Class counts:", class_counts)

    # Class weights (effective number) for the balanced losses
    class_weights = None
    if args.loss in ["ce", "cbce", "focal"]:
        class_weights = effective_num_weights(class_counts, beta=args.cb_beta)

    # Logit adjustment priors
    logit_prior = make_log_prior(priors) if args.use_logit_adj else None

    # Model, optimiser, scheduler
    model = load_model(args, num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.plateau_factor, patience=args.plateau_patience
    )

    # SWA setup
    try:
        from torch.optim.swa_utils import AveragedModel
    except Exception:
        AveragedModel = None
    use_swa = args.swa and (AveragedModel is not None)
    swa_model, swa_start_epoch = None, None
    if use_swa:
        swa_model = AveragedModel(model)
        if args.swa_start < 1:
            swa_start_epoch = int(args.epochs * args.swa_start)
        else:
            swa_start_epoch = int(args.swa_start)

    # Early stopping
    best_metric = -1e9
    best_path = Path(args.out); best_path.parent.mkdir(parents=True, exist_ok=True)
    no_improve = 0; t0_all = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        # Linear tau schedule from tau_start to tau_end with logit adjustment
        tau_now = None
        if logit_prior is not None:
            frac = (epoch - 1) / max(1, args.epochs - 1)
            tau_now = args.tau_start + (args.tau_end - args.tau_start) * frac

        train_loss = train_one_epoch(
            model, train_dl, optimizer, device, scaler, epoch,
            loss_kind=args.loss, class_weights=class_weights,
            logit_prior=logit_prior, tau_now=tau_now,
            amp_ctx=amp_ctx, clip_grad=args.clip_grad
        )
        val_loss, val_acc, val_macroF1, report, cm = evaluate(
            model, val_dl, device, amp_ctx, args.loss, class_weights
        )

        scheduler.step(val_loss)

        if use_swa and epoch >= max(1, swa_start_epoch):
            swa_model.update_parameters(model)

        watched = val_macroF1 if args.monitor == "macroF1" else val_acc
        improved = watched > (best_metric + args.min_delta)
        if improved:
            best_metric = watched; no_improve = 0
            torch.save(model.state_dict(), best_path.as_posix())
            print(f"✅ Improved model saved to: {best_path}")
        else:
            no_improve += 1
            print(f"⚠️ No improvement. early_stop_counter = {no_improve}")

        print(f"\n🟢 [Epoch {epoch}/{args.epochs}] "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_acc={val_acc*100:.2f}% | macroF1={val_macroF1:.3f} | time={human_time(time.time()-t0)}\n")
        print("📊 Per-class report:\n" + report)
        print("🧩 Confusion matrix:\n" + np.array2string(cm, max_line_width=140))

        if no_improve >= args.patience:
            print("🛑 Early stopping.")
            break

    # SWA finalize: load the averaged weights and recompute BN
    if use_swa:
        print("\n🔁 Applying SWA and recomputing BN...")
        model.load_state_dict(swa_model.state_dict(), strict=False)
        update_bn_with_mm(train_dl, model, device, amp_ctx)

    # Load the best saved checkpoint
    if best_path.exists():
        model.load_state_dict(torch.load(best_path.as_posix(), map_location=device), strict=False)

    # Final metrics of the best model
    val_loss, val_acc, val_macroF1, report, cm = evaluate(model, val_dl, device, amp_ctx, args.loss, class_weights)
    print("\n📌 Final metrics of the best model:")
    print(f"  - val_loss={val_loss:.4f}")
    print(f"  - val_acc={val_acc*100:.2f}%")
    print(f"  - macroF1={val_macroF1:.3f}")
    print("📊 Per-class report:\n" + report)
    print("🧩 Confusion matrix:\n" + np.array2string(cm, max_line_width=140))
    print(f"\n⏱️ Total time: {human_time(time.time()-t0_all)}\n")

if __name__ == "__main__":
    main()
