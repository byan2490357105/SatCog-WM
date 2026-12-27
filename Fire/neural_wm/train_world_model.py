"""Linux GPU training script for SatFireJEPAWorldModel."""

from __future__ import annotations

import argparse
import os
import torch
from torch.utils.data import DataLoader, random_split

from datasets import SatFireSimCFDataset, WildfireSpreadTSDataset
from model import SatFireJEPALoss, SatFireJEPAWorldModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SatFireJEPAWorldModel on Linux GPU")
    p.add_argument("--data-mode", choices=["simcf", "wildfirespreadts"], default="simcf")
    p.add_argument("--data-dir", type=str, default="./data/wildfirespreadts")
    p.add_argument("--num-episodes", type=int, default=400)
    p.add_argument("--seq-len", type=int, default=12)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--amp", action="store_true", help="Enable PyTorch AMP mixed precision")
    p.add_argument("--save-dir", type=str, default="./checkpoints")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.data_mode == "simcf":
        cache = os.path.join(args.save_dir, f"simcf_{args.num_episodes}ep.npz")
        full_ds = SatFireSimCFDataset(num_episodes=args.num_episodes, seq_len=args.seq_len, cache_path=cache)
    else:
        full_ds = WildfireSpreadTSDataset(data_dir=args.data_dir, seq_len=args.seq_len)

    n_val = max(1, int(0.15 * len(full_ds)))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96).to(device)
    print(f"SatFireJEPAWorldModel initialized on {device} | Params: {model.count_parameters():,}")

    criterion = SatFireJEPALoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            static_ctx = batch["static_ctx"].to(device)
            goes_seq = batch["goes_seq"].to(device)
            smoke_seq = batch["smoke_seq"].to(device)
            action_seq = batch["action_seq"].to(device)
            wind_seq = batch["wind_seq"].to(device)
            active_gt = batch["active_gt"].to(device)
            burned_gt = batch["burned_gt"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, action_seq, wind_seq)
                loss, _ = criterion(out, active_gt, burned_gt, goes_seq, smoke_mask=smoke_seq)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())

        scheduler.step()
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
            for batch in val_loader:
                static_ctx = batch["static_ctx"].to(device)
                goes_seq = batch["goes_seq"].to(device)
                smoke_seq = batch["smoke_seq"].to(device)
                action_seq = batch["action_seq"].to(device)
                wind_seq = batch["wind_seq"].to(device)
                active_gt = batch["active_gt"].to(device)
                burned_gt = batch["burned_gt"].to(device)

                out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, action_seq, wind_seq, deterministic=True)
                loss, _ = criterion(out, active_gt, burned_gt, goes_seq, smoke_mask=smoke_seq)
                val_loss += float(loss.item())
                pred = (torch.sigmoid(out["burned_logits"]) > 0.5).float()
                inter = (pred * burned_gt).sum()
                union = ((pred + burned_gt) > 0).float().sum() + 1e-6
                val_iou += float((inter / union).item())

        val_loss /= max(1, len(val_loader))
        val_iou /= max(1, len(val_loader))
        print(f"Epoch {epoch:03d}/{args.epochs} | TrainLoss={train_loss / len(train_loader):.4f} | ValLoss={val_loss:.4f} | ValBurnIoU={val_iou:.3f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(args.save_dir, "best_satfire_wm.pt")
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, ckpt_path)


if __name__ == "__main__":
    main()
