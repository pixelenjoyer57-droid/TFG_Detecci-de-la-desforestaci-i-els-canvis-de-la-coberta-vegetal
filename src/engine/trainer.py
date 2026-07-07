"""The training loop, shared by both transfer-learning phases.

Phase 1 (feature extraction): the encoder is frozen (except the new input layer)
and the learning rate is 1e-4, so the randomly-initialised decoder and attention
gates converge without corrupting the pretrained ImageNet weights.

Phase 2 (fine-tuning): everything is unfrozen and the learning rate is 1e-5
(ten times smaller), so the encoder adapts gently to satellite imagery.

The freeze/unfreeze decision is made on the MODEL before calling train_model;
this loop just trains whatever parameters are trainable. It saves the checkpoint
only when the validation loss improves (so the saved model is the best one seen,
not the last) and writes the loss history to CSV for the loss-curve figure.
"""
import csv

import torch
import torch.optim as optim
from tqdm import tqdm


def train_model(
    model,
    criterion,
    train_loader,
    val_loader,
    device,
    epochs: int,
    lr: float,
    checkpoint_path,
    history_csv=None,
):
    # Give the optimizer ONLY the parameters that require gradients. In phase 1
    # the frozen encoder parameters have requires_grad=False, so they are skipped
    # automatically and the optimizer never updates them.
    params = [p for p in model.parameters() if p.requires_grad]
    # Adam: the optimizer. It adapts the step size per parameter using running
    # averages of the gradients, which makes it robust with little tuning.
    optimizer = optim.Adam(params, lr=lr)

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    best_val_loss = float("inf")  # track the best validation loss seen so far

    def unpack(batch):
        # The bi-temporal loader yields (images, masks, valid); the single-image
        # loader yields (images, masks). Handle both, moving tensors to the GPU.
        if len(batch) == 3:
            images, masks, valid = batch
            return images.to(device), masks.to(device), valid.to(device)
        images, masks = batch
        return images.to(device), masks.to(device), None

    for epoch in range(1, epochs + 1):
        # ----- training pass -----
        model.train()  # train mode: BatchNorm updates its running stats, etc.
        train_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch}/{epochs}]")  # progress bar
        for batch in loop:
            images, masks, valid = unpack(batch)
            preds = model(images)                  # forward pass
            loss = criterion(preds, masks, valid)  # how wrong are we

            optimizer.zero_grad()  # clear gradients from the previous step
            loss.backward()        # backpropagation: compute all gradients
            optimizer.step()       # update the weights: w <- w - lr * gradient

            train_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        # ----- validation pass (no gradients, no weight updates) -----
        model.eval()  # eval mode: BatchNorm uses fixed stats, etc.
        val_loss = 0.0
        with torch.no_grad():  # do not build the gradient graph: faster, less memory
            for batch in val_loader:
                images, masks, valid = unpack(batch)
                val_loss += criterion(model(images), masks, valid).item()

        avg_train = train_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        print(f"Epoch {epoch} | train loss {avg_train:.4f} | val loss {avg_val:.4f}")

        # ----- dynamic checkpointing -----
        # Save only when validation improves, so we keep the best-generalising
        # model and never overwrite it with a later, overfitted one.
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> new best model saved (val loss {best_val_loss:.4f})")

    # Persist the loss history so the training/validation loss curve can be drawn.
    if history_csv is not None:
        with open(history_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss"])
            writer.writerows(zip(history["epoch"], history["train_loss"], history["val_loss"]))
        print(f"Loss history written to {history_csv}")

    return history, best_val_loss
