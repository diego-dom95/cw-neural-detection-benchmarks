"""Single-device training on balanced batches of simulated data."""
import math
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .validation import evaluate


def fit(model, stream, *, steps: int, batch_size: int = 32,
        depths=(3., 5., 8., 11.), learning_rate: float = 1e-4,
        validation_interval: int, validation_seed: int, calibration_count: int,
        noise_count: int, signal_count: int, evaluation_batch_size: int = 8,
        checkpoint: str | Path):
    """Train in place and restore the highest mean validation recovery.

    One depth per optimizer step, in the order given. The validation population
    stays fixed across checks. The caller supplies a fresh checkpoint path and
    is responsible for using separate final evaluation draws.
    """
    counts = (steps, batch_size, validation_interval, calibration_count,
              noise_count, signal_count, evaluation_batch_size)
    if any(type(count) is not int or count < 1 for count in counts) or batch_size % 2:
        raise ValueError("positive integer counts and an even training batch size required")
    if not depths or any(not math.isfinite(depth) or depth <= 0 for depth in depths):
        raise ValueError("training depths must be positive and finite")
    if len(set(depths)) != len(depths) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("require distinct depths and a finite positive learning rate")
    if stream.generator.initial_seed() in range(validation_seed, validation_seed + 3):
        raise ValueError("training and validation seeds must be disjoint")
    destination = Path(checkpoint)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best = -1.0
    history = []
    model.train()
    for step in range(1, steps + 1):
        depth = depths[(step - 1) % len(depths)]
        inputs, labels = stream.batch(batch_size, depth)
        optimizer.zero_grad(set_to_none=True)
        loss = binary_cross_entropy_with_logits(model(inputs), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        if step % validation_interval and step != steps:
            continue
        result, _ = evaluate(model, stream, list(depths), calibration_count=calibration_count,
                             noise_count=noise_count, signal_count=signal_count,
                             batch_size=evaluation_batch_size, seed=validation_seed)
        merit = sum(row["fraction"] for row in result["signals"].values()) / len(depths)
        history.append({"step": step, "examples": step * batch_size,
                        "mean_validation_pdet": merit, "validation": result})
        if merit > best:
            best = merit
            selected = {"step": step, "model_state_dict": model.state_dict(),
                        "mean_validation_pdet": merit}
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            torch.save(selected, temporary)
            temporary.replace(destination)
    chosen = torch.load(destination, map_location="cpu", weights_only=True)
    model.load_state_dict(chosen["model_state_dict"])
    model.eval()
    return {"selected_step": chosen["step"], "history": history}
