"""Pure FedACG client.

The local objective is deliberately kept minimal:
  loss = ce_weight * CrossEntropy + prox_weight * 0.5 * ||theta - theta_global||^2

No extra algorithm branches are kept here. The client always returns a standard
model state_dict and local accuracy.
"""

import copy

import torch
import torch.nn.functional as F
import torch.optim
from torch.amp import autocast, GradScaler

from train.fedacg.base_client import BaseClient


class FedACGClient(BaseClient):
    """Client used by the pure FedACG training pipeline."""

    def __init__(self, cid, device, backbone, configs):
        super().__init__(cid, device, backbone, configs, copy_backbone=False)
        # global_model is NOT deepcopied here — it would double CPU memory.
        # Instead, the global state dict is stored on CPU in setup()
        # and moved to GPU once per train() call if prox_weight > 0.
        self._global_state = None
        self._global_gpu = None

        self.optimizer = None
        self.scheduler = None
        self.ce_weight = float(getattr(configs, "ce_weight", 1.0))
        self.prox_weight = float(getattr(configs, "prox_weight", 0.0))
        self.label_smoothing = float(getattr(configs, "label_smoothing", 0.0))

    def update_global_model(self, state_dict):
        """Update the cached global state dict (CPU)."""
        self._global_state = state_dict

    def setup(self, state_dict, device, local_lr=None, global_epoch=None, shared_backbone=None):
        """Load the state sent by the server and recreate the local optimizer."""
        if shared_backbone is not None:
            self.backbone = shared_backbone
        self.backbone.load_state_dict(state_dict)
        self._global_state = state_dict
        self.device = device

        if self.train_dataloader is None and self.train_set is not None and len(self.train_set) > 0:
            from torch.utils.data import DataLoader
            self.train_dataloader = DataLoader(
                dataset=self.train_set,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.configs.num_workers,
                pin_memory=device.type == "cuda",
                drop_last=False,
            )

        lr = local_lr if local_lr is not None else self.learning_rate
        sgd_kwargs = dict(
            params=self.backbone.parameters(),
            lr=lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        if self.device.type == "cuda":
            try:
                self.optimizer = torch.optim.SGD(**sgd_kwargs, fused=True)
            except (TypeError, RuntimeError):
                self.optimizer = torch.optim.SGD(**sgd_kwargs)
        else:
            self.optimizer = torch.optim.SGD(**sgd_kwargs)
        local_lr_decay = getattr(self.configs, "local_lr_decay", 1.0)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer=self.optimizer,
            lr_lambda=lambda epoch: local_lr_decay ** epoch,
        )

    def _proximal_loss(self):
        """0.5 * ||theta - theta_global||^2 over trainable parameters.

        Uses _global_gpu (pre-moved to GPU in train()) to avoid per-batch CPU→GPU transfer.
        """
        if self.prox_weight <= 0:
            return None
        if self._global_gpu is None:
            if self._global_state is None:
                return None
            self._global_gpu = [
                self._global_state[n].to(self.device, non_blocking=self.device.type == "cuda")
                for n, _ in self.backbone.named_parameters()
            ]

        params = list(self.backbone.parameters())
        diffs = torch._foreach_sub(params, self._global_gpu)
        norms = torch._foreach_norm(diffs)
        return 0.5 * sum(n.square() for n in norms)

    def train(self):
        self.backbone.train()

        # Pre-move global state to GPU once (avoids per-batch CPU→GPU transfer)
        non_blocking = self.device.type == "cuda"
        if self.prox_weight > 0 and self._global_state is not None:
            self._global_gpu = [
                self._global_state[n].to(self.device, non_blocking=non_blocking)
                for n, _ in self.backbone.named_parameters()
            ]
        else:
            self._global_gpu = None

        amp_device = "cuda" if self.device.type == "cuda" and torch.cuda.is_available() else "cpu"
        scaler = GradScaler(amp_device, enabled=getattr(self.configs, "use_amp", False))

        correct = torch.zeros((), dtype=torch.long, device=self.device)
        total = 0
        running_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        num_batches = 0

        for _ in range(self.local_epochs):
            for data, target in self.train_dataloader:
                data = data.to(self.device, non_blocking=non_blocking)
                target = target.to(self.device, non_blocking=non_blocking)
                self.optimizer.zero_grad(set_to_none=True)

                with autocast(amp_device, enabled=getattr(self.configs, "use_amp", False)):
                    logits = self.backbone(data)
                    ce_loss = F.cross_entropy(
                        logits,
                        target,
                        label_smoothing=self.label_smoothing,
                    )
                    total_loss = self.ce_weight * ce_loss

                    prox_loss = self._proximal_loss()
                    if prox_loss is not None:
                        total_loss = total_loss + self.prox_weight * prox_loss

                scaler.scale(total_loss).backward()
                scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.backbone.parameters(), 10.0)
                scaler.step(self.optimizer)
                scaler.update()

                pred = logits.detach().argmax(dim=1)
                correct += pred.eq(target).sum()
                total += target.size(0)
                running_loss += total_loss.detach().float()
                num_batches += 1

        if self.scheduler is not None:
            self.scheduler.step()

        # Free GPU-side global state
        self._global_gpu = None

        accuracy = float(correct.item()) / total if total > 0 else 0.0
        avg_loss = float(running_loss.item()) / num_batches if num_batches > 0 else 0.0

        return {
            "backbone": {k: v.detach().cpu() for k, v in self.backbone.state_dict().items()},
            "accuracy": accuracy,
            "loss": avg_loss,
        }
