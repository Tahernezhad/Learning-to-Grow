import csv
import os

import numpy as np
import torch

from .network import NeuralNet


class Trainer:
    """
    End-to-end gradient-descent trainer.

    Each epoch rolls the GNN policy through `num_devo_steps` developmental
    steps, computes the differentiable fitness loss, and updates the GNN
    weights with Adam.
    """

    def __init__(
        self,
        seedling,
        environment,
        model_config,
        num_epochs=500,
        learning_rate=1e-3,
        weight_decay=0.0,
        grad_clip=1.0,
        run_dir=None,
        verbose=False,
        print_every=1,
        num_devo_steps=10,
        node_delta_scale: float = 1.0,
        area_delta_scale: float = 0.1,
        device="cpu",
        problem_name: str = None,
    ):
        self.seedling = seedling
        self.environment = environment
        self.model_config = model_config
        self.problem_name = problem_name
        self.num_epochs = num_epochs
        self.num_devo_steps = num_devo_steps
        self.node_delta_scale = float(node_delta_scale)
        self.area_delta_scale = float(area_delta_scale)
        self.run_dir = run_dir
        self.verbose = verbose
        self.print_every = print_every
        self.grad_clip = grad_clip
        self.device = torch.device(device)

        self.net = NeuralNet(model_config=model_config, device=device)
        self.optimizer = torch.optim.Adam(
            self.net.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.best_loss = float("inf")
        self.best_state_dict = None
        self.best_epoch = -1

    def fit(self):
        history = []
        self.net.model.train()
        for epoch in range(self.num_epochs):
            self.optimizer.zero_grad()
            final_fitness, _ = self.net.rollout(
                self.seedling,
                self.environment,
                self.num_devo_steps,
                node_delta_scale=self.node_delta_scale,
                area_delta_scale=self.area_delta_scale,
            )
            loss = final_fitness.score
            if not loss.requires_grad:
                # Truss collapsed at every step; nothing to learn this epoch.
                loss_val = float(loss.detach().cpu())
            else:
                loss.backward()
                if self.grad_clip is not None and self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.net.model.parameters(), self.grad_clip
                    )
                self.optimizer.step()
                loss_val = float(loss.detach().cpu())

            improved = loss_val < self.best_loss
            if improved:
                self.best_loss = loss_val
                self.best_epoch = epoch
                self.best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in self.net.model.state_dict().items()
                }

            history.append((epoch, loss_val))

            if self.verbose and (epoch % self.print_every == 0):
                flag = "  ↓NEW" if improved else ""
                print(
                    f"Epoch: {epoch} | Loss: {loss_val:.6f} | "
                    f"Best: {self.best_loss:.6f} (ep {self.best_epoch}){flag}"
                )

        self._write_loss_csv(history)
        self._save_best_model()
        print(
            f"\nFinished. Best epoch: {self.best_epoch} with loss {self.best_loss:.6f}"
        )

    def _write_loss_csv(self, history):
        path = os.path.join(self.run_dir, "loss_plot.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Epoch", "Loss"])
            for ep, ls in history:
                w.writerow([ep, ls])

    def _save_best_model(self):
        if self.best_state_dict is None:
            print("Warning: no improving epoch — saving final weights instead.")
            self.best_state_dict = {
                k: v.detach().cpu().clone()
                for k, v in self.net.model.state_dict().items()
            }
        path = os.path.join(self.run_dir, "best_model.pt")
        torch.save(
            {
                "model_config": self.model_config,
                "state_dict": self.best_state_dict,
                "best_loss": self.best_loss,
                "best_epoch": self.best_epoch,
                "node_delta_scale": self.node_delta_scale,
                "area_delta_scale": self.area_delta_scale,
                "num_devo_steps": self.num_devo_steps,
                "problem_name": self.problem_name,
            },
            path,
        )
