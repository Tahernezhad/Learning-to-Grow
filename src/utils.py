import os
import torch

from datetime import datetime


def make_run_dir():
    """Makes new directory for run."""
    project_dir_path = os.getcwd()
    if project_dir_path.endswith("src"):
        project_dir_path = project_dir_path[:-len("src")]

    data_dir_path = os.path.join(project_dir_path, "data")
    if not os.path.isdir(data_dir_path):
        os.mkdir(data_dir_path)

    now = datetime.now()
    dt_string = now.strftime("%d-%m-%Y-%H-%M-%S")
    run_dir_path = os.path.join(data_dir_path, dt_string)
    if not os.path.isdir(run_dir_path):
        os.mkdir(run_dir_path)

    return run_dir_path


class Normalizer:
    """
    Running-statistics normalizer for torch tensors.

    Running mean/var are detached buffers (not part of the autograd graph),
    but normalize() preserves gradients on the input tensor.
    """

    def __init__(self, input_space, dtype=torch.float32, device="cpu"):
        self.dtype = dtype
        self.device = torch.device(device)
        self.mean = torch.zeros(input_space, dtype=dtype, device=self.device)
        self.var = torch.zeros(input_space, dtype=dtype, device=self.device)
        self.count = 1e-4
        self.batch_count = 1
        self.epsilon = 1e-8
        self.clipob = 10.0

    @torch.no_grad()
    def observe(self, x):
        """Update running stats from a [B, dim] (or [dim]) tensor."""
        x = x.detach().to(dtype=self.dtype, device=self.device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        org_mean = x.mean(dim=0)
        org_var = x.var(dim=0, unbiased=False)

        delta = org_mean - self.mean
        tot_count = self.count + self.batch_count

        self.mean = self.mean + delta * self.batch_count / tot_count
        m_a = self.var * self.count
        m_b = org_var * self.batch_count
        m = m_a + m_b + delta.pow(2) * self.count * self.batch_count / tot_count
        self.var = m / tot_count
        self.count = tot_count

    def normalize(self, x):
        """Whiten using running stats; gradients flow through x only."""
        std = torch.sqrt(self.var + self.epsilon)
        return torch.clamp((x - self.mean) / std, -self.clipob, self.clipob)
