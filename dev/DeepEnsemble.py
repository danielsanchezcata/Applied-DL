import torch
import torch.nn as nn
from BaseModels import BaseModel


class DeepEnsemble(nn.Module):
    def __init__(self, model_class, num_members: int, **model_kwargs):
        super().__init__()
        self.members = nn.ModuleList([model_class(**model_kwargs) for _ in range(num_members)])

    def forward(self, x: torch.Tensor) -> list:
        outputs = []
        with torch.no_grad():
            for m in self.members:
                m.eval()
                outputs.append(m(x))
        return outputs

    def fit(self, train_loader, val_loader=None, epochs: int = 100, lr: float = 1e-3, grad_clip: float | None = None):
        for i, member in enumerate(self.members):
            print(f"Training member {i+1}/{len(self.members)}")
            member.fit(train_loader, val_loader, epochs, lr, grad_clip=grad_clip)

    def predict_gaussian(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Aggregate GaussianHead outputs: returns (mean_mu, total_var, aleatoric, epistemic)."""
        outputs = self.forward(x)
        mus = torch.stack([o[0] for o in outputs])
        log_vars = torch.stack([o[1] for o in outputs])
        mean_mu = mus.mean(dim=0)
        aleatoric = torch.exp(log_vars).mean(dim=0)
        epistemic = mus.var(dim=0)
        total_var = aleatoric + epistemic
        return mean_mu, total_var, aleatoric, epistemic

    def predict_deterministic(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate DeterministicHead outputs: returns (mean_pred, epistemic_var)."""
        outputs = self.forward(x)
        stacked = torch.stack(outputs)
        return stacked.mean(dim=0), stacked.var(dim=0)

    def predict_quantile(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate QuantileHead outputs: returns (mean_quantiles, epistemic_var)."""
        outputs = self.forward(x)
        stacked = torch.stack(outputs)  # (members, batch, num_quantiles, out)
        return stacked.mean(dim=0), stacked.var(dim=0)
