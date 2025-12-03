import torch
import torch.nn as nn
import numpy as np
import polars as pl
from janestreet.metrics import WeightedR2Loss, r2_weighted,WeightedMSELoss
from tqdm.auto import tqdm

class SimpleGRUBase(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout_rate: float = 0.2,
        hidden_sizes_linear=None,
        dropout_rates_linear=None,
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=(dropout_rate if num_layers > 1 else 0.0),
        )
        self.rnn_dropout = nn.Dropout(dropout_rate)
        # ---------- Linear head ----------
        if hidden_sizes_linear:
            layers = []
            if dropout_rates_linear is None:
                dropout_rates_linear = [0.0] * len(hidden_sizes_linear)

            for i, hdim in enumerate(hidden_sizes_linear):
                in_features = hidden_dim if i == 0 else hidden_sizes_linear[i - 1]
                layers.append(nn.Linear(in_features, hdim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout_rates_linear[i]))

            layers.append(nn.Linear(hidden_sizes_linear[-1], 1))
        else:
            layers = [nn.Linear(hidden_dim, 1)]

        self.fc = nn.Sequential(*layers)

    def forward(self, x, hidden=None):
        B, T, _ = x.shape

        out, h = self.gru(x, hidden)  # (B,T,H)
        out = self.rnn_dropout(out)
        out = out.reshape(B * T, -1)
        out = self.fc(out)
        out = out.reshape(B, T)

        return out, h


class MultiTargetGRU(nn.Module):
    """
    Output format:
        y_pred: (B, T)
        aux_pred: (B, T, num_aux)
        hidden: list of hidden states
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        num_aux_targets: int = 4,
        **base_params,
    ):
        super().__init__()
        self.num_aux = num_aux_targets

        # --- multiple aux heads ---
        self.aux_heads = nn.ModuleList(
            [
                SimpleGRUBase(
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    **base_params,
                )
                for _ in range(num_aux_targets)
            ]
        )

        # --- main head combining aux outputs ---
        self.main_fc = nn.Linear(num_aux_targets, 1)

    def forward(self, x, hidden=None):
        B, T, _ = x.shape

        if hidden is None:
            hidden = [None] * self.num_aux

        aux_outputs = []
        new_hidden = []

        for i in range(self.num_aux):
            out_i, h_i = self.aux_heads[i](x, hidden[i])
            aux_outputs.append(out_i)
            new_hidden.append(h_i)

        aux_pred = torch.stack(aux_outputs, dim=-1)  # (B,T,num_aux)

        main_pred = self.main_fc(aux_pred.reshape(B * T, self.num_aux))
        main_pred = main_pred.reshape(B, T)

        return main_pred, aux_pred, new_hidden
    

def multitask_loss(
    main_pred,
    aux_pred,
    y_main,
    y_aux,
    w,
    aux_weight: float = 0.1,
    criterion: nn.Module = None,
):
    """
    main_pred: (B,T)
    aux_pred:  (B,T,4)
    y_main:    (B,T)
    y_aux:     (B,T,4)
    w:         (B,T)
    """
    if criterion is None:
        criterion = WeightedMSELoss()

    # main loss
    loss = criterion(main_pred.flatten(), y_main.flatten(), w.flatten())

    # aux losses
    for i in range(aux_pred.shape[-1]):
        loss += aux_weight * criterion(
            aux_pred[:, :, i].flatten(), y_aux[:, :, i].flatten(), w.flatten()
        )

    return loss

def train_one_day(model, optimizer, X, y_main, y_aux, w, aux_weight=0.4,
                  batch_size=64):
    """
    X:        [n_symbols, 968, features]
    y_main:   [n_symbols, 968]
    y_aux:    [n_symbols, 968, 4]
    w:        [n_symbols, 968]
    """

    model.train()
    n_symbols = X.shape[0]

    # --- Shuffle symbols inside a day ---
    perm = torch.randperm(n_symbols, device=X.device)
    X = X[perm]
    y_main = y_main[perm]
    y_aux = y_aux[perm]
    w = w[perm]

    total_loss = 0.0
    num_batches = 0

    for start in range(0, n_symbols, batch_size):
        end = start + batch_size

        X_b = X[start:end]        # [B, 968, F]
        yb_main = y_main[start:end]
        yb_aux  = y_aux[start:end]
        wb      = w[start:end]

        optimizer.zero_grad()

        pred_main, pred_aux, _ = model(X_b, hidden=None)

        criterion = WeightedMSELoss()

        # main loss
        loss_main = criterion(pred_main.reshape(-1), yb_main.reshape(-1), wb.reshape(-1))

        # aux loss
        loss_aux = 0.0
        for i in range(pred_aux.shape[-1]):     # 4 个 aux target
            loss_aux += criterion(
                pred_aux[:,:,i].reshape(-1),
                yb_aux[:,:,i].reshape(-1),
                wb.reshape(-1)
            )
        

        loss = loss_main + aux_weight * loss_aux
        loss.backward()

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        del X_b, yb_main, yb_aux, wb, pred_main, pred_aux, loss, loss_main, loss_aux
        torch.cuda.empty_cache()

    return total_loss / num_batches


def validate_one_day(model, X, y_main, w):
    """
    Only use the MAIN prediction for validation R2
    """

    model.eval()
    with torch.no_grad():
        main_pred, _, _ = model(X)

    main_pred_np = main_pred.detach().cpu().numpy().reshape(-1)
    y_np = y_main.detach().cpu().numpy().reshape(-1)
    w_np = w.detach().cpu().numpy().reshape(-1)

    return r2_weighted(y_np, main_pred_np, w_np)


# ======================================================================
#  PREDICT (per day)
# ======================================================================
def predict_one_day(model, X):
    """
    X: (N,T,K)
    return: numpy array (N*T,)
    """
    model.eval()
    with torch.no_grad():
        main_pred, _, _ = model(X)
        return main_pred.detach().cpu().numpy().reshape(-1)
    
