import ast
import json
import os
import re
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import optuna
import pandas as pd
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.nn.functional as F
from optuna.samplers import GridSampler, NSGAIISampler
from sklearn.metrics import f1_score

from utils import average_MD, cross_entropy, get_data, load_member_results, sigmoid


class EDO(nn.Module):
    """Ensemble Diversity Optimisation (EDO).
    
    Reliability-aware ensemble selection with differentiable K selection and
    importance weighting to handle class imbalance.
    """
    
    def __init__(self, k_min: int = 1, k_max: int = 3, n_classes: int = 2, 
                 shuffle_ensembles: bool = True):
        """
        Args:
            k_min: Minimum number of ensemble members
            k_max: Maximum number of ensemble members
            n_classes: Number of output classes
            shuffle_ensembles: Whether to shuffle members during training
        """
        super().__init__()
        self.k_min = k_min
        self.k_max = k_max
        self.n_classes = n_classes
        self.shuffle_ensembles = shuffle_ensembles
        
        # Learnable weights and scaling
        self.weights = nn.Parameter(torch.randn(k_max))
        self.weight_scale = nn.Parameter(torch.tensor(3.0))
        
        # Gumbel-Softmax for K selection
        self.k_logits = nn.Parameter(torch.zeros(k_max - k_min + 1))
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        
        # Buffers for tracking best ensembles
        self.register_buffer('best_indices', torch.zeros(k_max, dtype=torch.long))
        self.register_buffer('best_weights', torch.zeros(k_max))
        self.register_buffer('original_indices', torch.arange(k_max))
        self.register_buffer('possible_k', torch.arange(k_min, k_max + 1))
        
        self._last_effective_k = None

    def _gumbel_softmax_sample(self, logits: torch.Tensor) -> torch.Tensor:
        """Gumbel-Softmax reparameterization for differentiable K selection."""
        eps = 1e-20
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + eps) + eps)
        y = (logits + gumbel_noise) / self.temperature
        return torch.softmax(y, dim=-1)
    
    def _normalize_predictions(self, soft_preds_list: List[torch.Tensor]) -> torch.Tensor:
        """Normalize predictions to [N, K, C] format."""
        soft_preds = torch.stack([
            x.detach().clone() if isinstance(x, torch.Tensor)
            else torch.tensor(x, dtype=torch.float32)
            for x in soft_preds_list
        ], dim=1)
        
        if self.training and soft_preds.requires_grad:
            soft_preds = soft_preds.requires_grad_(True)
        
        # Handle different tensor shapes
        if len(soft_preds.shape) == 2:
            n = len(soft_preds_list)
            k = len(soft_preds_list[0]) if hasattr(soft_preds_list[0], '__len__') else 1
            soft_preds = soft_preds.view(n, k, -1)
        elif len(soft_preds.shape) == 3 and soft_preds.shape[0] != len(soft_preds_list):
            dims = list(range(len(soft_preds.shape)))
            instance_dim = max(enumerate(soft_preds.shape), key=lambda x: x[1])[0]
            class_dim = min(enumerate(soft_preds.shape), 
                          key=lambda x: abs(x[1] - self.n_classes))[0]
            member_dim = [d for d in dims if d not in [instance_dim, class_dim]][0]
            soft_preds = soft_preds.permute(instance_dim, member_dim, class_dim)
        
        return soft_preds
    
    def _get_k_mask(self, training: bool) -> torch.Tensor:
        """Get mask for K selection."""
        if training:
            k_sample = self._gumbel_softmax_sample(self.k_logits)
            mask = torch.zeros(self.k_max, device=self.weights.device)
            for k in range(self.k_min, self.k_max + 1):
                mask[:k] += k_sample[k - self.k_min]
            self._last_effective_k = torch.sum(k_sample * self.possible_k)
            return mask
        else:
            effective_k = self.k_min + torch.argmax(self.k_logits).item()
            self._last_effective_k = effective_k
            return (torch.arange(self.k_max) < effective_k).float()
    
    def forward(self, soft_preds_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through EDO.
        
        Args:
            soft_preds_list: List of soft predictions from ensemble members
            
        Returns:
            Tuple of (ensemble prediction, member weights, effective K)
        """
        soft_preds = self._normalize_predictions(soft_preds_list)
        
        # Shuffle if enabled
        if self.shuffle_ensembles and self.training:
            shuffle_idx = torch.randperm(soft_preds.size(1))
            soft_preds = soft_preds[:, shuffle_idx, :]
            current_indices = self.original_indices[shuffle_idx]
        else:
            current_indices = self.original_indices.clone()

        # Compute weights with mask
        raw_weights = F.softmax(self.weight_scale * self.weights, dim=0)
        mask = self._get_k_mask(self.training)
        weights = raw_weights * mask
        weights = weights / (weights.sum() + 1e-10)
        
        # Store best ensembles
        with torch.no_grad():
            topk_weights, topk_indices = torch.topk(weights, k=self.k_max)
            self.best_indices = current_indices[topk_indices]
            self.best_weights = topk_weights

        # Reshuffle back if needed
        if self.shuffle_ensembles and self.training:
            inverse_shuffle = torch.argsort(shuffle_idx)
            weights = weights[inverse_shuffle]

        ensemble_pred = torch.sum(weights.view(1, -1, 1) * soft_preds, dim=1)
        return ensemble_pred, weights, self._last_effective_k

    def get_top_ensembles_info(self) -> Dict[str, Any]:
        """Get information about the best ensembles."""
        effective_k = int(self._last_effective_k) if self._last_effective_k else self.k_min
        return {
            'weights': self.best_weights[:effective_k].cpu().numpy(),
            'indices': self.best_indices[:effective_k].cpu().numpy(),
            'effective_k': effective_k
        }


def compute_class_weights(y_hard: np.ndarray) -> torch.Tensor:
    """Compute inverse frequency weights for binary classification."""
    y_hard = np.array(y_hard)
    pos_count = np.sum(y_hard == 1)
    neg_count = np.sum(y_hard == 0)
    
    if pos_count == 0 or neg_count == 0:
        return torch.tensor([1.0, 1.0])
    
    pos_weight = neg_count / pos_count
    return torch.tensor([1.0, pos_weight], dtype=torch.float32)


def soft_f1_loss(y_pred: torch.Tensor, y_true: np.ndarray, epsilon: float = 1e-7) -> torch.Tensor:
    """Differentiable micro-F1 loss approximation."""
    y_true = torch.tensor(y_true).float()
    y_pred = torch.softmax(y_pred, dim=1)[:, 1]
    
    tp = (y_true * y_pred).sum()
    fp = ((1 - y_true) * y_pred).sum()
    fn = (y_true * (1 - y_pred)).sum()
    
    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)
    
    return 1 - f1


def compute_cross_entropy_loss(
    ensemble_preds: torch.Tensor,
    target_probs: torch.Tensor,
    class_weights: torch.Tensor,
    weights: torch.Tensor,
    variant: str = 'mean_ensemble',
    reduction: str = 'mean',
    eps: float = 1e-10
) -> torch.Tensor:
    """
    Cross-entropy with loss-term class weighting.
    
    Args:
        ensemble_preds: Member predictions [K, N, C]
        target_probs: Target probabilities [N, C]
        class_weights: Class weights [C,]
        weights: Member importance weights [K,]
        variant: Loss variant ('random_ensemble', 'mean_ensemble', 'all_ensembles')
        reduction: 'mean' or 'sum'
        eps: Numerical stability constant
    """
    k, n, c = ensemble_preds.shape
    assert torch.allclose(target_probs.sum(dim=-1), torch.ones(n, device=target_probs.device), atol=1e-3)

    # Apply class weights to targets
    weighted_targets = class_weights.view(1, c) * target_probs  # [N, C]

    if variant == 'random_ensemble':
        k_idx = torch.multinomial(weights, 1).item()
        preds = ensemble_preds[k_idx]
        ce = -torch.sum(weighted_targets * torch.log(preds + eps), dim=-1)

    elif variant == 'mean_ensemble':
        weighted_pred = torch.sum(weights.view(-1, 1, 1) * ensemble_preds, dim=0)
        ce = -torch.sum(weighted_targets * torch.log(weighted_pred + eps), dim=-1)

    elif variant == 'all_ensembles':
        log_preds = torch.log(ensemble_preds + eps)
        ce_per_member = -torch.einsum('nc,knc->kn', weighted_targets, log_preds)
        ce = torch.sum(weights.view(-1, 1) * ce_per_member, dim=0)

    else:
        raise ValueError(f"Unknown variant: {variant}")

    return torch.mean(ce) if reduction == 'mean' else torch.sum(ce)


def compute_diversity_loss(
    ensemble_preds: torch.Tensor,
    weights: torch.Tensor
) -> torch.Tensor:
    """
    Reliability-weighted pairwise Manhattan Distance (diversity).
    No class weights to preserve pure disagreement signal.
    """
    k, n, c = ensemble_preds.shape
    
    diff = ensemble_preds.unsqueeze(1) - ensemble_preds.unsqueeze(0)  # [K, K, N, C]
    abs_diff = torch.abs(diff)
    md_matrix = torch.mean(abs_diff, dim=(2, 3))  # [K, K]
    
    weighted_md = torch.sum(weights.view(-1, 1) * weights.view(1, -1) * md_matrix)
    return weighted_md


def compute_total_loss(
    ensemble_pred: torch.Tensor,
    member_soft_dev: List[torch.Tensor],
    y_hard_dev: np.ndarray,
    y_soft_dev: np.ndarray,
    weights: torch.Tensor,
    lambda_f1: float,
    lambda_ce: float,
    lambda_div: float,
    lambda_reg: float,
    class_weights: torch.Tensor,
    variant: str = 'mean_ensemble',
    diversity_loss_negative: bool = True
) -> torch.Tensor:
    """Multi-objective loss: F1 + CE + Diversity + Regularization."""
    
    f1_loss = soft_f1_loss(ensemble_pred, y_hard_dev)
    
    ce_loss = compute_cross_entropy_loss(
        ensemble_preds=torch.tensor(member_soft_dev, dtype=torch.float32),
        target_probs=torch.tensor(y_soft_dev, dtype=torch.float32),
        class_weights=class_weights,
        weights=weights,
        variant=variant
    )
    
    div_loss = compute_diversity_loss(
        ensemble_preds=torch.tensor(member_soft_dev, dtype=torch.float32),
        weights=weights
    )
    
    if diversity_loss_negative:
        div_loss = -div_loss  # Maximize diversity
    
    reg_loss = torch.norm(weights, p=2) ** 2

    return (lambda_f1 * f1_loss 
            + lambda_ce * ce_loss 
            + lambda_div * div_loss
            + lambda_reg * reg_loss)


def evaluate(
    model: EDO,
    member_soft_test: List[np.ndarray],
    y_hard_test: np.ndarray,
    y_soft_test: np.ndarray
) -> Dict[str, Any]:
    """Evaluate the ensemble model."""
    model.eval()
    
    with torch.no_grad():
        soft_preds = torch.tensor(np.array(member_soft_test)).float()
        ensemble_info = model.get_top_ensembles_info()
        
        effective_k = ensemble_info['effective_k']
        best_indices = ensemble_info['indices']
        best_weights = ensemble_info['weights']
        
        # Reshape predictions if needed
        if len(soft_preds.shape) == 2:
            n = len(y_hard_test)
            k = len(member_soft_test[0]) if hasattr(member_soft_test[0], '__len__') else 1
            c = soft_preds.shape[1]
            soft_preds = soft_preds.view(n, k, c)
        elif soft_preds.shape[0] != len(y_hard_test):
            for dim in range(len(soft_preds.shape)):
                if soft_preds.shape[dim] == len(y_hard_test):
                    dims = list(range(len(soft_preds.shape)))
                    dims[0], dims[dim] = dims[dim], dims[0]
                    soft_preds = soft_preds.permute(*dims)
                    break
        
        # Select best ensembles and compute weighted prediction
        selected_preds = soft_preds[:, best_indices[:effective_k], :]
        weights_tensor = torch.tensor(best_weights[:effective_k], dtype=torch.float32)
        weights_tensor = weights_tensor / weights_tensor.sum()
        
        ensemble_pred = torch.sum(
            weights_tensor.view(1, -1, 1) * selected_preds, 
            dim=1
        )
        
        y_pred = torch.argmax(ensemble_pred, dim=1)
        
        # Calculate metrics
        f1 = f1_score(y_true=y_hard_test, y_pred=y_pred.numpy(), average='micro')
        ce = cross_entropy(targets=y_soft_test, predictions=ensemble_pred.numpy())
        md = average_MD(targets=y_soft_test, predictions=ensemble_pred.numpy())
        
        return {
            'f1_micro': float(f1),
            'cross_entropy': float(ce),
            'average_MD': float(md),
            'n_ensembles': int(effective_k),
            'weights': best_weights[:effective_k].tolist(),
            'indices': best_indices[:effective_k].tolist()
        }


class ParetoOptimizer:
    """Utilities for Pareto optimization."""
    
    @staticmethod
    def compute_pareto_flags(
        rows: List[Dict[str, Any]],
        maximize_keys: Optional[List[str]] = None,
        minimize_keys: Optional[List[str]] = None
    ) -> List[bool]:
        """Compute Pareto-optimal flags for a list of dict rows."""
        if maximize_keys is None:
            maximize_keys = ['dev_f1_micro']
        if minimize_keys is None:
            minimize_keys = ['dev_cross_entropy', 'dev_average_MD']

        def dominates(a: Dict, b: Dict) -> bool:
            """Return True if a dominates b."""
            at_least_as_good = True
            strictly_better = False

            for k in maximize_keys:
                av = a.get(k, np.nan)
                bv = b.get(k, np.nan)
                if np.isnan(av) or np.isnan(bv):
                    return False
                if av < bv:
                    at_least_as_good = False
                if av > bv:
                    strictly_better = True

            for k in minimize_keys:
                av = a.get(k, np.nan)
                bv = b.get(k, np.nan)
                if np.isnan(av) or np.isnan(bv):
                    return False
                if av > bv:
                    at_least_as_good = False
                if av < bv:
                    strictly_better = True

            return at_least_as_good and strictly_better

        flags = []
        for i, a in enumerate(rows):
            dominated = False
            for j, b in enumerate(rows):
                if i != j and dominates(b, a):
                    dominated = True
                    break
            flags.append(not dominated)
        
        return flags

    @staticmethod
    def plot_tradeoff(
        df: pd.DataFrame,
        output_base: str,
        split: str = 'dev'
    ) -> str:
        """
        Save a 3D Pareto trade-off plot.
        
        Axes: CE (x, lower better), MD (y, lower better), F1 (z, higher better).
        """
        assert split in ['dev', 'test'], "split must be 'dev' or 'test'"
        
        ce_key = f'{split}_cross_entropy'
        md_key = f'{split}_average_MD'
        f1_key = f'{split}_f1_micro'

        if 'is_pareto_optimal' not in df.columns and split == 'dev':
            rows = df.to_dict(orient='records')
            flags = ParetoOptimizer.compute_pareto_flags(
                rows,
                maximize_keys=[f1_key],
                minimize_keys=[ce_key, md_key]
            )
            df = df.copy()
            df['is_pareto_optimal'] = flags

        pareto_df = df[df['is_pareto_optimal'] == True] if 'is_pareto_optimal' in df.columns else pd.DataFrame()

        fig = go.Figure()
        
        # All trials
        fig.add_trace(go.Scatter3d(
            x=df[ce_key], y=df[md_key], z=df[f1_key],
            mode='markers',
            marker=dict(size=4, color='lightgrey'),
            name='All trials'
        ))
        
        # Pareto-optimal trials
        if not pareto_df.empty and split == 'dev':
            fig.add_trace(go.Scatter3d(
                x=pareto_df[ce_key], y=pareto_df[md_key], z=pareto_df[f1_key],
                mode='markers',
                marker=dict(size=6, color='crimson', opacity=0.9),
                name='Pareto-optimal'
            ))
            
        fig.update_layout(
            scene=dict(
                xaxis_title=f'{split.upper()} CE (lower is better)',
                yaxis_title=f'{split.upper()} MD (lower is better)',
                zaxis_title=f'{split.upper()} F1 (higher is better)'
            ),
            title=f'Pareto Trade-off Surface ({split.upper()})'
        )
        
        os.makedirs(os.path.dirname(output_base), exist_ok=True)
        html_path = f'{output_base}_{split}_pareto_3d.html'
        fig.write_html(html_path)
        
        return html_path


class EDOptimizer:
    """Hyperparameter optimizer for EDO models."""
    
    def __init__(
        self,
        dataset: str,
        method: str,
        output_path: str = "reports/edo_optuna_reports/",
        target_metric: str = 'f1_micro',
        variant: str = 'mean_ensemble',
        diversity_loss_negative: bool = True,
        epochs: int = 20,
        device: Optional[str] = None,
        **model_kwargs
    ):
        self.dataset = dataset
        self.method = method
        self.output_path = output_path
        self.target_metric = target_metric
        self.variant = variant
        self.diversity_loss_negative = diversity_loss_negative
        self.epochs = epochs
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_kwargs = model_kwargs
        
        # Load data
        self._load_data()
        
        # Compute class weights
        self.class_weights = compute_class_weights(self.y_hard_dev)
        
    def _load_data(self) -> None:
        """Load all required datasets."""
        pred_path = f'predictions/{self.method}/'
        
        member_hard_dev, member_soft_dev = load_member_results(
            self.dataset, "dev", pred_path
        )
        member_hard_test, member_soft_test = load_member_results(
            self.dataset, "test", pred_path
        )
        _, y_hard_dev, y_soft_dev = get_data(self.dataset, "dev")
        _, y_hard_test, y_soft_test = get_data(self.dataset, "test")
        
        self.member_soft_dev = member_soft_dev
        self.member_soft_test = member_soft_test
        self.y_hard_dev = y_hard_dev
        self.y_soft_dev = y_soft_dev
        self.y_hard_test = y_hard_test
        self.y_soft_test = y_soft_test
        
    def _create_objective(self, search_mode: str = 'optuna', param_grid: Optional[Dict] = None):
        """Create Optuna objective function."""
        
        def objective(trial: optuna.Trial) -> float:
            # Sample hyperparameters
            if search_mode == 'grid':
                params = {
                    'lambda_f1': trial.suggest_categorical('lambda_f1', param_grid['lambda_f1']),
                    'lambda_ce': trial.suggest_categorical('lambda_ce', param_grid['lambda_ce']),
                    'lambda_div': trial.suggest_categorical('lambda_div', param_grid['lambda_div']),
                    'lambda_reg': trial.suggest_categorical('lambda_reg', param_grid['lambda_reg']),
                    'lr': trial.suggest_categorical('lr', param_grid['lr']),
                    'initial_temp': trial.suggest_categorical('initial_temp', param_grid['initial_temp']),
                    'decay_rate': trial.suggest_categorical('decay_rate', param_grid['decay_rate'])
                }
            else:
                params = {
                    'lambda_f1': trial.suggest_float('lambda_f1', 0, 1),
                    'lambda_ce': trial.suggest_float('lambda_ce', 0, 1),
                    'lambda_div': trial.suggest_float('lambda_div', 0, 1),
                    'lambda_reg': trial.suggest_float('lambda_reg', 1e-5, 1e-2, log=True),
                    'lr': trial.suggest_float('lr', 1e-5, 1e-3, log=True),
                    'initial_temp': trial.suggest_float('initial_temp', 0.1, 1.0),
                    'decay_rate': trial.suggest_float('decay_rate', 0.01, 0.2)
                }
            
            shuffle = True
            trial.set_user_attr('shuffle', shuffle)
            
            # Initialize model
            model = EDO(
                k_min=1,
                k_max=len(self.member_soft_test),
                n_classes=2,
                shuffle_ensembles=shuffle,
                **self.model_kwargs
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=float(params['lr']))
            
            # Training
            best_dev_metric = -np.inf if self.target_metric == 'f1_micro' else np.inf
            best_dev_metrics = None
            
            for epoch in range(self.epochs):
                model.train()
                optimizer.zero_grad()
                
                # Update temperature
                current_temp = max(0.1, params['initial_temp'] - epoch * params['decay_rate'])
                model.temperature.data = torch.tensor(current_temp)
                
                # Forward pass
                soft_dev_tensor = torch.tensor(self.member_soft_dev, dtype=torch.float32)
                ensemble_pred, weights, _ = model(soft_dev_tensor)
                
                # Compute loss
                loss = compute_total_loss(
                    ensemble_pred=ensemble_pred,
                    member_soft_dev=self.member_soft_dev,
                    y_hard_dev=self.y_hard_dev,
                    y_soft_dev=self.y_soft_dev,
                    weights=weights,
                    lambda_f1=params['lambda_f1'],
                    lambda_ce=params['lambda_ce'],
                    lambda_div=params['lambda_div'],
                    lambda_reg=params['lambda_reg'],
                    class_weights=self.class_weights,
                    variant=self.variant,
                    diversity_loss_negative=self.diversity_loss_negative
                )
                
                loss.backward()
                optimizer.step()
                
                # Evaluate
                model.eval()
                with torch.no_grad():
                    dev_metrics = evaluate(model, self.member_soft_dev, self.y_hard_dev, self.y_soft_dev)
                    current_metric = dev_metrics[self.target_metric]
                    
                    if ((self.target_metric == 'f1_micro' and current_metric > best_dev_metric) or
                        (self.target_metric != 'f1_micro' and current_metric < best_dev_metric)):
                        best_dev_metric = current_metric
                        best_dev_metrics = dev_metrics
            
            # Test evaluation
            model.eval()
            with torch.no_grad():
                test_metrics = evaluate(model, self.member_soft_test, self.y_hard_test, self.y_soft_test)
            
            # Store metrics
            for key, val in test_metrics.items():
                trial.set_user_attr(f"test_{key}", val)
            for key, val in best_dev_metrics.items():
                trial.set_user_attr(f"dev_{key}", val)
            
            return best_dev_metric
        
        return objective
    
    def _create_results_df(self, study: optuna.Study) -> pd.DataFrame:
        """Create results DataFrame from Optuna study."""
        results = []
        
        for trial in study.trials:
            row = {
                "dataset": self.dataset,
                "method": self.method,
                "dev_f1_micro": trial.user_attrs.get("dev_f1_micro", float('nan')),
                "dev_cross_entropy": trial.user_attrs.get("dev_cross_entropy", float('nan')),
                "dev_average_MD": trial.user_attrs.get("dev_average_MD", float('nan')),
                "test_f1_micro": trial.user_attrs.get("test_f1_micro", float('nan')),
                "test_cross_entropy": trial.user_attrs.get("test_cross_entropy", float('nan')),
                "test_average_MD": trial.user_attrs.get("test_average_MD", float('nan')),
                "n_ensembles": int(trial.user_attrs.get("test_n_ensembles", -1)),
                **{k: trial.params[k] for k in trial.params},
                "weights": json.dumps(trial.user_attrs.get("test_weights", [])),
                "indices": json.dumps(trial.user_attrs.get("test_indices", [])),
                "loss": float(trial.value) if trial.value is not None else float('nan')
            }
            results.append(row)
        
        # Add Pareto flags
        pareto_flags = ParetoOptimizer.compute_pareto_flags(
            results,
            maximize_keys=['dev_f1_micro'],
            minimize_keys=['dev_cross_entropy', 'dev_average_MD']
        )
        
        for row, flag in zip(results, pareto_flags):
            row['is_pareto_optimal'] = bool(flag)
        
        return pd.DataFrame(results)
    
    def _save_results(self, df: pd.DataFrame, study: optuna.Study, search_mode: str) -> str:
        """Save results and generate visualizations."""
        os.makedirs(self.output_path, exist_ok=True)
        
        div_loss_on = 'neg' if self.diversity_loss_negative else 'pos'
        
        # Save CSV
        out_file = os.path.join(
            self.output_path,
            f"edo_{self.dataset}_{self.method}_{self.variant}_{div_loss_on}_{search_mode}_results.csv"
        )
        df.to_csv(out_file, index=False, float_format='%.6f')
        
        # Save optimization history
        os.makedirs('figs/edo_pareto/', exist_ok=True)
        fig = optuna.visualization.plot_optimization_history(
            study, target_name=self.target_metric
        )
        
        fig_path_base = f'figs/edo_pareto/{self.dataset}_{self.method}_{self.variant}_{div_loss_on}'
        
        try:
            fig.write_image(f'{fig_path_base}_optimisation_history.png')
        except Exception:
            fig.write_html(f'{fig_path_base}_optimisation_history.html')
        
        # Generate Pareto plot
        ParetoOptimizer.plot_tradeoff(
            df=df,
            output_base=fig_path_base,
            split='dev'
        )
        
        print(f"\nOptimisation complete. Results saved to {out_file}")
        print(f"Best DEV {self.target_metric}: {study.best_value:.4f}")
        print(f"Pareto-optimal DEV configurations: {int(df['is_pareto_optimal'].sum())}")
        
        return out_file
    
    def optimize(
        self,
        n_trials: Optional[int] = None,
        search_mode: str = 'optuna',
        param_grid: Optional[Dict] = None,
        sampler: Optional[optuna.samplers.BaseSampler] = None
    ) -> pd.DataFrame:
        """
        Run hyperparameter optimization.
        
        Args:
            n_trials: Number of trials (None for grid search)
            search_mode: 'optuna' or 'grid'
            param_grid: Parameter grid for grid search
            sampler: Custom Optuna sampler
            
        Returns:
            DataFrame with results
        """
        print(f"Starting EDO {search_mode.upper()} optimisation for {self.dataset}...")
        
        direction = 'maximize' if self.target_metric == 'f1_micro' else 'minimize'
        
        if search_mode == 'grid':
            if param_grid is None:
                param_grid = {
                    'lambda_f1': [0, 1],
                    'lambda_ce': [0, 1],
                    'lambda_div': [0, 1],
                    'lambda_reg': [1e-4],
                    'lr': [1e-3],
                    'initial_temp': [0.5],
                    'decay_rate': [0.05]
                }
            study = optuna.create_study(
                direction=direction,
                sampler=GridSampler(param_grid)
            )
        else:
            if sampler is None:
                sampler = NSGAIISampler()  # Better for multi-objective
            study = optuna.create_study(
                direction=direction,
                study_name=f"{search_mode}_{self.dataset}_{self.method}",
                sampler=sampler
            )
        
        objective = self._create_objective(search_mode, param_grid)
        study.optimize(objective, n_trials=n_trials if search_mode != 'grid' else None)
        
        df = self._create_results_df(study)
        self._save_results(df, study, search_mode)
        
        return df
    
    def grid_search(self, param_grid: Optional[Dict] = None) -> pd.DataFrame:
        """Run grid search."""
        return self.optimize(
            n_trials=None,
            search_mode='grid',
            param_grid=param_grid
        )


def main():
    """Main execution function."""
    target_metric = 'cross_entropy'
    epochs = 10
    
    datasets = ['ArMIS', 'ConvAbuse', 'MD-Agreement', 'HS-Brexit']
    methods = ['BERT-final2', 'BERT-annotator']
    variants = ['random_ensemble', 'mean_ensemble', 'all_ensembles']
    
    for dataset in datasets:
        for method in methods:
            for variant in variants:
                for diversity_loss_negative in [True, False]:
                    print(f"\n{'='*60}")
                    print(f"Dataset: {dataset}, Method: {method}, "
                          f"Variant: {variant}, Diversity Negative: {diversity_loss_negative}")
                    print(f"{'='*60}\n")
                    
                    optimizer = EDOptimizer(
                        dataset=dataset,
                        method=method,
                        variant=variant,
                        epochs=epochs,
                        diversity_loss_negative=diversity_loss_negative,
                        target_metric=target_metric
                    )
                    
                    # Run grid search
                    optimizer.grid_search()
                    
                    # Run Optuna optimization
                    df = optimizer.optimize(n_trials=50)
                    
                    # Generate test Pareto plot
                    ParetoOptimizer.plot_tradeoff(
                        df=df,
                        output_base=f'figs/edo_pareto/{dataset}_{method}_{variant}_{"neg" if diversity_loss_negative else "pos"}_test',
                        split='test'
                    )


if __name__ == '__main__':
    main()