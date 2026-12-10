from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_sum, scatter_mean, scatter_add
from tqdm.auto import tqdm
import math
import json
import os
from datetime import datetime
from models.common import compose_context, ShiftedSoftplus
from models.egnn import EGNN
from models.uni_transformer import UniTransformerO2TwoUpdateGeneral


def get_refine_net(refine_net_type, config):
    if refine_net_type == 'uni_o2':
        refine_net = UniTransformerO2TwoUpdateGeneral(
            num_blocks=config.num_blocks,
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            n_heads=config.n_heads,
            k=config.knn,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=config.num_r_gaussian,
            num_node_types=config.num_node_types,
            act_fn=config.act_fn,
            norm=config.norm,
            cutoff_mode=config.cutoff_mode,
            ew_net_type=config.ew_net_type,
            num_x2h=config.num_x2h,
            num_h2x=config.num_h2x,
            r_max=config.r_max,
            x2h_out_fc=config.x2h_out_fc,
            sync_twoup=config.sync_twoup
        )
    elif refine_net_type == 'egnn':
        refine_net = EGNN(
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=1,
            k=config.knn,
            cutoff_mode=config.cutoff_mode
        )
    else:
        raise ValueError(refine_net_type)
    return refine_net


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
                np.linspace(
                    beta_start ** 0.5,
                    beta_end ** 0.5,
                    num_diffusion_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1])

    alphas = np.clip(alphas, a_min=0.001, a_max=1.)

    # Use sqrt of this, so the alpha in our paper is the alpha_sqrt from the
    # Gaussian diffusion in Ho et al.
    alphas = np.sqrt(alphas)
    return alphas


def get_distance(pos, edge_index):
    return (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)


def to_torch_const(x):
    x = torch.from_numpy(x).float()
    x = nn.Parameter(x, requires_grad=False)
    return x


def center_pos(protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein'):
    if mode == 'none':
        offset = 0.
        pass
    elif mode == 'protein':
        offset = scatter_mean(protein_pos, batch_protein, dim=0)
        protein_pos = protein_pos - offset[batch_protein]
        ligand_pos = ligand_pos - offset[batch_ligand]
    else:
        raise NotImplementedError
    return protein_pos, ligand_pos, offset


# %% categorical diffusion related
def index_to_log_onehot(x, num_classes):
    assert x.max().item() < num_classes, f'Error: {x.max().item()} >= {num_classes}'
    x_onehot = F.one_hot(x, num_classes)
    # permute_order = (0, -1) + tuple(range(1, len(x.size())))
    # x_onehot = x_onehot.permute(permute_order)
    log_x = torch.log(x_onehot.float().clamp(min=1e-30))
    return log_x


def log_onehot_to_index(log_x):
    return log_x.argmax(1)


def categorical_kl(log_prob1, log_prob2):
    kl = (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=1)
    return kl


def log_categorical(log_x_start, log_prob):
    return (log_x_start.exp() * log_prob).sum(dim=1)


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    KL divergence between normal distributions parameterized by mean and log-variance.
    """
    kl = 0.5 * (-1.0 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * torch.exp(-logvar2))
    return kl.sum(-1)


def log_normal(values, means, log_scales):
    var = torch.exp(log_scales * 2)
    log_prob = -((values - means) ** 2) / (2 * var) - log_scales - np.log(np.sqrt(2 * np.pi))
    return log_prob.sum(-1)


def log_sample_categorical(logits):
    uniform = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    # sample_onehot = F.one_hot(sample, self.num_classes)
    # log_sample = index_to_log_onehot(sample, self.num_classes)
    return sample_index


def log_1_min_a(a):
    return np.log(1 - np.exp(a) + 1e-40)


def log_add_exp(a, b):
    maximum = torch.max(a, b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))


# %%


# Time embedding
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# Model
class ScorePosNet3D(nn.Module):

    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim):
        super().__init__()
        self.config = config

        # variance schedule
        self.model_mean_type = config.model_mean_type  # ['noise', 'C0']
        self.loss_v_weight = config.loss_v_weight
        # self.v_mode = config.v_mode
        # assert self.v_mode == 'categorical'
        # self.v_net_type = getattr(config, 'v_net_type', 'mlp')
        # self.bond_loss = getattr(config, 'bond_loss', False)
        # self.bond_net_type = getattr(config, 'bond_net_type', 'pre_att')
        # self.loss_bond_weight = getattr(config, 'loss_bond_weight', 0.)
        # self.loss_non_bond_weight = getattr(config, 'loss_non_bond_weight', 0.)

        self.sample_time_method = config.sample_time_method  # ['importance', 'symmetric']
        # self.loss_pos_type = config.loss_pos_type  # ['mse', 'kl']
        # print(f'Loss pos mode {self.loss_pos_type} applied!')
        # print(f'Loss bond net type: {self.bond_net_type} '
        #       f'bond weight: {self.loss_bond_weight} non bond weight: {self.loss_non_bond_weight}')

        if config.beta_schedule == 'cosine':
            alphas = cosine_beta_schedule(config.num_diffusion_timesteps, config.pos_beta_s) ** 2
            # print('cosine pos alpha schedule applied!')
            betas = 1. - alphas
        else:
            betas = get_beta_schedule(
                beta_schedule=config.beta_schedule,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                num_diffusion_timesteps=config.num_diffusion_timesteps,
            )
            alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.betas = to_torch_const(betas)
        self.num_timesteps = self.betas.size(0)
        self.alphas_cumprod = to_torch_const(alphas_cumprod)
        self.alphas_cumprod_prev = to_torch_const(alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = to_torch_const(np.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = to_torch_const(np.sqrt(1. - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.posterior_mean_c0_coef = to_torch_const(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.posterior_mean_ct_coef = to_torch_const(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_var = to_torch_const(posterior_variance)
        self.posterior_logvar = to_torch_const(np.log(np.append(self.posterior_var[1], self.posterior_var[1:])))

        # atom type diffusion schedule in log space
        if config.v_beta_schedule == 'cosine':
            alphas_v = cosine_beta_schedule(self.num_timesteps, config.v_beta_s)
            # print('cosine v alpha schedule applied!')
        else:
            raise NotImplementedError
        log_alphas_v = np.log(alphas_v)
        log_alphas_cumprod_v = np.cumsum(log_alphas_v)
        self.log_alphas_v = to_torch_const(log_alphas_v)
        self.log_one_minus_alphas_v = to_torch_const(log_1_min_a(log_alphas_v))
        self.log_alphas_cumprod_v = to_torch_const(log_alphas_cumprod_v)
        self.log_one_minus_alphas_cumprod_v = to_torch_const(log_1_min_a(log_alphas_cumprod_v))

        self.register_buffer('Lt_history', torch.zeros(self.num_timesteps))
        self.register_buffer('Lt_count', torch.zeros(self.num_timesteps))

        # model definition
        self.hidden_dim = config.hidden_dim
        self.num_classes = ligand_atom_feature_dim
        if self.config.node_indicator:
            emb_dim = self.hidden_dim - 1
        else:
            emb_dim = self.hidden_dim

        # atom embedding
        self.protein_atom_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        # center pos
        self.center_pos_mode = config.center_pos_mode  # ['none', 'protein']

        # time embedding
        self.time_emb_dim = config.time_emb_dim
        self.time_emb_mode = config.time_emb_mode  # ['simple', 'sin']
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + 1, emb_dim)
            elif self.time_emb_mode == 'sin':
                self.time_emb = nn.Sequential(
                    SinusoidalPosEmb(self.time_emb_dim),
                    nn.Linear(self.time_emb_dim, self.time_emb_dim * 4),
                    nn.GELU(),
                    nn.Linear(self.time_emb_dim * 4, self.time_emb_dim)
                )
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + self.time_emb_dim, emb_dim)
            else:
                raise NotImplementedError
        else:
            self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim, emb_dim)

        self.refine_net_type = config.model_type
        self.refine_net = get_refine_net(self.refine_net_type, config)
        self.v_inference = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(self.hidden_dim, ligand_atom_feature_dim),
        )

    def forward(self, protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v, batch_ligand,
                time_step=None, return_all=False, fix_x=False, return_attention=False):

        batch_size = batch_protein.max().item() + 1
        init_ligand_v = F.one_hot(init_ligand_v, self.num_classes).float()
        # compose_context performs a stable sort by batch index. To make downstream
        # code robust to any batch_ligand ordering (e.g., interleaved batches),
        # we will "unsort" ligand outputs back to the ORIGINAL ligand input order
        # before returning preds.
        ligand_sort_indices = torch.sort(batch_ligand, stable=True).indices
        inverse_ligand_sort_indices = torch.argsort(ligand_sort_indices)
        # time embedding
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                input_ligand_feat = torch.cat([
                    init_ligand_v,
                    (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
                ], -1)
            elif self.time_emb_mode == 'sin':
                time_feat = self.time_emb(time_step)
                input_ligand_feat = torch.cat([init_ligand_v, time_feat], -1)
            else:
                raise NotImplementedError
        else:
            input_ligand_feat = init_ligand_v

        h_protein = self.protein_atom_emb(protein_v)
        init_ligand_h = self.ligand_atom_emb(input_ligand_feat)

        if self.config.node_indicator:
            h_protein = torch.cat([h_protein, torch.zeros(len(h_protein), 1).to(h_protein)], -1)
            init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(h_protein)], -1)

        h_all, pos_all, batch_all, mask_ligand = compose_context(
            h_protein=h_protein,
            h_ligand=init_ligand_h,
            pos_protein=protein_pos,
            pos_ligand=init_ligand_pos,
            batch_protein=batch_protein,
            batch_ligand=batch_ligand,
        )

        outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all, return_all=return_all, fix_x=fix_x, return_attention=return_attention)
        final_pos, final_h = outputs['x'], outputs['h']
        # NOTE: final_pos[mask_ligand] / final_h[mask_ligand] are in SORTED ligand order
        # induced by compose_context. Convert them back to ORIGINAL ligand order.
        final_ligand_pos_sorted = final_pos[mask_ligand]
        final_ligand_h_sorted = final_h[mask_ligand]
        final_ligand_pos = final_ligand_pos_sorted[inverse_ligand_sort_indices]
        final_ligand_h = final_ligand_h_sorted[inverse_ligand_sort_indices]
        final_ligand_v = self.v_inference(final_ligand_h)

        preds = {
            'pred_ligand_pos': final_ligand_pos,
            'pred_ligand_v': final_ligand_v,
            'final_h': final_h,
            'final_ligand_h': final_ligand_h,
            'mask_ligand': mask_ligand
        }
        if return_all:
            final_all_pos, final_all_h = outputs['all_x'], outputs['all_h']
            # Return per-layer ligand predictions in ORIGINAL ligand order as well.
            final_all_ligand_pos = [pos[mask_ligand][inverse_ligand_sort_indices] for pos in final_all_pos]
            final_all_ligand_v = [self.v_inference(h[mask_ligand][inverse_ligand_sort_indices]) for h in final_all_h]
            preds.update({
                'layer_pred_ligand_pos': final_all_ligand_pos,
                'layer_pred_ligand_v': final_all_ligand_v
            })
        if return_attention:
            preds['attention_info'] = outputs.get('attention_info')
        return preds

    # atom type diffusion process
    def q_v_pred_one_timestep(self, log_vt_1, t, batch):
        # q(vt | vt-1)
        log_alpha_t = extract(self.log_alphas_v, t, batch)
        log_1_min_alpha_t = extract(self.log_one_minus_alphas_v, t, batch)

        # alpha_t * vt + (1 - alpha_t) 1 / K
        log_probs = log_add_exp(
            log_vt_1 + log_alpha_t,
            log_1_min_alpha_t - np.log(self.num_classes)
        )
        return log_probs

    def q_v_pred(self, log_v0, t, batch):
        # compute q(vt | v0)
        log_cumprod_alpha_t = extract(self.log_alphas_cumprod_v, t, batch)
        log_1_min_cumprod_alpha = extract(self.log_one_minus_alphas_cumprod_v, t, batch)

        log_probs = log_add_exp(
            log_v0 + log_cumprod_alpha_t,
            log_1_min_cumprod_alpha - np.log(self.num_classes)
        )
        return log_probs

    def q_v_sample(self, log_v0, t, batch):
        log_qvt_v0 = self.q_v_pred(log_v0, t, batch)
        sample_index = log_sample_categorical(log_qvt_v0)
        log_sample = index_to_log_onehot(sample_index, self.num_classes)
        return sample_index, log_sample

    # atom type generative process
    def q_v_posterior(self, log_v0, log_vt, t, batch):
        # q(vt-1 | vt, v0) = q(vt | vt-1, x0) * q(vt-1 | x0) / q(vt | x0)
        t_minus_1 = t - 1
        # Remove negative values, will not be used anyway for final decoder
        t_minus_1 = torch.where(t_minus_1 < 0, torch.zeros_like(t_minus_1), t_minus_1)
        log_qvt1_v0 = self.q_v_pred(log_v0, t_minus_1, batch)
        unnormed_logprobs = log_qvt1_v0 + self.q_v_pred_one_timestep(log_vt, t, batch)
        log_vt1_given_vt_v0 = unnormed_logprobs - torch.logsumexp(unnormed_logprobs, dim=-1, keepdim=True)
        return log_vt1_given_vt_v0

    def kl_v_prior(self, log_x_start, batch):
        num_graphs = batch.max().item() + 1
        log_qxT_prob = self.q_v_pred(log_x_start, t=[self.num_timesteps - 1] * num_graphs, batch=batch)
        log_half_prob = -torch.log(self.num_classes * torch.ones_like(log_qxT_prob))
        kl_prior = categorical_kl(log_qxT_prob, log_half_prob)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior

    def _predict_x0_from_eps(self, xt, eps, t, batch):
        pos0_from_e = extract(self.sqrt_recip_alphas_cumprod, t, batch) * xt - \
                      extract(self.sqrt_recipm1_alphas_cumprod, t, batch) * eps
        return pos0_from_e

    def q_pos_posterior(self, x0, xt, t, batch):
        # Compute the mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0)
        pos_model_mean = extract(self.posterior_mean_c0_coef, t, batch) * x0 + \
                         extract(self.posterior_mean_ct_coef, t, batch) * xt
        return pos_model_mean

    def kl_pos_prior(self, pos0, batch):
        num_graphs = batch.max().item() + 1
        a_pos = extract(self.alphas_cumprod, [self.num_timesteps - 1] * num_graphs, batch)  # (num_ligand_atoms, 1)
        pos_model_mean = a_pos.sqrt() * pos0
        pos_log_variance = torch.log((1.0 - a_pos).sqrt())
        kl_prior = normal_kl(torch.zeros_like(pos_model_mean), torch.zeros_like(pos_log_variance),
                             pos_model_mean, pos_log_variance)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior

    def sample_time(self, num_graphs, device, method):
        if method == 'importance':
            if not (self.Lt_count > 10).all():
                return self.sample_time(num_graphs, device, method='symmetric')

            Lt_sqrt = torch.sqrt(self.Lt_history + 1e-10) + 0.0001
            Lt_sqrt[0] = Lt_sqrt[1]  # Overwrite decoder term with L1.
            pt_all = Lt_sqrt / Lt_sqrt.sum()

            time_step = torch.multinomial(pt_all, num_samples=num_graphs, replacement=True)
            pt = pt_all.gather(dim=0, index=time_step)
            return time_step, pt

        elif method == 'symmetric':
            time_step = torch.randint(
                0, self.num_timesteps, size=(num_graphs // 2 + 1,), device=device)
            time_step = torch.cat(
                [time_step, self.num_timesteps - time_step - 1], dim=0)[:num_graphs]
            pt = torch.ones_like(time_step).float() / self.num_timesteps
            return time_step, pt

        else:
            raise ValueError

    def compute_pos_Lt(self, pos_model_mean, x0, xt, t, batch):
        # fixed pos variance
        pos_log_variance = extract(self.posterior_logvar, t, batch)
        pos_true_mean = self.q_pos_posterior(x0=x0, xt=xt, t=t, batch=batch)
        kl_pos = normal_kl(pos_true_mean, pos_log_variance, pos_model_mean, pos_log_variance)
        kl_pos = kl_pos / np.log(2.)

        decoder_nll_pos = -log_normal(x0, means=pos_model_mean, log_scales=0.5 * pos_log_variance)
        assert kl_pos.shape == decoder_nll_pos.shape
        mask = (t == 0).float()[batch]
        loss_pos = scatter_mean(mask * decoder_nll_pos + (1. - mask) * kl_pos, batch, dim=0)
        return loss_pos

    def compute_v_Lt(self, log_v_model_prob, log_v0, log_v_true_prob, t, batch):
        kl_v = categorical_kl(log_v_true_prob, log_v_model_prob)  # [num_atoms, ]
        decoder_nll_v = -log_categorical(log_v0, log_v_model_prob)  # L0
        assert kl_v.shape == decoder_nll_v.shape
        mask = (t == 0).float()[batch]
        loss_v = scatter_mean(mask * decoder_nll_v + (1. - mask) * kl_v, batch, dim=0)
        return loss_v

    def get_diffusion_loss(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step=None
    ):
        num_graphs = batch_protein.max().item() + 1
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode=self.center_pos_mode)

        # 1. sample noise levels
        if time_step is None:
            time_step, pt = self.sample_time(num_graphs, protein_pos.device, self.sample_time_method)
        else:
            pt = torch.ones_like(time_step).float() / self.num_timesteps
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )

        # 2. perturb pos and v
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        # 3. forward-pass NN, feed perturbed pos and v, output noise
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        pred_pos_noise = pred_ligand_pos - ligand_pos_perturbed
        # atom position
        if self.model_mean_type == 'noise':
            pos0_from_e = self._predict_x0_from_eps(
                xt=ligand_pos_perturbed, eps=pred_pos_noise, t=time_step, batch=batch_ligand)
            pos_model_mean = self.q_pos_posterior(
                x0=pos0_from_e, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        elif self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom pos loss
        if self.model_mean_type == 'C0':
            target, pred = ligand_pos, pred_ligand_pos
        elif self.model_mean_type == 'noise':
            target, pred = pos_noise, pred_pos_noise
        else:
            raise ValueError
        loss_pos = scatter_mean(((pred - target) ** 2).sum(-1), batch_ligand, dim=0)
        loss_pos = torch.mean(loss_pos)

        # atom type loss
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        loss_v = torch.mean(kl_v)
        loss = loss_pos + loss_v * self.loss_v_weight

        return {
            'loss_pos': loss_pos,
            'loss_v': loss_v,
            'loss': loss,
            'x0': ligand_pos,
            'pred_ligand_pos': pred_ligand_pos,
            'pred_ligand_v': pred_ligand_v,
            'pred_pos_noise': pred_pos_noise,
            'ligand_v_recon': F.softmax(pred_ligand_v, dim=-1)
        }

    @torch.no_grad()
    def likelihood_estimation(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step
    ):
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein')
        assert (time_step == self.num_timesteps).all() or (time_step < self.num_timesteps).all()
        if (time_step == self.num_timesteps).all():
            kl_pos_prior = self.kl_pos_prior(ligand_pos, batch_ligand)
            log_ligand_v0 = index_to_log_onehot(batch_ligand, self.num_classes)
            kl_v_prior = self.kl_v_prior(log_ligand_v0, batch_ligand)
            return kl_pos_prior, kl_v_prior

        # perturb pos and v
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        if self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom type
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)

        # t = [T-1, ... , 0]
        kl_pos = self.compute_pos_Lt(pos_model_mean=pos_model_mean, x0=ligand_pos,
                                     xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        return kl_pos, kl_v

    @torch.no_grad()
    def fetch_embedding(self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand):
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos,
            init_ligand_v=ligand_v,
            batch_ligand=batch_ligand,
            fix_x=True
        )
        return preds

    @torch.no_grad()
    def sample_diffusion(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=None, center_pos_mode=None, pos_only=False):

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1

        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        # time sequence
        time_seq = list[int](reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos.device)
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
            # Compute posterior mean and variance
            if self.model_mean_type == 'noise':
                pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                pos0_from_e = preds['pred_ligand_pos']
                v0_from_e = preds['pred_ligand_v']
            else:
                raise ValueError

            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand)
            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                ligand_pos)
            ligand_pos = ligand_pos_next

            if not pos_only:
                log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
                log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
                vt_pred_traj.append(log_model_prob.clone().cpu())
                ligand_v = ligand_v_next

            ori_ligand_pos = ligand_pos + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_v.clone().cpu())

        ligand_pos = ligand_pos + offset[batch_ligand]
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj
        }


    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline(self,  protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0, use_gumbel=True,
                         # Phase 03.4 Plan 03.4-01 D-03: schedule plumbing into basic pipeline.
                         # Default 'uniform' / 1.0 / 'ddim' preserves bit-reproducibility for any
                         # caller that does not pass these kwargs (Phase 1 D-07 default-preservation
                         # pattern; Phase 03.1 EDIT C.4 + Phase 03.2 D-26 items 5-6 precedent).
                         schedule='uniform', beta=1.0, solver='ddim'):
        # Phase 03.4 D-03 method-entry shim: logsnr -> coupling_aware beta=0.0
        # (Phase 1 Plan 01-03 precedent; mirrors threshold-mode method shim).
        if schedule == 'logsnr':
            schedule = 'coupling_aware'
            beta = 0.0
        if solver != 'ddim':
            raise ValueError(
                f"Basic pipeline supports solver='ddim' only (got {solver!r})"
            )

        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        
        
        # Phase 03.4 Plan 03.4-01 D-03: delegate to ported helper (mirrors threshold
        # method's call). Replaces the previous inline fixed-stride uniform-only
        # construction. The helper supports {'uniform', 'coupling_aware'};
        # 'logsnr' is dispatched as 'coupling_aware' beta=0.0 by the method-entry
        # shim above. The 'uniform' branch is bit-identical to the previous
        # inline block at the same num_steps (Phase 03.1 EDIT C.4 + Phase 03.2
        # D-26 item 5 precedent).
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))
        timesteps = self._build_sampling_timesteps(num_steps, schedule=schedule, beta=beta).to(
            self.alphas_cumprod.device).long()
        num_steps = int(timesteps.numel())

        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        tau_prev = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        transition_probability = tau_prev - tau
        
        
        indices = torch.multinomial(transition_probability, num_samples=init_ligand_v.shape[0], replacement=True)
        update_indexs = timesteps[indices]
        
        # Problem 4 fix: Track transitioned atoms and their values
        # transitioned_v stores the finalized atom type for atoms that have already transitioned
        transitioned_v = torch.zeros_like(ligand_v)  # Stores confirmed values for transitioned atoms
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)  # Mask for transitioned atoms
        
        
        for step_idx, t in enumerate(tqdm(timesteps, desc='sampling', total=len(timesteps))):
            t_scalar = int(t.item())
            # Phase 03.4 D-03: schedule-agnostic prev timestep (Phase 03.1 EDIT C.4 +
            # Phase 03.2 D-26 item 6 precedent). The previous max(t_scalar - stride, 0)
            # form was uniform-stride-specific and silently broke coupling_aware /
            # logsnr schedules in the position update.
            if step_idx + 1 < len(timesteps):
                prev_t_scalar = int(timesteps[step_idx + 1].item())
            else:
                prev_t_scalar = 0

            t = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            
            # Problem 4 fix: Use transitioned values for transitioned atoms, noisy ligand_v for others
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
                
            pos0_from_e, pos = self.ddim_step(
                model_output=preds,
                time_step=t,
                prev_timestep=prev_timestep,
                batch_ligand=batch_ligand,
                ligand_pos=ligand_pos,
                eta=eta,
            )
                
            v0_from_e, v, transitioned_v, has_transitioned = self.dndm_step(
                model_output=preds,
                time_step=t,
                num_steps=num_steps,
                batch_ligand=batch_ligand,
                ligand_v=ligand_v,
                prev_timestep=prev_timestep,
                update_indexs=update_indexs, 
                transitioned_v=transitioned_v, 
                has_transitioned=has_transitioned,
                use_gumbel=use_gumbel
            )

            # Finalization at t=0: still do one inference, but directly output x0 (and v0 estimate).
            # This avoids the degenerate "t=0 -> prev_t=0" DDIM update producing a no-op state.
            if t_scalar == 0:
                ligand_pos = pos0_from_e
                ligand_v = v0_from_e
            else:
                ligand_pos = pos
                ligand_v = v
            # Save original coordinates (add back offset)
            pos_traj.append((ligand_pos + offset[batch_ligand]).clone().cpu())
            v_traj.append(ligand_v.clone().cpu())
            
            # Save original coordinates (add back offset)
            pos_0_traj.append((pos0_from_e + offset[batch_ligand]).clone().cpu())
            v_0_traj.append(v0_from_e.clone().cpu())

            if t_scalar == 0:
                break
    
        ligand_pos = ligand_pos + offset[batch_ligand]
        
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'pos_0_traj': pos_0_traj,
            'v_0_traj': v_0_traj,
            'update_indexs': update_indexs,
            }
    
    def dndm_step(self, model_output, time_step, num_steps, batch_ligand, ligand_v, 
                  prev_timestep, update_indexs=None, transitioned_v=None, has_transitioned=None, use_gumbel=True):
        """
        DNDM step for discrete atom type diffusion with predetermined transition times.
        
        Args:
            model_output: Model predictions
            time_step: Current timestep (graph-level)
            prev_timestep: Previous timestep according to the sampling schedule (graph-level, must be provided)
            num_steps: Total sampling steps
            batch_ligand: Batch index for ligand atoms
            ligand_v: Current ligand atom types (noisy state for non-transitioned atoms)
            update_indexs: Predetermined transition timestep for each atom
            transitioned_v: Finalized atom types for already-transitioned atoms
            has_transitioned: Boolean mask indicating which atoms have already transitioned
        
        Returns:
            v_0_pred: Current estimate of x_0 (clean atom types)
            v_updated: Updated atom types for next step
            transitioned_v: Updated transitioned values
            has_transitioned: Updated transition mask
        """
        # NOTE: prev_timestep is required and should be aligned with the sampling schedule
        # (e.g., prev_timestep == timesteps[i + 1] in the outer sampling loop).
        time_step_expanded = time_step[batch_ligand]
        
        if self.model_mean_type == 'noise':
            v0_from_e = model_output['pred_ligand_v']
        elif self.model_mean_type == 'C0':
            v0_from_e = model_output['pred_ligand_v']
        else:
            raise ValueError
        
        # Get model's prediction of v_0 using Gumbel sampling
        if use_gumbel:
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
            v_0_pred = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
        else:
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            v_0_pred = log_ligand_v_recon.argmax(dim=-1)
        
        # Problem 3 fix: Correctly handle transitioned and non-transitioned atoms
        # Determine which atoms should transition at current timestep
        should_transition_now = (update_indexs == time_step_expanded)
        
        # Update transitioned_v: atoms transitioning now get their v_0_pred value
        transitioned_v_new = transitioned_v.clone()
        transitioned_v_new[should_transition_now] = v_0_pred[should_transition_now]
        
        # Update has_transitioned mask
        has_transitioned_new = has_transitioned | should_transition_now
        
        # v_updated: the state for next step
        # - Atoms that have transitioned (including now): use their finalized value
        # - Atoms that haven't transitioned: keep their noisy state
        v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
        
        # v_0_estimate: current best estimate of x_0
        # - For already transitioned atoms: use their finalized value
        # - For not-yet-transitioned atoms: use current model prediction
        v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred)
        
        return v_0_estimate, v_updated, transitioned_v_new, has_transitioned_new
            
    def ddim_step(self, model_output, time_step, prev_timestep, batch_ligand,
                  ligand_pos, eta=1.0, return_diagnostics=False):
        # prev_timestep is required and must follow the same discrete schedule as time_step.
        time_step = torch.clamp(time_step, 0, self.num_timesteps - 1)
        prev_timestep = torch.clamp(prev_timestep, 0, self.num_timesteps - 1)
        prev_timestep = prev_timestep[batch_ligand]
        time_step = time_step[batch_ligand]
        
        alpha_prod_t = self.alphas_cumprod.index_select(0, time_step)
        alpha_prod_t_prev = self.alphas_cumprod.index_select(0, prev_timestep)
        
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        
        # Compute posterior mean and variance
        if self.model_mean_type == 'noise':
            pred_pos_noise = model_output['pred_ligand_pos'] - ligand_pos
            pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=time_step, batch=batch_ligand)
        elif self.model_mean_type == 'C0':
            pos0_from_e = model_output['pred_ligand_pos']
        else:
            raise ValueError
        
        # σ_t = sqrt((1 − α_t−1)/(1 − α_t)) * sqrt(1 − α_t/α_t−1)
        variance = (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
        std_dev_t = eta * variance ** (0.5)
        
        pred_epsilon = (ligand_pos - alpha_prod_t.unsqueeze(-1) ** (0.5) * pos0_from_e) / beta_prod_t.unsqueeze(-1) ** (0.5)
        
        pred_sample_direction = (1 - alpha_prod_t_prev.unsqueeze(-1) - std_dev_t.unsqueeze(-1)**2) ** (0.5) * pred_epsilon
        
        prev_sample_mean = alpha_prod_t_prev.unsqueeze(-1) ** (0.5) * pos0_from_e + pred_sample_direction
        
        noise = torch.randn_like(ligand_pos)
        prev_sample_pos = prev_sample_mean + std_dev_t.unsqueeze(-1) * noise
        
        if return_diagnostics:
            return pos0_from_e, prev_sample_pos, prev_sample_mean, std_dev_t
        return pos0_from_e, prev_sample_pos

    def _dpm_solver_pp_step(self, pos0_from_e, prev_pos0_from_e,
                            time_step, prev_timestep, prev_prev_timestep,
                            batch_ligand, ligand_pos):
        """DPM-Solver++ 2nd-order multistep position update (data prediction mode).

        Implements Algorithm 2 from Lu et al. (https://arxiv.org/abs/2211.01095)
        adapted to this codebase's conventions where self.alphas_cumprod[t] is
        alpha_bar_t (cumulative product of 1-beta).

        First step (prev_pos0_from_e is None): 1st-order fallback, equivalent
        to deterministic DDIM (eta=0).
        Subsequent steps: 2nd-order correction using cached previous x_0 prediction.

        Sign convention (critical):
          - time_step: current higher-noise timestep (lower lambda)
          - prev_timestep: target lower-noise timestep (higher lambda)
          - h = lambda_target - lambda_current > 0

        Purely deterministic: no noise injection (ODE solver, not SDE solver).

        Args:
            pos0_from_e: Current x_0 prediction from model [num_atoms, 3]
            prev_pos0_from_e: Previous step's x_0 prediction (None for 1st step)
            time_step: Current timestep per graph [num_graphs]
            prev_timestep: Target timestep per graph [num_graphs]
            prev_prev_timestep: Previous-previous timestep (for 2nd-order r computation)
            batch_ligand: Graph membership per atom [num_atoms]
            ligand_pos: Current noisy positions [num_atoms, 3]

        Returns:
            pos: Updated positions [num_atoms, 3]
        """
        # Expand per-graph timesteps to per-atom
        t_current = time_step[batch_ligand]
        t_target = prev_timestep[batch_ligand]

        # Look up alpha_bar at current and target timesteps
        alpha_bar_current = self.alphas_cumprod.index_select(0, t_current)
        alpha_bar_target = self.alphas_cumprod.index_select(0, t_target)

        # Signal and noise coefficients
        # alpha = sqrt(alpha_bar), sigma = sqrt(1 - alpha_bar)
        alpha_current = alpha_bar_current.sqrt()
        alpha_target = alpha_bar_target.sqrt()
        sigma_current = (1 - alpha_bar_current).sqrt()
        sigma_target = (1 - alpha_bar_target).sqrt()

        # Log-SNR: lambda = log(alpha / sigma) = 0.5 * log(alpha_bar / (1 - alpha_bar))
        lambda_current = 0.5 * torch.log(
            alpha_bar_current / (1 - alpha_bar_current + 1e-8)
        )
        lambda_target = 0.5 * torch.log(
            alpha_bar_target / (1 - alpha_bar_target + 1e-8)
        )

        # h = lambda_target - lambda_current > 0 (target has higher lambda = less noise)
        h = lambda_target - lambda_current

        # phi_1 = expm1(-h) = e^{-h} - 1 < 0 (since h > 0)
        phi_1 = torch.expm1(-h)

        if prev_pos0_from_e is None:
            # 1st-order: x_target = (sigma_target/sigma_current)*x_current
            #                       - alpha_target * phi_1 * D_0
            # Note: -alpha_target * phi_1 > 0 since phi_1 < 0
            pos = (
                (sigma_target / sigma_current).unsqueeze(-1) * ligand_pos
                - (alpha_target * phi_1).unsqueeze(-1) * pos0_from_e
            )
        else:
            # 2nd-order: add correction term using D_1
            t_prev_prev = prev_prev_timestep[batch_ligand]
            alpha_bar_prev_prev = self.alphas_cumprod.index_select(0, t_prev_prev)
            lambda_prev_prev = 0.5 * torch.log(
                alpha_bar_prev_prev / (1 - alpha_bar_prev_prev + 1e-8)
            )

            # h_prev = lambda_current - lambda_prev_prev
            # (lambda_current > lambda_prev_prev because current has less noise
            #  than prev_prev, which was the step before current in the loop)
            h_prev = lambda_current - lambda_prev_prev
            r = h_prev / (h + 1e-8)

            # D_1 = (1/r) * (D_0_current - D_0_previous)
            D_1 = (1.0 / (r + 1e-8)).unsqueeze(-1) * (
                pos0_from_e - prev_pos0_from_e
            )

            # x_target = 1st_order_pos - 0.5 * alpha_target * phi_1 * D_1
            pos = (
                (sigma_target / sigma_current).unsqueeze(-1) * ligand_pos
                - (alpha_target * phi_1).unsqueeze(-1) * pos0_from_e
                - 0.5 * (alpha_target * phi_1).unsqueeze(-1) * D_1
            )

        return pos

    def _dpm_solver_step(self, pos0_from_e, time_step, prev_timestep,
                         batch_ligand, ligand_pos):
        """1-order DPM-Solver, x0-parameterized (DDIM eta=0 equivalent).

        For a C0 model (predicting x_0), the 1-order DPM-Solver and DDIM with
        eta=0 are algebraically identical. We use the x0-param arithmetic
        here (matching ddim_step's operation sequence) so the float32
        rounding pattern is bit-identical to DDIM eta=0. In hybrid discrete-
        continuous DNDM sampling, even O(1e-7) per-step drift cascades via
        KNN graph reconstruction + Gumbel atom-type decisions into multi-
        angstrom divergence over 100 steps; bit-matching DDIM eta=0 avoids
        that.

        Update rule (x0-param, matching DDIM eta=0 at line 911):
            epsilon = (x_current - sqrt(alpha_bar_t) * x0_hat) / sqrt(1 - alpha_bar_t)
            x_target = sqrt(alpha_bar_{t-1}) * x0_hat + sqrt(1 - alpha_bar_{t-1}) * epsilon

        Args:
            pos0_from_e: Current x_0 prediction from model [num_atoms, 3]
            time_step: Current (higher-noise) timestep per graph [num_graphs]
            prev_timestep: Target (lower-noise) timestep per graph [num_graphs]
            batch_ligand: Graph membership per atom [num_atoms]
            ligand_pos: Current noisy positions [num_atoms, 3]

        Returns:
            pos: Updated positions [num_atoms, 3]
        """
        # Clamp + expand (same as ddim_step for arithmetic bit-parity)
        time_step = torch.clamp(time_step, 0, self.num_timesteps - 1)
        prev_timestep = torch.clamp(prev_timestep, 0, self.num_timesteps - 1)
        prev_timestep = prev_timestep[batch_ligand]
        time_step = time_step[batch_ligand]

        alpha_prod_t = self.alphas_cumprod.index_select(0, time_step)
        alpha_prod_t_prev = self.alphas_cumprod.index_select(0, prev_timestep)

        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev

        # Recover epsilon from C0 prediction using the EXACT arithmetic
        # sequence as ddim_step (critical for DNDM bit-equivalence).
        pred_epsilon = (
            ligand_pos - alpha_prod_t.unsqueeze(-1) ** (0.5) * pos0_from_e
        ) / beta_prod_t.unsqueeze(-1) ** (0.5)

        # DDIM eta=0 deterministic update (pred_sample_direction + x0 contribution)
        pred_sample_direction = beta_prod_t_prev.unsqueeze(-1) ** (0.5) * pred_epsilon
        pos = (
            alpha_prod_t_prev.unsqueeze(-1) ** (0.5) * pos0_from_e
            + pred_sample_direction
        )

        # RNG-parity with ddim_step: DDIM calls torch.randn_like(ligand_pos) at
        # line 943 regardless of eta. When eta=0 the draw is multiplied by zero
        # but the RNG state still advances. Downstream Gumbel sampling for atom-
        # type transitions (line 2558) reads from the same global state, so a
        # solver that skips the draw produces shifted Gumbel noise and a
        # completely different atom-type trajectory. Consuming an identical-
        # shape randn here (then discarding) makes dpm_solver bit-identical to
        # DDIM eta=0 per-sample. Fix landed after seed-locked A/B validation
        # revealed the RNG-state drift (post Plan 02.1-01 Task 3).
        _ = torch.randn_like(ligand_pos)
        return pos

    # ============================================================
    # Phase 02.2 Plan 01: DPM-Solver++(2S) singlestep midpoint variant
    # (Lu et al. 2022 Algorithm 1, r_i = 0.5, data-prediction mode).
    #
    # Replaces 2M (multistep) buffer with a midpoint NFE INSIDE the step.
    # Tests the Phase 02.1 root-cause hypothesis (2M buffer carries stale
    # atom-type conditioning across DNDM's discrete transition gate); 2S has
    # NO buffer, so under gate policy A (D-09) both NFEs in a step see the
    # SAME frozen atom-type context.
    # ============================================================

    def _compute_midpoint_timestep(self, t_scalar, prev_t_scalar):
        """Compute the integer midpoint timestep s_i in lambda-space.

        Given adjacent descending timesteps (t_scalar > prev_t_scalar), compute
        s_i = inverse_lambda(lambda_{t_scalar} + 0.5 * h) where
        h = lambda_{prev_t_scalar} - lambda_{t_scalar} > 0.

        Inverse-lambda is implemented via searchsorted on the ASCENDING-lambda
        table (alpha_bar reversed), since lambda DECREASES in t (lambda(t=0) is
        largest, lambda(t=T-1) is smallest).

        Returns:
            s_i_scalar (int): midpoint timestep in [0, T-1]
            alpha_bar_s_i (float): alpha_bar at s_i
            sigma_s_i (float): sqrt(1 - alpha_bar_s_i)
        """
        import math
        # Degenerate case: same timestep -> midpoint is same timestep
        if t_scalar == prev_t_scalar:
            abar = float(self.alphas_cumprod[t_scalar].item())
            return t_scalar, abar, (1.0 - abar) ** 0.5
        abar_cur = float(self.alphas_cumprod[t_scalar].item())
        abar_tgt = float(self.alphas_cumprod[prev_t_scalar].item())
        lam_cur = 0.5 * math.log(abar_cur / (1.0 - abar_cur + 1e-8))
        lam_tgt = 0.5 * math.log(abar_tgt / (1.0 - abar_tgt + 1e-8))
        lam_s_i = lam_cur + 0.5 * (lam_tgt - lam_cur)
        # Inverse-lambda via searchsorted on ASCENDING-lambda table (reversed).
        # Build the table on the SAME device as self.alphas_cumprod (which may
        # be CUDA at runtime); the searchsorted needle tensor must also live
        # on that device per torch.searchsorted contract.
        all_lambdas = 0.5 * torch.log(
            self.alphas_cumprod / (1 - self.alphas_cumprod + 1e-8)
        )  # DECREASING in t (lambda drops as t increases)
        lambdas_ascending = all_lambdas.flip(0)  # index 0 = t=T-1 (low lam)
        needle = torch.tensor(
            lam_s_i,
            dtype=lambdas_ascending.dtype,
            device=lambdas_ascending.device,
        )
        idx_asc = int(torch.searchsorted(lambdas_ascending, needle).item())
        idx_asc = max(0, min(self.num_timesteps - 1, idx_asc))
        s_i_scalar = int(self.num_timesteps - 1 - idx_asc)
        # Clamp strictly between current and target timesteps (avoid endpoint duplicates)
        lo = min(t_scalar, prev_t_scalar)
        hi = max(t_scalar, prev_t_scalar)
        s_i_scalar = max(lo, min(hi, s_i_scalar))
        abar_s_i = float(self.alphas_cumprod[s_i_scalar].item())
        sigma_s_i = (1.0 - abar_s_i) ** 0.5
        return s_i_scalar, abar_s_i, sigma_s_i

    def _dpm_2s_midpoint_state(self, pos0_current, ligand_pos, t_scalar,
                                s_i_scalar, batch_ligand):
        """Compute the intermediate state x_{s_i} via 1st-order DDIM partial step.

        Formula (Lu 2022 Algorithm 1, stage 2):
            x_{s_i} = (sigma_{s_i} / sigma_{t_scalar}) * x_{t_scalar}
                      - alpha_{s_i} * expm1(-0.5 * h) * pos0_current

        Called ONLY from the sampling loop when solver=='dpm_solver_pp_2s'
        and tiny-h fallback is NOT taken.
        """
        abar_cur = self.alphas_cumprod[t_scalar]
        abar_s_i = self.alphas_cumprod[s_i_scalar]
        alpha_s_i = abar_s_i.sqrt()
        sigma_cur = (1 - abar_cur).sqrt()
        sigma_s_i = (1 - abar_s_i).sqrt()
        lam_cur = 0.5 * torch.log(abar_cur / (1 - abar_cur + 1e-8))
        lam_s_i = 0.5 * torch.log(abar_s_i / (1 - abar_s_i + 1e-8))
        h_midpoint = lam_s_i - lam_cur  # = 0.5 * h by construction
        phi_11 = torch.expm1(-h_midpoint)
        # Scalar sigma/alpha broadcasts over per-atom ligand_pos
        x_s_i = (
            (sigma_s_i / sigma_cur) * ligand_pos
            - (alpha_s_i * phi_11) * pos0_current
        )
        return x_s_i

    def _is_tiny_h(self, t_scalar, prev_t_scalar, tol=1e-6):
        """D-11: returns True when |lambda_{prev} - lambda_{cur}| < tol.

        Triggers 1st-order fallback in the sampling loop to avoid
        numerically-ill-conditioned 2S update at near-duplicate timesteps
        (e.g., the 10-duplicate tail cluster in coupling_aware beta=2.0).
        """
        import math
        if t_scalar == prev_t_scalar:
            return True
        abar_cur = float(self.alphas_cumprod[t_scalar].item())
        abar_tgt = float(self.alphas_cumprod[prev_t_scalar].item())
        lam_cur = 0.5 * math.log(abar_cur / (1.0 - abar_cur + 1e-8))
        lam_tgt = 0.5 * math.log(abar_tgt / (1.0 - abar_tgt + 1e-8))
        h = lam_tgt - lam_cur
        return abs(h) < tol

    def _dpm_solver_pp_2s_step(self, pos0_current, pos0_midpoint,
                                time_step, prev_timestep,
                                batch_ligand, ligand_pos):
        """DPM-Solver++(2S) singlestep midpoint variant (Lu et al. 2022 Algorithm 1).

        Data-prediction mode (x0-parameterization); matches _dpm_solver_pp_step
        (2M, line 948) and _dpm_solver_step (1-order, line 1045) in style.

        Unlike 2M, singlestep 2S has NO multistep buffer -- the second-order
        correction uses a midpoint NFE inside the step (computed by the caller
        and passed in as pos0_midpoint). The caller is responsible for enforcing
        gate policy A (D-09): midpoint NFE uses SAME atom-type composition as
        primary NFE; has_transitioned mask is NOT updated between the two NFEs.

        Tiny-h fallback (D-11): caller checks h < 1e-6 before invoking this
        method; if tiny, caller uses _dpm_solver_step (1-order, DDIM-bit-id).

        Sign convention (same as _dpm_solver_pp_step):
          - time_step     = tau_{i-1}: current (higher-noise) timestep
          - prev_timestep = tau_i:     target (lower-noise) timestep
          - h = lambda_{tau_i} - lambda_{tau_{i-1}} > 0

        Args:
            pos0_current: x_0 prediction from model(x_{tau_{i-1}}, tau_{i-1}) [num_atoms, 3]
            pos0_midpoint: x_0 prediction from model(x_{s_i}, s_i) [num_atoms, 3]
            time_step: tau_{i-1} per graph [num_graphs]
            prev_timestep: tau_i per graph [num_graphs]
            batch_ligand: graph membership per atom [num_atoms]
            ligand_pos: x_{tau_{i-1}} [num_atoms, 3]

        Returns:
            pos: x_{tau_i} [num_atoms, 3]
        """
        t_current = time_step[batch_ligand]
        t_target = prev_timestep[batch_ligand]
        alpha_bar_current = self.alphas_cumprod.index_select(0, t_current)
        alpha_bar_target = self.alphas_cumprod.index_select(0, t_target)

        alpha_target = alpha_bar_target.sqrt()
        sigma_current = (1 - alpha_bar_current).sqrt()
        sigma_target = (1 - alpha_bar_target).sqrt()

        lambda_current = 0.5 * torch.log(
            alpha_bar_current / (1 - alpha_bar_current + 1e-8)
        )
        lambda_target = 0.5 * torch.log(
            alpha_bar_target / (1 - alpha_bar_target + 1e-8)
        )
        h = lambda_target - lambda_current
        phi_1 = torch.expm1(-h)

        # 2S midpoint variant with r_i = 0.5: coefficient (0.5 / r_i) = 1.0.
        # pos0_midpoint - pos0_current is the 1st-order finite-difference
        # estimate of d x_0 / d lambda at the midpoint. The 2M coefficient
        # is 0.5 (multiplied onto a buffered D_1 that already encodes 1/r);
        # do NOT replace 1.0 with 0.5 "for symmetry with 2M".
        R_I = 0.5  # midpoint variant locked per CONTEXT.md (r=2/3 Heun ruled out)
        COEFF = 0.5 / R_I  # = 1.0

        pos = (
            (sigma_target / sigma_current).unsqueeze(-1) * ligand_pos
            - (alpha_target * phi_1).unsqueeze(-1) * pos0_current
            - COEFF * (alpha_target * phi_1).unsqueeze(-1)
                    * (pos0_midpoint - pos0_current)
        )
        return pos

    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline_same_size(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand, pos_only=False, center_pos_mode=None, eta=1.0, update_mode='random'):
        
        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        
        
        # Scheme A: fixed-stride discrete sampling schedule.
        # Keep the schedule well-defined: always end at t=0 exactly once, and avoid padding extra zeros.
        # For "same size" setting, use number of ligand atoms in graph 0 as num_steps (assumes all graphs share size).
        num_steps = int(torch.sum(batch_ligand == 0))
        original_timesteps = torch.arange(1000).long().to(self.alphas_cumprod.device)
        original_timesteps = torch.flip(original_timesteps, dims=[0])
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, original_timesteps))
        tau_prev = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        transition_probability = tau_prev - tau
        
        # remove the first and last element because they are always considered.
        transition_probability = transition_probability[1:-1]
        
        indices = torch.multinomial(transition_probability, num_samples=num_steps, replacement=False)
        update_indexs = original_timesteps[1:-1][indices]
        ranked_update_indexs = torch.sort(update_indexs, descending=True)[0]
        
        whole_timesteps = torch.cat([original_timesteps[0].unsqueeze(0), ranked_update_indexs, original_timesteps[-1].unsqueeze(0)]).long()
        
        # Problem 4 fix: Track transitioned atoms and their values
        # transitioned_v stores the finalized atom type for atoms that have already transitioned
        transitioned_v = torch.zeros_like(ligand_v)  # Stores confirmed values for transitioned atoms
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)  # Mask for transitioned atoms
        
        
        for i, t in enumerate(tqdm(whole_timesteps, desc='sampling', total=len(whole_timesteps))):
            if i == 0:
                t_scalar = int(t.item())
                prev_t_scalar = int(whole_timesteps[i+1].item())
                
                t = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
                prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
                
                current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
                
                
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,
                    init_ligand_pos=ligand_pos,
                    init_ligand_v=current_input_v,
                    batch_ligand=batch_ligand,
                    time_step=t
                    )
                
                pos0_from_e, pos = self.ddim_step(
                    model_output=preds,
                    time_step=t,
                    prev_timestep=prev_timestep,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                    eta=eta,
                )
                ligand_pos = pos
                
            elif i == len(whole_timesteps) - 1:
                t_scalar = int(t.item())
                t = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
                
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,
                    init_ligand_pos=ligand_pos,
                    init_ligand_v=current_input_v,
                    batch_ligand=batch_ligand,
                    time_step=t
                    )
                
                if self.model_mean_type == 'noise':
                    pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                    pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                elif self.model_mean_type == 'C0':
                    pos0_from_e = preds['pred_ligand_pos']
                else:
                    raise ValueError
                
                ligand_pos = pos0_from_e
            
            else:
                t_scalar = int(t.item())
                prev_t_scalar = int(whole_timesteps[i+1].item())
                
                t = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
                prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
                
                current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
                
                
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,
                    init_ligand_pos=ligand_pos,
                    init_ligand_v=current_input_v,
                    batch_ligand=batch_ligand,
                    time_step=t
                    )
                
                pos0_from_e, pos = self.ddim_step(
                    model_output=preds,
                    time_step=t,
                    prev_timestep=prev_timestep,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                    eta=eta,
                )
                ligand_pos = pos
                
                # DNDM step without explicit update_indexs
                v0_from_e, v, transitioned_v, has_transitioned = self.dndm_step_no_update_indexs(
                    model_output=preds,
                    time_step=t,
                    batch_ligand=batch_ligand,
                    ligand_v=ligand_v,
                    prev_timestep=prev_timestep,
                    transitioned_v=transitioned_v,
                    has_transitioned=has_transitioned,
                    gumbel_argmax=False,
                    update_mode=update_mode,
                )
                ligand_v = v
                
                # Save original coordinates (add back offset)
                pos_traj.append((ligand_pos + offset[batch_ligand]).clone().cpu())
                v_traj.append(ligand_v.clone().cpu())

                pos_0_traj.append((pos0_from_e + offset[batch_ligand]).clone().cpu())
                v_0_traj.append(v0_from_e.clone().cpu())
    
        ligand_pos = ligand_pos + offset[batch_ligand]
        
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'pos_0_traj': pos_0_traj,
            'v_0_traj': v_0_traj,
            'update_indexs': update_indexs,
            } 

    def dndm_step_no_update_indexs(self, model_output, time_step, batch_ligand, ligand_v, 
                  prev_timestep, transitioned_v=None, has_transitioned=None, gumbel_argmax=True, update_mode='random'):
        """
        DNDM step for discrete atom type diffusion with predetermined transition times.
        
        Args:
            model_output: Model predictions
            time_step: Current timestep (graph-level)
            prev_timestep: Previous timestep according to the sampling schedule (graph-level, must be provided)
            batch_ligand: Batch index for ligand atoms
            ligand_v: Current ligand atom types (noisy state for non-transitioned atoms)
            transitioned_v: Finalized atom types for already-transitioned atoms
            has_transitioned: Boolean mask indicating which atoms have already transitioned
        
        Returns:
            v_0_pred: Current estimate of x_0 (clean atom types)
            v_updated: Updated atom types for next step
            transitioned_v: Updated transitioned values
            has_transitioned: Updated transition mask
        """
        # NOTE: prev_timestep is required and should be aligned with the sampling schedule
        # (e.g., prev_timestep == timesteps[i + 1] in the outer sampling loop).
        time_step_expanded = time_step[batch_ligand]
        
        if self.model_mean_type == 'noise':
            v0_from_e = model_output['pred_ligand_v']
        elif self.model_mean_type == 'C0':
            v0_from_e = model_output['pred_ligand_v']
        else:
            raise ValueError
        
        # Get model's prediction of v_0 using Gumbel sampling
        log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
        if gumbel_argmax:
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
            v_0_pred = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
        else:
            v_0_pred = log_ligand_v_recon.argmax(dim=-1)
            
        # Decide which atoms should transition at current timestep (no precomputed update_indexs).
        if update_mode == "random":
            # Interpret "random" as: per molecule graph, pick ONE not-yet-transitioned atom uniformly at random.
            should_transition_now = torch.zeros_like(has_transitioned, dtype=torch.bool)
            for g in torch.unique(batch_ligand):
                candidates_g = ((batch_ligand == g) & (~has_transitioned)).nonzero(as_tuple=False).view(-1)
                if candidates_g.numel() == 0:
                    continue
                chosen_g = candidates_g[
                    torch.randint(low=0, high=candidates_g.numel(), size=(1,), device=candidates_g.device)
                ]
                should_transition_now[chosen_g] = True
        elif update_mode == 'greedy':
            # Per molecule graph, pick ONE not-yet-transitioned atom with highest probability.
            # Here probability is defined as the max class probability under the model distribution.
            probs = log_ligand_v_recon.exp()  # [num_atoms, num_classes]
            node_score = probs.max(dim=-1).values  # [num_atoms]

            should_transition_now = torch.zeros_like(has_transitioned, dtype=torch.bool)
            for g in torch.unique(batch_ligand):
                candidates_g = ((batch_ligand == g) & (~has_transitioned)).nonzero(as_tuple=False).view(-1)
                if candidates_g.numel() == 0:
                    continue

                scores_g = node_score[candidates_g]  # [num_candidates]
                # Deterministic: choose the first argmax within the candidate set.
                chosen_g = candidates_g[scores_g.argmax()].view(1)
                should_transition_now[chosen_g] = True
        else:
            raise ValueError(
                f"Unknown update_mode={update_mode!r}. Supported: 'random', 'greedy' (per-molecule)."
            )
        
        # Update transitioned_v: atoms transitioning now get their v_0_pred value
        transitioned_v_new = transitioned_v.clone()
        transitioned_v_new[should_transition_now] = v_0_pred[should_transition_now]
        
        # Update has_transitioned mask
        has_transitioned_new = has_transitioned | should_transition_now
        
        # v_updated: the state for next step
        # - Atoms that have transitioned (including now): use their finalized value
        # - Atoms that haven't transitioned: keep their noisy state
        v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
        
        # v_0_estimate: current best estimate of x_0
        # - For already transitioned atoms: use their finalized value
        # - For not-yet-transitioned atoms: use current model prediction
        v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred)
        
        return v_0_estimate, v_updated, transitioned_v_new, has_transitioned_new
    
    
    
    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline_with_highest_probability(self,  protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0, use_gumbel=False,
                         save_probability_stats=False, prob_stats_save_path=None):
        """
        Sample using DNDM+DDIM with confidence-based atom selection.
        At each timestep, select the highest-confidence atoms (per molecule) to transition.
        
        Args:
            save_probability_stats: bool, whether to save top-k probability distributions
            prob_stats_save_path: str, path to save the probability statistics (required if save_probability_stats=True)
        """
        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        # Initialize probability statistics collection
        if save_probability_stats:
            if prob_stats_save_path is None:
                # Generate default path in project root with timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                prob_stats_save_path = f"probability_stats_{timestamp}.json"
            # If relative path, make it relative to project root
            if not os.path.isabs(prob_stats_save_path):
                # Get project root (assuming this file is in targetdiff/models/)
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(os.path.dirname(current_file_dir))
                prob_stats_save_path = os.path.join(project_root, prob_stats_save_path)
            probability_stats = []
        
        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        
        
        # Scheme A: fixed-stride discrete sampling schedule.
        # Keep the schedule well-defined: always end at t=0 exactly once, and avoid padding extra zeros.
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))
        stride = max(1, self.num_timesteps // num_steps)
        timesteps = torch.arange(
            self.num_timesteps - stride,
            -1,
            -stride,
            device=self.alphas_cumprod.device,
        ).long()
        # Ensure the final timestep includes 0 (helps when num_steps does not divide num_timesteps cleanly).
        if timesteps.numel() == 0 or timesteps[-1].item() != 0:
            timesteps = torch.cat([timesteps, timesteps.new_zeros(1)], dim=0)
        # Ensure length equals num_steps while keeping the last step at 0.
        if timesteps.numel() >= num_steps:
            if num_steps == 1:
                timesteps = timesteps.new_zeros(1)
            else:
                timesteps = torch.cat([timesteps[: num_steps - 1], timesteps.new_zeros(1)], dim=0)
        
        # Calculate transition probabilities for each timestep
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        tau_prev = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        transition_probability = tau_prev - tau  # Shape: [num_steps]
        
        # For each molecule, sample how many atoms should transition at each timestep
        # Store as a dict: {graph_idx: tensor of counts per timestep}
        atoms_to_transition_per_step = {}
        for graph_idx in range(num_graphs):
            # Get number of atoms in this molecule
            mask = (batch_ligand == graph_idx)
            num_atoms_in_graph = mask.sum().item()
            
            # Sample transition timesteps for this molecule's atoms
            indices = torch.multinomial(
                transition_probability, 
                num_samples=num_atoms_in_graph, 
                replacement=True
            )
            
            # Count how many atoms transition at each timestep
            counts = torch.zeros(len(timesteps), dtype=torch.long, device=timesteps.device)
            for idx in indices:
                counts[idx] += 1
            
            atoms_to_transition_per_step[graph_idx] = counts
        
        # Track transitioned atoms and their values
        transitioned_v = torch.zeros_like(ligand_v)  # Stores confirmed values for transitioned atoms
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)  # Mask for transitioned atoms
        
        
        for step_idx, t in enumerate(tqdm(timesteps, desc='sampling (confidence-based)', total=len(timesteps))):
            t_scalar = int(t.item())
            prev_t_scalar = max(t_scalar - stride, 0)

            t_graph = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            
            # Use transitioned values for transitioned atoms, noisy ligand_v for others
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t_graph
            )
                
            pos0_from_e, pos = self.ddim_step(
                model_output=preds,
                time_step=t_graph,
                prev_timestep=prev_timestep,
                batch_ligand=batch_ligand,
                ligand_pos=ligand_pos,
                eta=eta,
            )
            
            # ===== Confidence-based DNDM step (inline) =====
            # Get v0 predictions
            v0_from_e = preds['pred_ligand_v']
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            
            # Compute confidence as the maximum probability for each atom
            confidence_scores = torch.exp(log_ligand_v_recon.max(dim=-1)[0])  # Shape: [num_atoms]
            
            # Initialize dict for this timestep's statistics
            if save_probability_stats:
                timestep_stats = {
                    't': t_scalar,
                    'molecules': {}
                }
            
            # For each molecule, select top-k atoms to transition based on confidence
            should_transition_now = torch.zeros_like(has_transitioned)
            
            for graph_idx in range(num_graphs):
                # Get atoms belonging to this molecule
                molecule_mask = (batch_ligand == graph_idx)
                molecule_indices = torch.where(molecule_mask)[0]
                
                # Get atoms that haven't transitioned yet in this molecule
                not_transitioned_mask = ~has_transitioned[molecule_mask]
                available_indices = molecule_indices[not_transitioned_mask]
                
                if len(available_indices) == 0:
                    continue
                
                # Get number of atoms to transition at this step for this molecule
                num_to_transition = atoms_to_transition_per_step[graph_idx][step_idx].item()
                num_to_transition = min(num_to_transition, len(available_indices))
                
                if num_to_transition > 0:
                    # Get confidence scores for available atoms
                    available_confidence = confidence_scores[available_indices]
                    
                    # Select top-k atoms with highest confidence
                    top_k_values, top_k_indices = torch.topk(available_confidence, k=num_to_transition)
                    atoms_to_transition = available_indices[top_k_indices]
                    
                    should_transition_now[atoms_to_transition] = True
                    
                    # Save probability statistics
                    if save_probability_stats:
                        timestep_stats['molecules'][f'mol_{graph_idx}'] = {
                            'num_to_transition': num_to_transition,
                            'top_k_probabilities': top_k_values.cpu().tolist(),
                            'top_k_atom_indices': atoms_to_transition.cpu().tolist(),
                            'num_available_atoms': len(available_indices),
                        }
            
            # Get v_0_pred: use Gumbel sampling for diversity or argmax for confidence
            if use_gumbel:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
                v_0_pred = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
            else:
                v_0_pred = log_ligand_v_recon.argmax(dim=-1)
            
            # Update transitioned_v: atoms transitioning now get their v_0_pred value
            transitioned_v_new = transitioned_v.clone()
            transitioned_v_new[should_transition_now] = v_0_pred[should_transition_now]
            
            # Update has_transitioned mask
            has_transitioned_new = has_transitioned | should_transition_now
            
            # v_updated: the state for next step
            # - Atoms that have transitioned (including now): use their finalized value
            # - Atoms that haven't transitioned: keep their noisy state
            v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
            
            # v_0_estimate: current best estimate of x_0
            # - For already transitioned atoms: use their finalized value
            # - For not-yet-transitioned atoms: use current model prediction
            v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred)
            
            # Update states for next iteration
            transitioned_v = transitioned_v_new
            has_transitioned = has_transitioned_new
            # ===== End of confidence-based DNDM step =====
            
            # Save timestep statistics
            if save_probability_stats:
                probability_stats.append(timestep_stats)

            # Finalization at t=0: still do one inference, but directly output x0 (and v0 estimate).
            # This avoids the degenerate "t=0 -> prev_t=0" DDIM update producing a no-op state.
            if t_scalar == 0:
                ligand_pos = pos0_from_e
                ligand_v = v_0_estimate
            else:
                ligand_pos = pos
                ligand_v = v_updated
                
            # Save trajectories (add back offset)
            pos_traj.append((ligand_pos + offset[batch_ligand]).clone().cpu())
            v_traj.append(ligand_v.clone().cpu())
            
            pos_0_traj.append((pos0_from_e + offset[batch_ligand]).clone().cpu())
            v_0_traj.append(v_0_estimate.clone().cpu())

            if t_scalar == 0:
                break
    
        ligand_pos = ligand_pos + offset[batch_ligand]
        
        # Save probability statistics to file
        if save_probability_stats:
            with open(prob_stats_save_path, 'w') as f:
                json.dump(probability_stats, f, indent=2)
            print(f"Probability statistics saved to {prob_stats_save_path}")
        
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'pos_0_traj': pos_0_traj,
            'v_0_traj': v_0_traj,
            }
    
    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline_threshold(self,  protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0, 
                         threshold=0.8, use_gumbel=False):
        """
        Dynamic confidence-based DNDM sampling with DDIM for position.
        
        At each timestep:
        1. Sample k (number of atoms to attempt updating) based on transition probability
        2. Select top-k atoms by confidence (max probability)
        3. Filter by threshold - only update atoms with confidence >= threshold
        4. Rejected atoms stay in the unupdated pool for future steps
        5. At final step (t=0), force update all remaining atoms
        
        Args:
            threshold: Confidence threshold for updating atoms (default: 0.8)
            use_gumbel: If True, use Gumbel argmax for sampling; otherwise use argmax
        """
        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        
        # Setup timesteps
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))
        stride = max(1, self.num_timesteps // num_steps)
        timesteps = torch.arange(
            self.num_timesteps - stride,
            -1,
            -stride,
            device=self.alphas_cumprod.device,
        ).long()
        # Ensure the final timestep includes 0
        if timesteps.numel() == 0 or timesteps[-1].item() != 0:
            timesteps = torch.cat([timesteps, timesteps.new_zeros(1)], dim=0)
        # Ensure length equals num_steps while keeping the last step at 0
        if timesteps.numel() >= num_steps:
            if num_steps == 1:
                timesteps = timesteps.new_zeros(1)
            else:
                timesteps = torch.cat([timesteps[: num_steps - 1], timesteps.new_zeros(1)], dim=0)
        
        # Calculate transition probabilities for each timestep
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        tau_prev = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        transition_probability = tau_prev - tau  # Shape: [num_steps]
        
        # Initialize tracking for transitioned atoms
        transitioned_v = torch.zeros_like(ligand_v, dtype=torch.long)  # Stores finalized atom types (indices)
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)
        
        # Main sampling loop
        for step_idx, t in enumerate(tqdm(timesteps, desc='sampling with threshold', total=len(timesteps))):
            t_scalar = int(t.item())
            prev_t_scalar = max(t_scalar - stride, 0)
            is_final_step = (t_scalar == 0)
            
            t_graph = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            
            # Use transitioned values for transitioned atoms, noisy ligand_v for others
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            # Model inference
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t_graph
            )
            
            # DDIM step for position
            pos0_from_e, pos = self.ddim_step(
                model_output=preds,
                time_step=t_graph,
                prev_timestep=prev_timestep,
                batch_ligand=batch_ligand,
                ligand_pos=ligand_pos,
                eta=eta,
            )
            
            # ===== Dynamic Confidence-based DNDM step =====
            v0_from_e = preds['pred_ligand_v']
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            
            # Compute confidence as the maximum probability for each atom
            prob_ligand_v = torch.exp(log_ligand_v_recon)
            confidence_scores, _ = prob_ligand_v.max(dim=-1)  # Shape: [num_atoms]
            
            # Sample v_0_pred using gumbel or argmax
            if use_gumbel:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
                v_0_pred = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
            else:
                v_0_pred = log_ligand_v_recon.argmax(dim=-1)
            
            # Track which atoms should transition at this step
            should_transition_now = torch.zeros_like(has_transitioned)
            
            # Process each molecule separately (molecule graph level)
            for graph_idx in range(num_graphs):
                # Get atoms belonging to this molecule
                molecule_mask = (batch_ligand == graph_idx)
                molecule_indices = torch.where(molecule_mask)[0]
                
                # Get atoms that haven't transitioned yet in this molecule
                not_transitioned_mask = ~has_transitioned[molecule_mask]
                available_indices = molecule_indices[not_transitioned_mask]
                num_remaining = len(available_indices)
                
                if num_remaining == 0:
                    continue
                
                if is_final_step:
                    # At final step: force update all remaining atoms
                    atoms_to_consider = available_indices
                else:
                    # Sample k: number of atoms to attempt updating at this step
                    # Use binomial sampling based on transition probability
                    remaining_steps = len(timesteps) - step_idx
                    if remaining_steps > 1:
                        # Sample k based on transition probability at current step
                        p = transition_probability[step_idx].item()
                        # Use binomial distribution to sample k
                        k = torch.binomial(
                            torch.tensor(num_remaining, dtype=torch.float32, device=ligand_v.device),
                            torch.tensor(p, dtype=torch.float32, device=ligand_v.device)
                        ).long().item()
                        k = max(1, min(k, num_remaining))  # Ensure at least 1 and at most all remaining
                    else:
                        # Second to last step: try to update all remaining atoms
                        k = num_remaining
                    
                    # Get top-k atoms by confidence
                    available_confidence = confidence_scores[available_indices]
                    if k >= num_remaining:
                        atoms_to_consider = available_indices
                    else:
                        _, top_k_local_indices = torch.topk(available_confidence, k=k)
                        atoms_to_consider = available_indices[top_k_local_indices]
                
                # Apply threshold filter (except at final step)
                if is_final_step:
                    # Final step: accept all remaining atoms regardless of confidence
                    atoms_to_transition = atoms_to_consider
                else:
                    # Filter by confidence threshold
                    confidence_mask = confidence_scores[atoms_to_consider] >= threshold
                    atoms_to_transition = atoms_to_consider[confidence_mask]
                    
                    # Atoms below threshold are implicitly rejected and remain in unupdated pool
                
                should_transition_now[atoms_to_transition] = True
            
            # Update transitioned_v: atoms transitioning now get their v_0_pred value
            transitioned_v_new = transitioned_v.clone()
            transitioned_v_new[should_transition_now] = v_0_pred[should_transition_now]
            
            # Update has_transitioned mask
            has_transitioned_new = has_transitioned | should_transition_now
            
            # v_updated: the state for next step
            # - Atoms that have transitioned (including now): use their finalized value
            # - Atoms that haven't transitioned: keep their noisy state
            v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
            
            # v_0_estimate: current best estimate of x_0
            # - For already transitioned atoms: use their finalized value
            # - For not-yet-transitioned atoms: use current model prediction
            v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred)
            
            # Update states for next iteration
            transitioned_v = transitioned_v_new
            has_transitioned = has_transitioned_new
            # ===== End of dynamic confidence-based DNDM step =====
            
            # Finalization at t=0
            if is_final_step:
                ligand_pos = pos0_from_e
                ligand_v = v_0_estimate
            else:
                ligand_pos = pos
                ligand_v = v_updated
            
            # Save trajectories (add back offset)
            pos_traj.append((ligand_pos + offset[batch_ligand]).clone().cpu())
            v_traj.append(ligand_v.clone().cpu())
            
            pos_0_traj.append((pos0_from_e + offset[batch_ligand]).clone().cpu())
            v_0_traj.append(v_0_estimate.clone().cpu())
            
            if is_final_step:
                break
        
        ligand_pos = ligand_pos + offset[batch_ligand]
        
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'pos_0_traj': pos_0_traj,
            'v_0_traj': v_0_traj,
        }
    
    def _compute_js_divergence(self, p, q, base=2):
        """
        Compute Jensen-Shannon divergence between two probability distributions.
        
        Note: Currently not used in favor of L1 (Manhattan) distance.
              Kept for potential future use.
        
        Args:
            p, q: Probability distributions (same shape: [num_atoms, num_classes])
            base: Logarithm base (default: 2)
        
        Returns:
            JS divergence for each atom (shape: [num_atoms])
        """
        # M = 0.5 * (P + Q)
        m = 0.5 * (p + q)
        
        # KL(P||M) and KL(Q||M)
        kl_pm = (p * (torch.log(p + 1e-10) - torch.log(m + 1e-10))).sum(dim=-1)
        kl_qm = (q * (torch.log(q + 1e-10) - torch.log(m + 1e-10))).sum(dim=-1)
        
        # JS = 0.5 * (KL(P||M) + KL(Q||M))
        js = 0.5 * (kl_pm + kl_qm)
        
        # Convert to base 2 if needed (PyTorch uses natural log by default)
        if base == 2:
            js = js / torch.log(torch.tensor(2.0, device=js.device))
        
        return js
    
    def _compute_prob_confidence(self, prob_distribution):
        """
        Compute confidence based on maximum probability.
        
        Args:
            prob_distribution: Probability distribution (shape: [num_atoms, num_classes])
        
        Returns:
            Confidence scores (shape: [num_atoms])
        """
        confidence, _ = prob_distribution.max(dim=-1)
        return confidence
    
    def _compute_stability_confidence(self, current_prob, previous_prob):
        """
        Compute confidence based on distribution stability using L1 (Manhattan) distance.
        
        For probability distributions, L1 distance is in range [0, 2].
        We normalize and convert to similarity: confidence = 1 - L1/2
        
        Args:
            current_prob: Current probability distribution (shape: [num_atoms, num_classes])
            previous_prob: Previous probability distribution (shape: [num_atoms, num_classes])
        
        Returns:
            Stability confidence scores (shape: [num_atoms]), range [0, 1]
        """
        # Compute L1 (Manhattan) distance
        l1_dist = torch.abs(current_prob - previous_prob).sum(dim=-1)
        
        # Normalize to [0, 1]: L1 distance for probability distributions is in [0, 2]
        l1_normalized = l1_dist / 2.0
        
        # Clip to ensure valid range
        l1_normalized = torch.clamp(l1_normalized, 0.0, 1.0)
        
        # Convert distance to similarity
        stability_conf = 1.0 - l1_normalized
        
        return stability_conf
    
    def _combine_confidences(self, confidence_dict):
        """
        Combine multiple confidence scores using geometric mean.
        
        Args:
            confidence_dict: Dictionary of confidence scores, each shape [num_atoms]
        
        Returns:
            Combined confidence scores (shape: [num_atoms])
        """
        if len(confidence_dict) == 0:
            raise ValueError("No confidence scores provided")
        
        if len(confidence_dict) == 1:
            return list(confidence_dict.values())[0]
        
        # Geometric mean: (c1 * c2 * ... * cn) ^ (1/n)
        product = torch.ones_like(list(confidence_dict.values())[0])
        for conf in confidence_dict.values():
            product = product * conf
        
        combined = torch.pow(product, 1.0 / len(confidence_dict))
        return combined

    @staticmethod
    def _get_ligand_sort_mappings(batch_ligand: torch.Tensor):
        """
        compose_context sorts nodes by batch index using stable sort. Within the ligand slice,
        this is equivalent to stable-sorting batch_ligand.

        Returns:
            ligand_sort_indices: indices mapping ORIGINAL -> SORTED ligand order
            inverse_ligand_sort_indices: indices mapping SORTED -> ORIGINAL ligand order
        """
        ligand_sort_indices = torch.sort(batch_ligand, stable=True).indices
        inverse_ligand_sort_indices = torch.argsort(ligand_sort_indices)
        return ligand_sort_indices, inverse_ligand_sort_indices

    def _compute_clash_discount(self, ligand_pos, protein_pos, batch_ligand, batch_protein,
                                ligand_clash_threshold=1.0, protein_clash_threshold=2.5,
                                clash_sigmoid_slope=100.0):
        d_ll = torch.cdist(ligand_pos, ligand_pos)

        N_lig = ligand_pos.shape[0]
        batch_mask_ll = (batch_ligand.unsqueeze(1) == batch_ligand.unsqueeze(0))
        diag_mask = torch.eye(N_lig, device=ligand_pos.device).bool()

        d_ll = d_ll.masked_fill(~batch_mask_ll | diag_mask, float('inf'))

        min_dist_ll, _ = d_ll.min(dim=-1)

        d_lp = torch.cdist(ligand_pos, protein_pos)

        batch_mask_lp = (batch_ligand.unsqueeze(1) == batch_protein.unsqueeze(0))

        d_lp = d_lp.masked_fill(~batch_mask_lp, float('inf'))

        min_dist_lp, _ = d_lp.min(dim=-1)

        alpha = clash_sigmoid_slope

        discount_ll = torch.sigmoid(alpha * (min_dist_ll - ligand_clash_threshold))
        discount_lp = torch.sigmoid(alpha * (min_dist_lp - protein_clash_threshold))

        total_discount = torch.min(discount_ll, discount_lp)

        return total_discount
    
    def _compute_clash_discount_ligand_only(self, ligand_pos, batch_ligand, 
                                            ligand_clash_threshold=1.0):
        """
        Compute clash discount based only on intra-ligand atom clashes.
        
        Args:
            ligand_pos: Ligand atom positions [N_ligand, 3]
            batch_ligand: Batch indices for ligand atoms [N_ligand]
            ligand_clash_threshold: Distance threshold for ligand atom clashes
        
        Returns:
            discount: Discount factor for each ligand atom [N_ligand]
        """
        # Compute pairwise distances between ligand atoms
        d_ll = torch.cdist(ligand_pos, ligand_pos)
        
        N_lig = ligand_pos.shape[0]
        # Ensure we only consider atoms within the same molecule
        batch_mask_ll = (batch_ligand.unsqueeze(1) == batch_ligand.unsqueeze(0))
        # Exclude diagonal (self-distance)
        diag_mask = torch.eye(N_lig, device=ligand_pos.device).bool()
        
        # Mask out inter-molecule distances and diagonal
        d_ll = d_ll.masked_fill(~batch_mask_ll | diag_mask, float('inf'))
        
        # Find minimum distance to other atoms for each atom
        min_dist_ll, _ = d_ll.min(dim=-1)
        
        # Compute discount using sigmoid function
        # alpha controls the steepness of the sigmoid
        alpha = 5.0
        discount_ll = torch.sigmoid(alpha * (min_dist_ll - ligand_clash_threshold))
        
        return discount_ll

    def _compute_spatial_neighbor_confidence(self, ligand_pos, current_confidence, has_transitioned, batch_ligand, sigma=1.5, distance_cutoff=3.5, k=4):
        """
        Compute spatial neighbor confidence using k-NN based weighting with inverse distance.
        
        Args:
            ligand_pos: Ligand atom positions [N, 3]
            current_confidence: Current confidence scores [N]
            has_transitioned: Mask of atoms that have transitioned [N]
            batch_ligand: Batch indices [N]
            sigma: Not used in inverse distance version (kept for compatibility)
            distance_cutoff: Not used in k-NN version (kept for compatibility)
            k: Number of nearest neighbors to consider
        """
        ref_confidence = current_confidence.clone()
        
        if has_transitioned is not None:
             ref_confidence[has_transitioned] = 1.0
        
        # Compute pairwise distances
        dists = torch.cdist(ligand_pos, ligand_pos)  # [N, N]
        
        # Create batch mask (only neighbors in same batch)
        batch_mask = (batch_ligand.unsqueeze(1) == batch_ligand.unsqueeze(0))
        diag_mask = torch.eye(ligand_pos.shape[0], device=ligand_pos.device).bool()
        
        # Set invalid distances to infinity (self and different batches)
        masked_dists = dists.clone()
        masked_dists[~batch_mask | diag_mask] = float('inf')
        
        # For each atom, find k nearest neighbors
        # Note: We need to handle cases where there are fewer than k neighbors
        num_atoms = ligand_pos.shape[0]
        k_actual = min(k, num_atoms - 1)  # Can't have more neighbors than atoms-1
        
        if k_actual > 0:
            # Get k nearest neighbors (smallest distances)
            topk_dists, topk_indices = torch.topk(masked_dists, k=k_actual, dim=-1, largest=False)
            
            # Initialize weights tensor
            weights = torch.zeros_like(dists)
            
            # Compute inverse distance weights for k nearest neighbors
            # Use 1/(d + epsilon) to avoid division by zero
            epsilon = 0.01  # Small constant to prevent division by zero
            knn_weights = 1.0 / (topk_dists + epsilon)
            
            # Handle case where some neighbors might be inf (fewer than k valid neighbors)
            valid_knn_mask = ~torch.isinf(topk_dists)
            knn_weights = knn_weights * valid_knn_mask.float()
            
            # Scatter k-NN weights back to full weight matrix
            weights.scatter_(1, topk_indices, knn_weights)
            
            # Compute weighted average
            weighted_sum = torch.matmul(weights, ref_confidence.unsqueeze(-1)).squeeze(-1)
            weight_norm = weights.sum(dim=-1)
            
            # Handle atoms with no valid neighbors
            no_neighbor_mask = (weight_norm < 1e-6)
            weight_norm = weight_norm + 1e-6
            
            smoothed_conf = weighted_sum / weight_norm
            smoothed_conf[no_neighbor_mask] = ref_confidence[no_neighbor_mask]
        else:
            # No neighbors available (single atom case)
            smoothed_conf = ref_confidence
        
        return smoothed_conf
        
        # New version: uniform weighting with distance cutoff
        # ref_confidence = current_confidence.clone()
        
        # if has_transitioned is not None:
        #      ref_confidence[has_transitioned] = 1.0
        
        # dists = torch.cdist(ligand_pos, ligand_pos)
        
        # batch_mask = (batch_ligand.unsqueeze(1) == batch_ligand.unsqueeze(0))
        # diag_mask = torch.eye(ligand_pos.shape[0], device=ligand_pos.device).bool()
        
        # # Only consider neighbors within distance_cutoff
        # distance_mask = (dists <= distance_cutoff)
        
        # valid_mask = batch_mask & (~diag_mask) & distance_mask
        
        # # Use uniform weights (all neighbors contribute equally)
        # weights = valid_mask.float()
        
        # weighted_sum = torch.matmul(weights, ref_confidence.unsqueeze(-1)).squeeze(-1)
        
        # weight_norm = weights.sum(dim=-1)
        
        # no_neighbor_mask = (weight_norm < 1e-6)
        # weight_norm = weight_norm + 1e-6 
        
        # smoothed_conf = weighted_sum / weight_norm
        
        # smoothed_conf[no_neighbor_mask] = ref_confidence[no_neighbor_mask]
        
        # return smoothed_conf

    @staticmethod
    def _motion_confidence_from_displacement(
        displacement, temperature=1.0, schedule_divisor=None
    ):
        """Map a solver-mean coordinate displacement to Motion confidence."""
        if temperature <= 0:
            raise ValueError("motion_temperature must be strictly positive")
        motion_norm = torch.linalg.vector_norm(displacement, ord=2, dim=-1)
        if schedule_divisor is not None:
            if schedule_divisor.shape != motion_norm.shape:
                raise ValueError(
                    "schedule_divisor must have one value per ligand atom"
                )
            motion_norm = motion_norm / schedule_divisor
        return torch.exp(-motion_norm / float(temperature))

    @staticmethod
    def _motion_late_relaxation_weight(step_idx, num_steps, relax_start=None):
        """Return a shared early-to-late Motion exponent in ``[0, 1]``."""
        if relax_start is None:
            return 1.0
        relax_start = float(relax_start)
        if not 0.0 <= relax_start < 1.0:
            raise ValueError("motion_late_relax_start must be in [0, 1)")
        if num_steps <= 0 or not 0 <= step_idx < num_steps:
            raise ValueError("step_idx must identify one of num_steps calls")
        progress = 1.0 if num_steps == 1 else step_idx / float(num_steps - 1)
        if progress <= relax_start:
            return 1.0
        return max(0.0, (1.0 - progress) / (1.0 - relax_start))

    @staticmethod
    def _apply_motion_late_relaxation(
        motion_confidence, *, step_idx, num_steps, relax_start=None
    ):
        """Relax Motion toward neutral confidence late in reverse sampling."""
        weight = ScorePosNet3D._motion_late_relaxation_weight(
            step_idx, num_steps, relax_start
        )
        if weight == 1.0:
            return motion_confidence
        return motion_confidence.clamp(min=0.0, max=1.0).pow(weight)

    @staticmethod
    def _motion_schedule_divisor(
        alphas_cumprod,
        time_step,
        prev_timestep,
        batch_ligand,
        mode='none',
    ):
        """Return raw or half-log-SNR call scaling for each ligand atom."""
        if mode == 'none':
            return torch.ones(
                batch_ligand.shape[0],
                dtype=alphas_cumprod.dtype,
                device=alphas_cumprod.device,
            )
        if mode != 'logsnr':
            raise ValueError(
                f"Unknown motion schedule scale {mode!r}; expected 'none' or 'logsnr'"
            )

        alpha_t = alphas_cumprod.index_select(0, time_step)
        alpha_s = alphas_cumprod.index_select(0, prev_timestep)
        eps = torch.finfo(alphas_cumprod.dtype).eps
        alpha_t = alpha_t.clamp(min=eps, max=1.0 - eps)
        alpha_s = alpha_s.clamp(min=eps, max=1.0 - eps)
        lambda_t = 0.5 * (torch.log(alpha_t) - torch.log1p(-alpha_t))
        lambda_s = 0.5 * (torch.log(alpha_s) - torch.log1p(-alpha_s))
        graph_divisor = torch.abs(lambda_s - lambda_t)
        graph_divisor = torch.where(
            graph_divisor > eps,
            graph_divisor,
            torch.ones_like(graph_divisor),
        )
        return graph_divisor[batch_ligand]

    @staticmethod
    def _select_motion_rerank_candidates(
        available_indices,
        probability_confidence,
        motion_confidence,
        k,
        probability_floor,
        motion_rank_weight=1.0,
        rank_score_floor=None,
        clash_rank_discount=None,
    ):
        """Apply Probability/readiness gates before Motion/Clash top-k ranking."""
        if not 0.0 <= probability_floor <= 1.0:
            raise ValueError("probability_floor must be in [0, 1]")
        if motion_rank_weight < 0:
            raise ValueError("motion_rank_weight must be non-negative")
        if rank_score_floor is not None and not 0.0 <= rank_score_floor <= 1.0:
            raise ValueError("rank_score_floor must be in [0, 1]")
        if k <= 0 or available_indices.numel() == 0:
            return available_indices[:0]

        eligible_mask = (
            probability_confidence[available_indices] >= probability_floor
        )
        eligible_indices = available_indices[eligible_mask]
        if eligible_indices.numel() == 0:
            return eligible_indices

        rank_scores = (
            probability_confidence[eligible_indices]
            * motion_confidence[eligible_indices]
            .clamp(min=0.0, max=1.0)
            .pow(motion_rank_weight)
        )
        if clash_rank_discount is not None:
            if clash_rank_discount.shape != probability_confidence.shape:
                raise ValueError(
                    "clash_rank_discount must have one value per ligand atom"
                )
            rank_scores = rank_scores * clash_rank_discount[
                eligible_indices
            ].clamp(min=0.0, max=1.0)
        if rank_score_floor is not None:
            readiness_mask = rank_scores >= rank_score_floor
            eligible_indices = eligible_indices[readiness_mask]
            rank_scores = rank_scores[readiness_mask]
            if eligible_indices.numel() == 0:
                return eligible_indices
        if k >= eligible_indices.numel():
            return eligible_indices

        _, local_indices = torch.topk(rank_scores, k=k)
        return eligible_indices[local_indices]

    def _compute_motion_confidence(self, pred_epsilon, beta_prod_t, temperature=1.0):
        """
        Compute motion confidence based on predicted physical displacement magnitude.
        
        Args:
            pred_epsilon: Predicted noise tensor, shape [num_atoms, 3]
            beta_prod_t: Variance schedule term (1 - alpha_cumprod_t) for each atom, shape [num_atoms]
            temperature: Controls sensitivity. Higher temperature = more tolerant of movement.
                         Acts as a length scale (in Angstroms).
                         e.g., if temperature=0.5, a 0.5A displacement gives conf ~0.36
        
        Returns:
            motion_conf: Motion confidence scores, shape [num_atoms], range [0, 1]
        """
        # 1. Convert normalized noise (epsilon) to physical motion (displacement in Angstroms)
        # Formula: displacement approx sqrt(1 - alpha_bar) * epsilon
        # beta_prod_t is (1 - alpha_bar)
        scale_factor = torch.sqrt(beta_prod_t).unsqueeze(-1) # Shape: [num_atoms, 1]
        
        physical_motion = pred_epsilon * scale_factor
        
        # 2. Compute L2 norm of the physical displacement
        motion_norm = torch.norm(physical_motion, p=2, dim=-1)  # Shape: [num_atoms]
        
        # 3. Map physical distance to confidence [0, 1]
        # We use an exponential decay: larger motion -> lower confidence
        # When motion -> 0, confidence -> 1
        # When motion >> temperature, confidence -> 0
        motion_conf = torch.exp(-motion_norm / temperature)
        
        # Optional: You could also use a Gaussian kernel style:
        # motion_conf = torch.exp(-(motion_norm**2) / (2 * temperature**2))

        return motion_conf

    @staticmethod
    def _compute_transition_hazards(tau):
        """Convert sparse categorical increments to survival hazards."""
        tau_target = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        increments = torch.clamp(tau_target - tau, min=0.0)
        remaining_mass = torch.clamp(
            1.0 - tau, min=torch.finfo(tau.dtype).eps
        )
        hazards = torch.clamp(
            increments / remaining_mass, min=0.0, max=1.0
        )
        return increments, hazards

    @staticmethod
    def _sample_commit_count(num_remaining, hazard, device):
        """Draw a survival-conditioned commit quota without forcing one."""
        if num_remaining <= 0:
            return 0
        hazard = min(max(float(hazard), 0.0), 1.0)
        count = torch.binomial(
            torch.tensor(float(num_remaining), dtype=torch.float32, device=device),
            torch.tensor(hazard, dtype=torch.float32, device=device),
        )
        return min(int(count.long().item()), int(num_remaining))

    @staticmethod
    def _resolve_commit_probabilities(tau, commit_count_mode):
        """Resolve per-survivor draw probabilities for the requested mode."""
        increments, hazards = ScorePosNet3D._compute_transition_hazards(tau)
        if commit_count_mode == 'legacy_absolute':
            return increments, True
        if commit_count_mode == 'conditional_hazard':
            return hazards, False
        raise ValueError(
            "commit_count_mode must be 'legacy_absolute' or "
            "'conditional_hazard'"
        )

    @torch.no_grad()
    def _build_sampling_timesteps(self, num_steps, schedule='uniform', beta=1.0):
        """Construct the descending timestep tensor for DNDM sampling.

        Extracted from sample_diffusion_DNDM_DDIM_pipeline_threshold_confidence_mode
        so it can be unit-tested without running model inference (Phase 1 D-15
        item 2; RESEARCH.md Section 4.6 Option B). Both branches ('uniform' and
        'coupling_aware') return a 1-D torch.long tensor of length num_steps on
        self.alphas_cumprod.device, DESCENDING with last element 0. The existing
        DDIM loop expects this contract.

        Args:
            num_steps: int, target number of sampling steps (K).
            schedule: 'uniform' (default - preserves prior behavior) or
                'coupling_aware'.
            beta: float, used only when schedule='coupling_aware'.

        Returns:
            timesteps: torch.long 1-D tensor on self.alphas_cumprod.device.
                len(timesteps) == effective_num_steps (== num_steps in the
                typical case).

        Raises:
            ValueError: if `schedule` is neither 'uniform' nor 'coupling_aware'.
        """
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))

        if schedule == 'uniform':
            # PRESERVED VERBATIM from the previous inline block (lines 2069-2086
            # before Plan 01-03). Must remain bit-identical for Success
            # Criterion 3 in ROADMAP.md (prior experiment numbers stay
            # reproducible when --schedule uniform is used, i.e., the default).
            stride = max(1, self.num_timesteps // num_steps)
            timesteps = torch.arange(
                self.num_timesteps - stride,
                -1,
                -stride,
                device=self.alphas_cumprod.device,
            ).long()
            # Ensure the final timestep includes 0
            if timesteps.numel() == 0 or timesteps[-1].item() != 0:
                timesteps = torch.cat([timesteps, timesteps.new_zeros(1)], dim=0)
            # Ensure length equals num_steps while keeping the last step at 0
            if timesteps.numel() >= num_steps:
                if num_steps == 1:
                    timesteps = timesteps.new_zeros(1)
                else:
                    timesteps = torch.cat(
                        [timesteps[: num_steps - 1], timesteps.new_zeros(1)], dim=0
                    )
            return timesteps

        elif schedule == 'coupling_aware':
            # Lazy import: keeps `from models.schedules import ...` out of the
            # uniform-only code path so a syntax error in schedules.py would
            # NOT block uniform sampling. Per RESEARCH.md Section 7.2 R-5.
            from models.schedules import coupling_aware_schedule

            # CRITICAL: self.alphas_cumprod is float32 (to_torch_const round-trip),
            # but coupling_aware_schedule needs float64 internally for IMPL-03
            # precision (RESEARCH.md Section 4.3, Section 1 item 11). Promote
            # on extraction.
            alpha_bar_np = self.alphas_cumprod.detach().cpu().numpy().astype(np.float64)

            # coupling_aware_schedule returns length (num_steps + 1) ASCENDING
            # in [0, T-1]. The DDIM loop expects length num_steps DESCENDING.
            # Drop tau[K] (= T-1, the noisy initial condition not a step we
            # compute) and reverse. Per RESEARCH.md Section 1 item 3 / Section 3.1.
            tau_list = coupling_aware_schedule(num_steps, alpha_bar_np, beta=float(beta))
            descending = list(reversed(tau_list[:num_steps]))
            timesteps = torch.tensor(
                descending,
                dtype=torch.long,
                device=self.alphas_cumprod.device,
            )
            is_strict = bool(
                timesteps.numel() <= 1
                or torch.all(timesteps[:-1] > timesteps[1:]).item()
            )
            has_single_terminal_zero = bool(
                timesteps.numel() > 0
                and timesteps[-1].item() == 0
                and int((timesteps == 0).sum().item()) == 1
            )
            if (
                timesteps.numel() != num_steps
                or not is_strict
                or not has_single_terminal_zero
            ):
                raise RuntimeError(
                    "coupling_aware schedule must provide exactly num_steps "
                    "strictly decreasing model-call timesteps with one terminal "
                    f"zero; got {timesteps.tolist()}"
                )
            return timesteps

        else:
            raise ValueError(
                f"Unknown schedule {schedule!r}. Expected one of: "
                f"'uniform', 'coupling_aware'."
            )

    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline_threshold_confidence_mode(self,  protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0,
                         threshold=0.8, use_gumbel=False, confidence_modes=None,
                         save_motion_confidence_stats: bool = False,
                         motion_confidence_stats_save_path: str | None = None,
                         save_stability_confidence_stats: bool = False,
                         stability_confidence_stats_save_path: str | None = None,
                         apply_clash_discount: bool = False,
                         apply_neighbor_smoothing: bool = False,
                         neighbor_smoothing_weight: float = 0.1,
                         ligand_clash_threshold: float = 1.0,
                         protein_clash_threshold: float = 2.5,
                         smoothing_sigma: float = 1.5,
                         motion_temperature: float = 1.0,
                         clash_sigmoid_slope: float = 100.0,
                         schedule: str = 'uniform',
                         beta: float = 1.0,
                         solver: str = 'ddim',
                         save_probe_data: bool = False,
                         save_motion_mechanism_probe: bool = False,
                         motion_metric: str = 'legacy_residual',
                         motion_schedule_scale: str = 'none',
                         motion_selection_policy: str = 'legacy',
                         motion_probability_floor: float | None = None,
                         motion_rank_weight: float = 1.0,
                         motion_late_relax_start: float | None = None,
                         commit_count_mode: str = 'legacy_absolute',
                        ):
        """
        Dynamic confidence-based DNDM sampling with DDIM for position.
        
        At each timestep:
        1. Sample k (number of atoms to attempt updating) based on transition probability
        2. Select top-k atoms by confidence (computed from multiple sources)
        3. Filter by threshold - only update atoms with confidence >= threshold
        4. Rejected atoms stay in the unupdated pool for future steps
        5. At final step (t=0), force update all remaining atoms
        
        Args:
            threshold: Confidence threshold for updating atoms (default: 0.8)
            use_gumbel: If True, use Gumbel argmax for sampling; otherwise use argmax
            confidence_modes: List of confidence computation modes to combine.
                            Options: 
                            - 'prob': max probability confidence
                            - 'stability': distribution stability (1 - L1/2)
                            - 'motion': motion confidence based on predicted noise magnitude
                            Default: ['prob', 'stability']
                            Multiple modes are combined using geometric mean.
            save_motion_confidence_stats: If True, save per-timestep per-molecule top-k
                motion confidence values to a JSON file. Includes motion confidence scores,
                epsilon norms, and statistics (mean, std) of predicted noise magnitude.
            motion_confidence_stats_save_path: Output path for motion confidence stats JSON.
                If None, a timestamped filename is created in project root.
            save_motion_mechanism_probe: Record passive per-atom Motion scores,
                predicted clean positions, noise-free DDIM drift, realized step
                displacement, and transition masks. This is diagnostic-only and
                does not add Motion to ``confidence_modes``.
            commit_count_mode: ``legacy_absolute`` preserves the historical
                TargetDiff absolute-increment draw and forced-positive request.
                ``conditional_hazard`` conditions each draw on the atom having
                remained uncommitted and permits a zero request, matching IPDiff.
        """
        # Set default confidence modes
        if confidence_modes is None:
            confidence_modes = ['prob', 'stability']
        else:
            # Validate to avoid silent fallbacks/mismatches (e.g., deprecated 'attention')
            allowed_modes = {
                'prob',
                'stability',
                'motion',  # Motion stability confidence based on predicted noise magnitude
            }
            unknown_modes = set(confidence_modes) - allowed_modes
            if len(unknown_modes) > 0:
                raise ValueError(
                    f"Unknown confidence_modes={sorted(unknown_modes)}. "
                    f"Supported: {sorted(allowed_modes)}"
                )   

        allowed_motion_metrics = {'legacy_residual', 'solver_mean_step'}
        if motion_metric not in allowed_motion_metrics:
            raise ValueError(
                f"Unknown motion_metric={motion_metric!r}. Supported: "
                f"{sorted(allowed_motion_metrics)}"
            )
        if motion_schedule_scale not in {'none', 'logsnr'}:
            raise ValueError(
                "motion_schedule_scale must be 'none' or 'logsnr'"
            )
        motion_floor_policies = {
            'prob_floor_rerank',
            'prob_floor_motion_gate',
        }
        if motion_selection_policy not in {'legacy', *motion_floor_policies}:
            raise ValueError(
                "motion_selection_policy must be 'legacy', "
                "'prob_floor_rerank', or 'prob_floor_motion_gate'"
            )
        if motion_metric == 'solver_mean_step' and solver != 'ddim':
            raise ValueError(
                "motion_metric='solver_mean_step' requires solver='ddim'"
            )
        if motion_schedule_scale == 'logsnr' and motion_metric != 'solver_mean_step':
            raise ValueError(
                "motion_schedule_scale='logsnr' requires "
                "motion_metric='solver_mean_step'"
            )
        if motion_rank_weight < 0:
            raise ValueError("motion_rank_weight must be non-negative")
        resolved_motion_probability_floor = (
            float(threshold)
            if motion_probability_floor is None
            else float(motion_probability_floor)
        )
        if not 0.0 <= resolved_motion_probability_floor <= 1.0:
            raise ValueError("motion_probability_floor must be in [0, 1]")
        if motion_selection_policy in motion_floor_policies:
            if list(confidence_modes) != ['prob', 'motion']:
                raise ValueError(
                    f"{motion_selection_policy} requires "
                    "confidence_modes=['prob', 'motion']"
                )
            if apply_neighbor_smoothing:
                raise ValueError(
                    f"{motion_selection_policy} cannot be combined with "
                    "neighbor smoothing"
                )
            if (
                apply_clash_discount
                and motion_selection_policy != 'prob_floor_rerank'
            ):
                raise ValueError(
                    "Clash rank discount is supported only with "
                    "motion_selection_policy='prob_floor_rerank'"
                )
        if (
            motion_selection_policy == 'prob_floor_motion_gate'
            and motion_rank_weight != 1.0
        ):
            raise ValueError(
                "prob_floor_motion_gate requires motion_rank_weight=1.0 so its "
                "readiness boundary remains p * motion >= threshold^2"
            )
        if motion_late_relax_start is not None:
            if motion_selection_policy != 'prob_floor_motion_gate':
                raise ValueError(
                    "motion_late_relax_start requires "
                    "motion_selection_policy='prob_floor_motion_gate'"
                )
            if not 0.0 <= float(motion_late_relax_start) < 1.0:
                raise ValueError("motion_late_relax_start must be in [0, 1)")

        # Initialize motion confidence statistics collection
        motion_confidence_stats = None
        if save_motion_confidence_stats:
            if 'motion' not in confidence_modes:
                raise ValueError(
                    "save_motion_confidence_stats=True requires "
                    "'motion' in confidence_modes."
                )
            if motion_confidence_stats_save_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                motion_confidence_stats_save_path = f"motion_confidence_stats_{timestamp}.json"
            if not os.path.isabs(motion_confidence_stats_save_path):
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(os.path.dirname(current_file_dir))
                motion_confidence_stats_save_path = os.path.join(project_root, motion_confidence_stats_save_path)
            motion_confidence_stats = []

        if save_motion_mechanism_probe and solver != 'ddim':
            raise ValueError(
                "save_motion_mechanism_probe=True currently supports solver='ddim' only."
            )
        motion_mechanism_probe = [] if save_motion_mechanism_probe else None
        
        # Initialize stability confidence statistics collection
        stability_confidence_stats = None
        if save_stability_confidence_stats:
            if 'stability' not in confidence_modes:
                raise ValueError(
                    "save_stability_confidence_stats=True requires "
                    "'stability' in confidence_modes."
                )
            if stability_confidence_stats_save_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                stability_confidence_stats_save_path = f"stability_confidence_stats_{timestamp}.json"
            if not os.path.isabs(stability_confidence_stats_save_path):
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(os.path.dirname(current_file_dir))
                stability_confidence_stats_save_path = os.path.join(project_root, stability_confidence_stats_save_path)
            stability_confidence_stats = []
        
        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        # Track previous probability distribution for stability confidence
        previous_prob_distribution = None

        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)

        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v

        # Setup timesteps via the schedule-aware helper. For schedule='uniform'
        # this produces a bit-identical tensor to the previous inline code
        # (preserves Success Criterion 3 in ROADMAP.md). For schedule='coupling_aware'
        # it uses the importance density from RESEARCH.md Section 3.2.
        timesteps = self._build_sampling_timesteps(
            num_steps, schedule=schedule, beta=beta
        )
        num_steps = int(timesteps.numel())  # in case the helper truncated

        # Calculate the per-survivor draw probability for each sparse call.
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        transition_probability, force_positive_commit = (
            self._resolve_commit_probabilities(tau, commit_count_mode)
        )

        # Initialize tracking for transitioned atoms
        transitioned_v = torch.zeros_like(ligand_v, dtype=torch.long)  # Stores finalized atom types (indices)
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)

        # DPM-Solver++ buffers (only used when solver='dpm_solver_pp').
        # prev_pos0_from_e caches the previous step's x_0 prediction for
        # 2nd-order correction. prev_prev_timestep_graph caches the timestep
        # before the current one for computing h_prev / r ratio.
        prev_pos0_from_e = None
        prev_prev_timestep_graph = None

        # -- EMP-03 probe initialization (Phase 02.1 Stream B) ------------
        # When save_probe_data=True, capture per-step (n_j, epsilon_j) for the
        # n_j-epsilon_j correlation analysis (correlation_probe.py, Plan 02-04).
        # n_j = # atoms transitioning at step j; epsilon_j = max(1-c_prob) among
        # transitioning atoms. See scheme_B_complete_proof.md Part 2 lines 97-155
        # and RESEARCH.md Section "DNDM Probe Instrumentation" (lines 472-556).
        # Default (save_probe_data=False) is bit-reproducible with pre-Phase-02.1
        # runs -- the probe guard (`if probe_data is not None`) adds zero overhead.
        if save_probe_data:
            if 'prob' not in confidence_modes:
                raise ValueError(
                    "save_probe_data=True requires 'prob' in confidence_modes, "
                    f"got {confidence_modes!r}. Probability confidence is required "
                    "probe reads confidence_components['prob'] to compute "
                    "epsilon_j = max(1 - c_prob); this key is only populated "
                    "when 'prob' in confidence_modes."
                )
            probe_data = []
            prev_has_transitioned = torch.zeros_like(has_transitioned)
        else:
            probe_data = None
            prev_has_transitioned = None
        # -- end probe init -----------------------------------------------

        # Main sampling loop
        for step_idx, t in enumerate(tqdm(timesteps, desc='sampling with threshold', total=len(timesteps))):
            t_scalar = int(t.item())
            # Schedule-agnostic prev_t_scalar: use the adjacent timestep in the
            # DESCENDING tensor. Works for both uniform (timesteps[i+1] = t_i - stride)
            # and coupling_aware (non-uniform spacing). Per RESEARCH.md Section 1 item 4.
            if step_idx + 1 < len(timesteps):
                prev_t_scalar = int(timesteps[step_idx + 1].item())
            else:
                prev_t_scalar = 0
            is_final_step = (t_scalar == 0)
            
            t_graph = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            
            # Use transitioned values for transitioned atoms, noisy ligand_v for others
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            # Model inference
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t_graph,
                return_attention=False
            )

            # Position update: branch on solver choice
            if solver == 'ddim':
                needs_ddim_diagnostics = (
                    save_motion_mechanism_probe
                    or (
                        'motion' in confidence_modes
                        and motion_metric == 'solver_mean_step'
                    )
                )
                ddim_output = self.ddim_step(
                    model_output=preds,
                    time_step=t_graph,
                    prev_timestep=prev_timestep,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                    eta=eta,
                    return_diagnostics=needs_ddim_diagnostics,
                )
                if needs_ddim_diagnostics:
                    pos0_from_e, pos, ddim_mean, ddim_std = ddim_output
                else:
                    pos0_from_e, pos = ddim_output
            elif solver == 'dpm_solver':
                # Plan 02.1-01 Stream A1: 1-order plain DPM-Solver (epsilon-param).
                # Mathematically equivalent to DDIM eta=0 and to 1-order
                # DPM-Solver++ first-step fallback. Provided as a distinct
                # solver option for Stream A bisection.
                pos0_from_e = preds['pred_ligand_pos']
                pos = self._dpm_solver_step(
                    pos0_from_e=pos0_from_e,
                    time_step=t_graph,
                    prev_timestep=prev_timestep,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                )
                # 1-order: no buffer maintenance needed (unlike dpm_solver_pp's
                # prev_pos0_from_e for 2nd-order D_1 correction).
            elif solver == 'dpm_solver_pp':
                # C0 model predicts x_0 directly
                pos0_from_e = preds['pred_ligand_pos']
                pos = self._dpm_solver_pp_step(
                    pos0_from_e=pos0_from_e,
                    prev_pos0_from_e=prev_pos0_from_e,
                    time_step=t_graph,
                    prev_timestep=prev_timestep,
                    prev_prev_timestep=prev_prev_timestep_graph,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                )
                # Cache for next step's 2nd-order correction
                prev_pos0_from_e = pos0_from_e.clone()
                prev_prev_timestep_graph = t_graph.clone()
            elif solver == 'dpm_solver_pp_2s':
                # Plan 02.2: DPM-Solver++(2S) singlestep midpoint variant
                # (Lu et al. 2022 Algorithm 1, r_i = 0.5).
                # Gate policy A (D-09): midpoint NFE uses FROZEN current_input_v;
                # has_transitioned is NOT read or modified between the two NFEs.
                # NO multistep buffer (unlike 2M); 2nd-order info comes from the
                # midpoint NFE INSIDE this step.
                pos0_current = preds['pred_ligand_pos']

                if self._is_tiny_h(t_scalar, prev_t_scalar, tol=1e-6):
                    # D-11 tiny-h fallback: 1st-order DDIM-bit-id step.
                    # Skips the second NFE when adjacent integer timesteps have
                    # a numerically negligible lambda-space gap.
                    pos = self._dpm_solver_step(
                        pos0_from_e=pos0_current,
                        time_step=t_graph,
                        prev_timestep=prev_timestep,
                        batch_ligand=batch_ligand,
                        ligand_pos=ligand_pos,
                    )
                    pos0_from_e = pos0_current
                else:
                    # Stage 2: compute midpoint timestep s_i in lambda-space
                    s_i_scalar, _, _ = self._compute_midpoint_timestep(
                        t_scalar=t_scalar, prev_t_scalar=prev_t_scalar,
                    )
                    # Stage 3: intermediate state x_{s_i} via 1st-order partial step
                    x_s_i = self._dpm_2s_midpoint_state(
                        pos0_current=pos0_current,
                        ligand_pos=ligand_pos,
                        t_scalar=t_scalar,
                        s_i_scalar=s_i_scalar,
                        batch_ligand=batch_ligand,
                    )
                    # Stage 4: SECOND NFE at midpoint with FROZEN atom types
                    # (gate policy A per D-09/D-10: same current_input_v as primary)
                    s_i_graph = torch.full_like(t_graph, s_i_scalar)
                    preds_mid = self(
                        protein_pos=protein_pos,
                        protein_v=protein_v,
                        batch_protein=batch_protein,
                        init_ligand_pos=x_s_i,
                        init_ligand_v=current_input_v,  # FROZEN (policy A)
                        batch_ligand=batch_ligand,
                        time_step=s_i_graph,
                        return_attention=False,
                    )
                    pos0_midpoint = preds_mid['pred_ligand_pos']
                    # Stage 5: final 2S update combining both predictions
                    pos = self._dpm_solver_pp_2s_step(
                        pos0_current=pos0_current,
                        pos0_midpoint=pos0_midpoint,
                        time_step=t_graph,
                        prev_timestep=prev_timestep,
                        batch_ligand=batch_ligand,
                        ligand_pos=ligand_pos,
                    )
                    pos0_from_e = pos0_current
                # 2S is singlestep: NO prev_pos0_from_e or prev_prev_timestep_graph
                # buffer maintenance (those are 2M-only state).
            else:
                raise ValueError(
                    f"Unknown solver {solver!r}. "
                    f"Expected 'ddim', 'dpm_solver', 'dpm_solver_pp', or "
                    f"'dpm_solver_pp_2s'."
                )

            # ===== Compute pred_epsilon for motion confidence =====
            # For motion confidence, we need to extract the predicted noise (epsilon)
            # from the diffusion forward process: x_t = √(α_t) * x_0 + √(1 - α_t) * ε
            # Rearranging: ε = (x_t - √(α_t) * x_0) / √(1 - α_t)
            
            # Get alpha_prod_t (cumulative product of alphas) for current timestep
            alpha_prod_t = self.alphas_cumprod.index_select(0, t_graph)  # Shape: [num_graphs]
            alpha_prod_t_expanded = alpha_prod_t[batch_ligand]  # Shape: [num_atoms]
            beta_prod_t_expanded = 1 - alpha_prod_t_expanded  # β_t = 1 - α_t
            
            # Compute predicted epsilon: ε = (x_t - √(α_t) * x_0) / √(1 - α_t)
            # - ligand_pos: current noisy position x_t
            # - pos0_from_e: predicted clean position x_0
            # - pred_epsilon: estimated noise ε that was added in forward process
            pred_epsilon = (
                ligand_pos - alpha_prod_t_expanded.unsqueeze(-1) ** 0.5 * pos0_from_e
            ) / (beta_prod_t_expanded.unsqueeze(-1) ** 0.5 + 1e-8)  # Add epsilon to avoid division by zero
            # Shape: [num_atoms, 3]
            
            # ===== Dynamic Confidence-based DNDM step =====
            v0_from_e = preds['pred_ligand_v']
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            prob_ligand_v = torch.exp(log_ligand_v_recon)
            
            # Compute confidence from multiple sources
            confidence_components = {}
            
            if 'prob' in confidence_modes:
                confidence_components['prob'] = self._compute_prob_confidence(prob_ligand_v)
            
            if 'stability' in confidence_modes:
                if previous_prob_distribution is None:
                    # First step: use uniform distribution as "previous"
                    num_classes = prob_ligand_v.shape[-1]
                    uniform_dist = torch.ones_like(prob_ligand_v) / num_classes
                    stability_conf = self._compute_stability_confidence(prob_ligand_v, uniform_dist)
                else:
                    stability_conf = self._compute_stability_confidence(prob_ligand_v, previous_prob_distribution)
                confidence_components['stability'] = stability_conf
            
            # Motion can either reproduce the historical residual proxy or use
            # the actual noise-free DDIM t->s displacement.  The latter uses an
            # already-computed solver quantity and adds no denoiser call.
            if 'motion' in confidence_modes or save_motion_mechanism_probe:
                if motion_metric == 'solver_mean_step':
                    solver_mean_displacement = ddim_mean - ligand_pos
                    motion_schedule_divisor = self._motion_schedule_divisor(
                        self.alphas_cumprod,
                        t_graph,
                        prev_timestep,
                        batch_ligand,
                        mode=motion_schedule_scale,
                    )
                    motion_conf = self._motion_confidence_from_displacement(
                        solver_mean_displacement,
                        temperature=motion_temperature,
                        schedule_divisor=motion_schedule_divisor,
                    )
                    motion_distance = torch.linalg.vector_norm(
                        solver_mean_displacement, ord=2, dim=-1
                    ) / motion_schedule_divisor
                else:
                    motion_conf = self._compute_motion_confidence(
                        pred_epsilon=pred_epsilon,
                        beta_prod_t=beta_prod_t_expanded,
                        temperature=motion_temperature
                    )
                    motion_distance = torch.linalg.vector_norm(
                        pred_epsilon
                        * torch.sqrt(beta_prod_t_expanded).unsqueeze(-1),
                        ord=2,
                        dim=-1,
                    )
                motion_conf = self._apply_motion_late_relaxation(
                    motion_conf,
                    step_idx=step_idx,
                    num_steps=num_steps,
                    relax_start=motion_late_relax_start,
                )
            if 'motion' in confidence_modes:
                confidence_components['motion'] = motion_conf
            # Combine all confidence scores using geometric mean
            confidence_scores = self._combine_confidences(confidence_components)

            # ==================================================================
            # Physics-Guided Confidence Refinement
            # Order: 1. Clash Discount -> 2. Neighbor Smoothing -> 3. Arithmetic Fusion
            # ==================================================================
            
            # --- Step 1: Clash Discount (First Priority) ---
            # Penalize atoms that violate physical constraints (steric clashes).
            clash_discount = torch.ones_like(confidence_scores)
            if apply_clash_discount:
                discount_factor = self._compute_clash_discount(
                    ligand_pos=ligand_pos,
                    protein_pos=protein_pos,
                    batch_ligand=batch_ligand,
                    batch_protein=batch_protein,
                    ligand_clash_threshold=ligand_clash_threshold,
                    protein_clash_threshold=protein_clash_threshold,
                    clash_sigmoid_slope=clash_sigmoid_slope
                )
                clash_discount = discount_factor
                
                # discount_factor = self._compute_clash_discount_ligand_only(
                #     ligand_pos=ligand_pos,
                #     batch_ligand=batch_ligand,
                #     ligand_clash_threshold=ligand_clash_threshold,
                # )
                
                # Apply hard penalty: confidence * discount
                confidence_scores = confidence_scores * discount_factor

            # --- Step 2: Neighbor Smoothing (Second Priority) ---
            # Leverage spatial consistency.
            if apply_neighbor_smoothing:
                # Calculate neighbor confidence using the already discounted scores
                neighbor_conf = self._compute_spatial_neighbor_confidence(
                    ligand_pos=ligand_pos,
                    current_confidence=confidence_scores,
                    has_transitioned=has_transitioned,
                    batch_ligand=batch_ligand,
                    sigma=smoothing_sigma
                )
                
                # --- Step 3: Arithmetic Mean Fusion ---
                # Combine self-confidence with neighbor-confidence.
                # Only update atoms that have NOT transitioned yet.
                mask_update = ~has_transitioned
                
                # Arithmetic Mean: w * self + (1-w) * neighbor
                confidence_scores[mask_update] = (
                    (1.0 - neighbor_smoothing_weight) * confidence_scores[mask_update] + 
                    neighbor_smoothing_weight * neighbor_conf[mask_update]
                )
            
            # Update previous_prob_distribution for next iteration
            previous_prob_distribution = prob_ligand_v.detach().clone()
            
            # Sample v_0_pred using gumbel or argmax
            if use_gumbel:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
                v_0_pred = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
            else:
                v_0_pred = log_ligand_v_recon.argmax(dim=-1)
            
            # Track which atoms should transition at this step
            should_transition_now = torch.zeros_like(has_transitioned)

            
            # Per-timestep motion confidence stats
            timestep_motion_stats = None
            if motion_confidence_stats is not None:
                timestep_motion_stats = {
                    't': t_scalar,
                    'motion_late_relax_start': motion_late_relax_start,
                    'motion_late_relax_weight': (
                        self._motion_late_relaxation_weight(
                            step_idx, num_steps, motion_late_relax_start
                        )
                    ),
                    'molecules': {},
                }
            
            # Per-timestep stability confidence stats
            timestep_stability_stats = None
            if stability_confidence_stats is not None:
                timestep_stability_stats = {'t': t_scalar, 'molecules': {}}
            
            # Process each molecule separately (molecule graph level)
            for graph_idx in range(num_graphs):
                # Get atoms belonging to this molecule
                molecule_mask = (batch_ligand == graph_idx)
                molecule_indices = torch.where(molecule_mask)[0]
                
                # Get atoms that haven't transitioned yet in this molecule
                not_transitioned_mask = ~has_transitioned[molecule_mask]
                available_indices = molecule_indices[not_transitioned_mask]
                num_remaining = len(available_indices)
                
                if num_remaining == 0:
                    if (
                        quota_tensor is not None
                        and int(quota_tensor[graph_idx, step_idx].item()) != 0
                    ):
                        raise RuntimeError(
                            f"Graph {graph_idx}, call {step_idx + 1}: nonzero quota "
                            "after every atom was committed"
                        )
                    continue

                # Sample k: number of atoms to attempt updating at this step
                if is_final_step:
                    k = num_remaining
                else:
                    remaining_steps = len(timesteps) - step_idx
                    if remaining_steps > 1:
                        p = transition_probability[step_idx].item()
                        if force_positive_commit:
                            # Historical path is kept verbatim for reproducibility.
                            k = torch.binomial(
                                torch.tensor(num_remaining, dtype=torch.float32, device=ligand_v.device),
                                torch.tensor(p, dtype=torch.float32, device=ligand_v.device),
                            ).long().item()
                            k = max(1, min(k, num_remaining))  # Ensure at least 1 and at most all remaining
                        else:
                            k = self._sample_commit_count(
                                num_remaining, p, ligand_v.device
                            )
                    else:
                        # Second to last step: try to update all remaining atoms
                        k = num_remaining


                # Save top-k motion confidence statistics
                if timestep_motion_stats is not None:
                    # Get motion confidence for available atoms
                    available_motion_conf = motion_conf[available_indices]
                    
                    # Get epsilon norms for available atoms
                    epsilon_norms = torch.norm(pred_epsilon[available_indices], p=2, dim=-1)
                    
                    # Select top-k by motion confidence
                    if k >= num_remaining:
                        top_k_motion_values = available_motion_conf
                        top_k_epsilon_norms = epsilon_norms
                        top_k_atom_indices = available_indices
                    else:
                        top_k_motion_values, top_k_local_indices = torch.topk(available_motion_conf, k=k)
                        top_k_epsilon_norms = epsilon_norms[top_k_local_indices]
                        top_k_atom_indices = available_indices[top_k_local_indices]
                    
                    # Compute statistics for all available atoms
                    mean_epsilon_norm = epsilon_norms.mean().item()
                    std_epsilon_norm = epsilon_norms.std().item() if len(epsilon_norms) > 1 else 0.0
                    
                    timestep_motion_stats['molecules'][f'mol_{graph_idx}'] = {
                        'num_to_transition': int(k),
                        'top_k_motion_confidences': top_k_motion_values.detach().cpu().tolist(),
                        'top_k_epsilon_norms': top_k_epsilon_norms.detach().cpu().tolist(),
                        'top_k_atom_indices': top_k_atom_indices.detach().cpu().tolist(),
                        'num_available_atoms': int(num_remaining),
                        'mean_epsilon_norm': float(mean_epsilon_norm),
                        'std_epsilon_norm': float(std_epsilon_norm),
                    }

                # Save top-k stability confidence statistics
                if timestep_stability_stats is not None:
                    # Get stability confidence for available atoms
                    available_stability_conf = stability_conf[available_indices]
                    available_combined = confidence_scores[available_indices]
                    
                    # Select top-k by combined confidence (mode1 selection strategy)
                    if k >= num_remaining:
                        top_k_stability_values = available_stability_conf
                        top_k_combined_values = available_combined
                        top_k_atom_indices = available_indices
                    else:
                        top_k_combined_values, top_k_local_indices = torch.topk(available_combined, k=k)
                        top_k_atom_indices = available_indices[top_k_local_indices]
                        top_k_stability_values = available_stability_conf[top_k_local_indices]
                    
                    # Compute statistics for all available atoms
                    mean_stability = available_stability_conf.mean().item()
                    std_stability = available_stability_conf.std().item() if len(available_stability_conf) > 1 else 0.0
                    
                    timestep_stability_stats['molecules'][f'mol_{graph_idx}'] = {
                        'num_to_transition': int(k),
                        'top_k_stability_confidences': top_k_stability_values.detach().cpu().tolist(),
                        'top_k_combined_confidences': top_k_combined_values.detach().cpu().tolist(),
                        'top_k_atom_indices': top_k_atom_indices.detach().cpu().tolist(),
                        'num_available_atoms': int(num_remaining),
                        'mean_stability': float(mean_stability),
                        'std_stability': float(std_stability),
                        'selection_mode': 'combined_topk',
                    }
                if is_final_step:
                    atoms_to_consider = available_indices
                    atoms_to_transition = atoms_to_consider
                elif motion_selection_policy in motion_floor_policies:
                    atoms_to_transition = self._select_motion_rerank_candidates(
                        available_indices=available_indices,
                        probability_confidence=confidence_components['prob'],
                        motion_confidence=motion_conf,
                        k=k,
                        probability_floor=resolved_motion_probability_floor,
                        motion_rank_weight=motion_rank_weight,
                        rank_score_floor=(
                            float(threshold) ** 2
                            if motion_selection_policy
                            == 'prob_floor_motion_gate'
                            else None
                        ),
                        clash_rank_discount=(
                            clash_discount if apply_clash_discount else None
                        ),
                    )
                    atoms_to_consider = atoms_to_transition
                else:
                    # Rank by combined confidence, then threshold that same score.
                    available_confidence = confidence_scores[available_indices]
                    if k >= num_remaining:
                        atoms_to_consider = available_indices
                    else:
                        _, top_k_local_indices = torch.topk(
                            available_confidence, k=k
                        )
                        atoms_to_consider = available_indices[top_k_local_indices]

                    confidence_mask = (
                        confidence_scores[atoms_to_consider] >= threshold
                    )
                    atoms_to_transition = atoms_to_consider[confidence_mask]

                if timestep_motion_stats is not None:
                    probability_eligible = None
                    motion_gate_eligible = None
                    if 'prob' in confidence_components:
                        available_probability = confidence_components['prob'][
                            available_indices
                        ]
                        probability_mask = (
                            available_probability
                            >= resolved_motion_probability_floor
                        )
                        probability_eligible = int(probability_mask.sum().item())
                        if motion_selection_policy == 'prob_floor_motion_gate':
                            available_rank_score = (
                                available_probability
                                * motion_conf[available_indices]
                            )
                            gate_mask = probability_mask & (
                                available_rank_score >= float(threshold) ** 2
                            )
                            motion_gate_eligible = int(gate_mask.sum().item())

                    if quota_tensor is not None:
                        selection_mode = 'probability_matched_quota'
                    elif motion_selection_policy == 'prob_floor_motion_gate':
                        selection_mode = 'probability_floor_then_motion_gate'
                    elif motion_selection_policy == 'prob_floor_rerank':
                        selection_mode = (
                            'probability_floor_then_motion_clash_rerank'
                            if apply_clash_discount
                            else 'probability_floor_then_motion_rerank'
                        )
                    else:
                        selection_mode = 'combined_topk_then_threshold'

                    timestep_motion_stats['molecules'][
                        f'mol_{graph_idx}'
                    ].update({
                        'is_final_step': bool(is_final_step),
                        'num_requested': int(k),
                        'num_considered': int(atoms_to_consider.numel()),
                        'num_committed': int(atoms_to_transition.numel()),
                        'considered_atom_indices': (
                            atoms_to_consider.detach().cpu().tolist()
                        ),
                        'committed_atom_indices': (
                            atoms_to_transition.detach().cpu().tolist()
                        ),
                        'committed_motion_confidences': (
                            motion_conf[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'committed_motion_distances': (
                            motion_distance[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'committed_clash_rank_discounts': (
                            clash_discount[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'num_probability_eligible': probability_eligible,
                        'num_motion_gate_eligible': motion_gate_eligible,
                        'motion_metric': motion_metric,
                        'motion_schedule_scale': motion_schedule_scale,
                        'motion_selection_policy': motion_selection_policy,
                        'motion_probability_floor': (
                            resolved_motion_probability_floor
                        ),
                        'motion_rank_weight': float(motion_rank_weight),
                        'motion_late_relax_start': motion_late_relax_start,
                        'commit_count_mode': commit_count_mode,
                        'selection_mode': selection_mode,
                    })
                
                should_transition_now[atoms_to_transition] = True

            # Update transitioned_v: atoms transitioning now get their v_0_pred value
            transitioned_v_new = transitioned_v.clone()
            transitioned_v_new[should_transition_now] = v_0_pred[should_transition_now]

            # Update has_transitioned mask
            has_transitioned_new = has_transitioned | should_transition_now

            # v_updated: the state for next step
            # - Atoms that have transitioned (including now): use their finalized value
            # - Atoms that haven't transitioned: keep their noisy state
            v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)

            # v_0_estimate: current best estimate of x_0
            # - For already transitioned atoms: use their finalized value
            # - For not-yet-transitioned atoms: use current model prediction
            v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred)

            # The probe record is emitted after v_0_estimate is formed so that
            # element-aware downstream diagnostics (PoseBusters intermolecular
            # modules) can pair each pred_x0_abs snapshot with the exact mixed
            # predicted-clean type the sampler used at this call. The state
            # variables read below (has_transitioned, transitioned_v) are still
            # the pre-call values; they are only rebound further down.
            if motion_mechanism_probe is not None:
                actual_next_pos = pos0_from_e if is_final_step else pos
                # Store absolute coordinates for post-commit geometry diagnostics.
                # The sampler operates in a protein-centered frame, whereas the
                # ProteinLigandData object retained in the result bundle uses the
                # original pocket frame.  Adding the graph offset here lets the
                # downstream analysis compare ligand and pocket coordinates
                # directly without reconstructing per-batch centering state.
                if torch.is_tensor(offset):
                    ligand_probe_offset = offset[batch_ligand]
                else:
                    ligand_probe_offset = 0.0
                motion_mechanism_probe.append({
                    'step_idx': int(step_idx),
                    't': int(t_scalar),
                    's': int(prev_t_scalar),
                    'is_final': bool(is_final_step),
                    'sigma': ddim_std.detach().cpu(),
                    'current_input_v': current_input_v.detach().cpu(),
                    # Mixed predicted-clean type used for element-aware
                    # intermediate diagnostics: committed atoms keep their
                    # fixed type, uncommitted atoms use this call's sampled
                    # v_0_pred (Gumbel draw included). Never recompute this by
                    # argmax during analysis.
                    'v_0_estimate': v_0_estimate.detach().cpu(),
                    'probability_confidence': confidence_components[
                        'prob'
                    ].detach().cpu(),
                    'motion_confidence': motion_conf.detach().cpu(),
                    'clash_discount': clash_discount.detach().cpu(),
                    'selection_confidence': confidence_scores.detach().cpu(),
                    'pred_x0': pos0_from_e.detach().cpu(),
                    'current_pos': (
                        ligand_pos + ligand_probe_offset
                    ).detach().cpu(),
                    'pred_x0_abs': (
                        pos0_from_e + ligand_probe_offset
                    ).detach().cpu(),
                    'drift_norm': torch.norm(
                        ddim_mean - ligand_pos, p=2, dim=-1
                    ).detach().cpu(),
                    'realized_step_norm': torch.norm(
                        actual_next_pos - ligand_pos, p=2, dim=-1
                    ).detach().cpu(),
                    'available_before': (~has_transitioned).detach().cpu(),
                    'transition_now': should_transition_now.detach().cpu(),
                })

            if motion_confidence_stats is not None:
                motion_confidence_stats.append(timestep_motion_stats)

            if stability_confidence_stats is not None:
                stability_confidence_stats.append(timestep_stability_stats)

            # Update states for next iteration
            transitioned_v = transitioned_v_new
            has_transitioned = has_transitioned_new
            # ===== End of dynamic confidence-based DNDM step =====

            # -- EMP-03 probe per-step log (Phase 02.1 Stream B) ----------
            # Captures per-step n_j (atoms transitioning at step j) and
            # epsilon_j (max uncertainty among transitioning atoms). See
            # scheme_B_complete_proof.md Part 2 for the theory connecting
            # these to D_TV < (3*n_j-1)/2 * epsilon_j.
            # CRITICAL: reads has_transitioned POST-update (line above).
            # Per RESEARCH.md Pitfall 3: if read PRE-update, the t=0 final
            # force-transition would be missed.
            if probe_data is not None:
                new_transitions = has_transitioned & ~prev_has_transitioned
                n_j = int(new_transitions.sum().item())
                if n_j > 0:
                    # epsilon_j = max_{i in transitioning} (1 - c_prob_i).
                    # Use confidence_components['prob'] from line 2444 -- NOT
                    # confidence_scores (combined metric). Theory wants raw prob.
                    c_prob_transitioning = confidence_components['prob'][new_transitions]
                    epsilon_j = float((1.0 - c_prob_transitioning).max().item())
                else:
                    epsilon_j = 0.0  # convention; parse_probe_data filters n_j==0
                probe_data.append({'step': int(t_scalar), 'n_j': n_j, 'epsilon_j': epsilon_j})
                prev_has_transitioned = has_transitioned.clone()
            # -- end probe log --------------------------------------------
            
            # Finalization at t=0
            if is_final_step:
                ligand_pos = pos0_from_e
                ligand_v = v_0_estimate
            else:
                ligand_pos = pos
                ligand_v = v_updated
            
            # Save trajectories (add back offset)
            pos_traj.append((ligand_pos + offset[batch_ligand]).clone().cpu())
            v_traj.append(ligand_v.clone().cpu())
            
            pos_0_traj.append((pos0_from_e + offset[batch_ligand]).clone().cpu())
            v_0_traj.append(v_0_estimate.clone().cpu())
            
            if is_final_step:
                break
        
        ligand_pos = ligand_pos + offset[batch_ligand]

        
        if motion_confidence_stats is not None:
            with open(motion_confidence_stats_save_path, 'w') as f:
                json.dump(motion_confidence_stats, f, indent=2)
            print(f"Motion confidence statistics saved to {motion_confidence_stats_save_path}")
        
        if stability_confidence_stats is not None:
            with open(stability_confidence_stats_save_path, 'w') as f:
                json.dump(stability_confidence_stats, f, indent=2)
            print(f"Stability confidence statistics saved to {stability_confidence_stats_save_path}")

        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'pos_0_traj': pos_0_traj,
            'v_0_traj': v_0_traj,
            # EMP-03 probe (Phase 02.1 Stream B): None when save_probe_data=False
            # to preserve bit-reproducibility of the returned dict structure.
            'probe_data': probe_data,
            'motion_mechanism_probe': motion_mechanism_probe,
        }
    
    
    
def extract(coef, t, batch):
    out = coef[t][batch]
    return out.unsqueeze(-1)
