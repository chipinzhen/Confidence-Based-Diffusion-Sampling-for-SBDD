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
    return sample_index


def log_1_min_a(a):
    return np.log(1 - np.exp(a) + 1e-40)


def log_add_exp(a, b):
    maximum = torch.max(a, b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))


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

        self.sample_time_method = config.sample_time_method  # ['importance', 'symmetric']

        if config.beta_schedule == 'cosine':
            alphas = cosine_beta_schedule(config.num_diffusion_timesteps, config.pos_beta_s) ** 2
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

        self.sqrt_alphas_cumprod = to_torch_const(np.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = to_torch_const(np.sqrt(1. - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod - 1))

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.posterior_mean_c0_coef = to_torch_const(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.posterior_mean_ct_coef = to_torch_const(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

        self.posterior_var = to_torch_const(posterior_variance)
        self.posterior_logvar = to_torch_const(np.log(np.append(self.posterior_var[1], self.posterior_var[1:])))

        k_t = np.sqrt(alphas_cumprod) * (1 - np.sqrt(alphas_cumprod))
        self.k_t = to_torch_const(k_t)

        if config.v_beta_schedule == 'cosine':
            alphas_v = cosine_beta_schedule(self.num_timesteps, config.v_beta_s)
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

        self.hidden_dim = config.hidden_dim
        self.num_classes = ligand_atom_feature_dim
        if self.config.node_indicator:
            emb_dim = self.hidden_dim - 1
        else:
            emb_dim = self.hidden_dim

        self.protein_atom_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        self.center_pos_mode = config.center_pos_mode  # ['none', 'protein']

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

        self.cond_dim = config.cond_dim
        self.emb_mlp = nn.Linear(emb_dim + self.cond_dim, emb_dim)

        self.shift_t_mlp_pos = nn.Sequential(nn.Linear(self.cond_dim + 1, 3))

    def forward(self, protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v, batch_ligand, time_step=None, return_all=False, fix_x=False, hbap_protein_prev=None, hbap_ligand_prev=None, hbap_protein=None, hbap_ligand=None):

        batch_size = batch_protein.max().item() + 1
        init_ligand_v = F.one_hot(init_ligand_v, self.num_classes).float()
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
        if hbap_protein is None:
            hbap_protein = torch.zeros([h_protein.shape[0], self.cond_dim]).to(h_protein.device)
        if hbap_ligand is None:
            hbap_ligand = torch.zeros([init_ligand_h.shape[0], self.cond_dim]).to(init_ligand_h.device)

        h_protein = self.emb_mlp(torch.cat([h_protein, hbap_protein], dim=1))
        init_ligand_h = self.emb_mlp(torch.cat([init_ligand_h, hbap_ligand], dim=1))

        if self.config.node_indicator:
            h_protein = torch.cat([h_protein, torch.zeros(len(h_protein), 1).to(h_protein)], -1)
            init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(h_protein)], -1)

        h_all, pos_all, batch_all, mask_ligand, _ =compose_context(
            h_protein=h_protein,
            h_ligand=init_ligand_h,
            pos_protein=protein_pos,
            pos_ligand=init_ligand_pos,
            batch_protein=batch_protein,
            batch_ligand=batch_ligand,
        )

        outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all, return_all=return_all, fix_x=fix_x)
        final_pos, final_h = outputs['x'], outputs['h']
        final_ligand_pos, final_ligand_h = final_pos[mask_ligand], final_h[mask_ligand]
        final_ligand_v = self.v_inference(final_ligand_h)

        preds = {
            'pred_ligand_pos': final_ligand_pos,
            'pred_ligand_v': final_ligand_v,
            'final_h': final_h,
            'final_ligand_h': final_ligand_h
        }
        if return_all:
            final_all_pos, final_all_h = outputs['all_x'], outputs['all_h']
            final_all_ligand_pos = [pos[mask_ligand] for pos in final_all_pos]
            final_all_ligand_v = [self.v_inference(h[mask_ligand]) for h in final_all_h]
            preds.update({
                'layer_pred_ligand_pos': final_all_ligand_pos,
                'layer_pred_ligand_v': final_all_ligand_v
            })
        return preds

    def q_v_pred_one_timestep(self, log_vt_1, t, batch):
        log_alpha_t = extract(self.log_alphas_v, t, batch)
        log_1_min_alpha_t = extract(self.log_one_minus_alphas_v, t, batch)

        log_probs = log_add_exp(
            log_vt_1 + log_alpha_t,
            log_1_min_alpha_t - np.log(self.num_classes)
        )
        return log_probs

    def q_v_pred(self, log_v0, t, batch):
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

    def q_v_posterior(self, log_v0, log_vt, t, batch):
        t_minus_1 = t - 1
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

    def q_pos_posterior(self, x0, xt, t, t_minus1, batch, shift=None, shift_minus1=None):
        pos_model_mean = extract(self.posterior_mean_c0_coef, t, batch) * x0

        # Training and the terminal posterior use the standard DDPM mean.
        if t_minus1 is None:
            return pos_model_mean + \
                   extract(self.posterior_mean_ct_coef, t, batch) * xt

        # ``shift`` and ``shift_minus1`` are raw interaction vectors.  Their
        # cumulative coordinate displacements are k_t * shift at each end of
        # the reverse step.  Either endpoint may legitimately be absent: in
        # particular, the first shifted step has no current displacement yet,
        # but must still add the target displacement.
        xt_without_shift = xt
        if shift is not None:
            xt_without_shift = xt_without_shift - \
                               extract(self.k_t, t, batch) * shift

        pos_model_mean = pos_model_mean + \
                         extract(self.posterior_mean_ct_coef, t, batch) * xt_without_shift
        if shift_minus1 is not None:
            pos_model_mean = pos_model_mean + \
                             extract(self.k_t, t_minus1, batch) * shift_minus1
        return pos_model_mean

    def kl_pos_prior(self, pos0, batch):
        num_graphs = batch.max().item() + 1
        a_pos = extract(self.alphas_cumprod, [self.num_timesteps - 1] * num_graphs, batch)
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
        pos_true_mean = self.q_pos_posterior(x0=x0, xt=xt, t=t, t_minus1=None, batch=batch)
        kl_pos = normal_kl(pos_true_mean, pos_log_variance, pos_model_mean, pos_log_variance)
        kl_pos = kl_pos / np.log(2.)

        decoder_nll_pos = -log_normal(x0, means=pos_model_mean, log_scales=0.5 * pos_log_variance)
        assert kl_pos.shape == decoder_nll_pos.shape
        mask = (t == 0).float()[batch]
        loss_pos = scatter_mean(mask * decoder_nll_pos + (1. - mask) * kl_pos, batch, dim=0)
        return loss_pos

    def compute_v_Lt(self, log_v_model_prob, log_v0, log_v_true_prob, t, batch):
        kl_v = categorical_kl(log_v_true_prob, log_v_model_prob)
        decoder_nll_v = -log_categorical(log_v0, log_v_model_prob)
        assert kl_v.shape == decoder_nll_v.shape
        mask = (t == 0).float()[batch]
        loss_v = scatter_mean(mask * decoder_nll_v + (1. - mask) * kl_v, batch, dim=0)
        return loss_v

    def get_diffusion_loss(
            self, net_cond, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step=None
    ):
        num_graphs = batch_protein.max().item() + 1
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode=self.center_pos_mode)

        hbap_ligand = None
        hbap_protein = None
        if self.model_mean_type == 'noise':
            pass
        elif self.model_mean_type == 'C0':
            gt_protein_v = protein_v
            gt_protein_pos = protein_pos
            gt_ligand_v = ligand_v
            gt_ligand_pos = ligand_pos

            gt_lig_a_h = gt_ligand_v
            gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
            gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)

            hbap_ligand, hbap_protein = net_cond.extract_features(gt_ligand_pos, gt_protein_pos, gt_lig_a_h, gt_protein_a_h, gt_protein_r_h, batch_ligand, batch_protein)
        else:
            raise ValueError

        if time_step is None:
            time_step, pt = self.sample_time(num_graphs, protein_pos.device, self.sample_time_method)
        else:
            pt = torch.ones_like(time_step).float() / self.num_timesteps
        a = self.alphas_cumprod.index_select(0, time_step)

        k_t = self.k_t.index_select(0, time_step)

        k_t_pos = k_t[batch_ligand].unsqueeze(-1)

        a_pos = a[batch_ligand].unsqueeze(-1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()

        shift_cond_t = torch.cat([hbap_ligand, time_step[batch_ligand].unsqueeze(-1)], -1)
        shift_cond_t = self.shift_t_mlp_pos(shift_cond_t)
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise + k_t_pos * shift_cond_t
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step,

            hbap_protein=hbap_protein,
            hbap_ligand=hbap_ligand
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        pred_pos_noise = pred_ligand_pos - ligand_pos_perturbed

        if self.model_mean_type == 'C0':
            target, pred = ligand_pos, pred_ligand_pos
        elif self.model_mean_type == 'noise':
            target, pred = pos_noise, pred_pos_noise
        else:
            raise ValueError
        loss_pos = scatter_mean(((pred - target) ** 2).sum(-1), batch_ligand, dim=0)
        loss_pos = torch.mean(loss_pos)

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
            self, net_cond, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step, cond_dim=128
    ):
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein')
        assert (time_step == self.num_timesteps).all() or (time_step < self.num_timesteps).all()
        if (time_step == self.num_timesteps).all():
            kl_pos_prior = self.kl_pos_prior(ligand_pos, batch_ligand)
            log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
            kl_v_prior = self.kl_v_prior(log_ligand_v0, batch_ligand)
            return kl_pos_prior, kl_v_prior

        # perturb pos and v
        a = self.alphas_cumprod.index_select(0, time_step)
        a_pos = a[batch_ligand].unsqueeze(-1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        # IPDiff specific: Extract BapNet features using ground truth
        gt_ligand_v = ligand_v
        gt_protein_v = protein_v
        gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
        gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
        
        hbap_ligand, hbap_protein = net_cond.extract_features(
            ligand_pos, protein_pos, gt_ligand_v,
            gt_protein_a_h, gt_protein_r_h,
            batch_ligand, batch_protein
        )

        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step,
            
            hbap_protein=hbap_protein,
            hbap_ligand=hbap_ligand
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        if self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, t_minus1=None, batch=batch_ligand)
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
                         num_steps=None, center_pos_mode=None, pos_only=False, net_cond=None, cond_dim=128):

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1

        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v

        hbap_protein = torch.zeros([batch_protein.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        hbap_ligand = torch.zeros([batch_ligand.shape[0], cond_dim], dtype=torch.float).to(protein_v.device)
        time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        shift_cond_t = None

        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos.device)
            if i >= 1:
                t_minus1 = torch.full(size=(num_graphs,), fill_value=i - 1, dtype=torch.long, device=protein_pos.device)
            else:
                t_minus1 = None
            shift_cond_t_minus1 = (
                None
                if t_minus1 is None
                else self.shift_t_mlp_pos(
                    torch.cat(
                        [
                            hbap_ligand,
                            t_minus1[batch_ligand].unsqueeze(-1),
                        ],
                        dim=-1,
                    )
                )
            )
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t,

                hbap_protein=hbap_protein,
                hbap_ligand=hbap_ligand
            )
            if self.model_mean_type == 'noise':
                pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                current_shift_term = (
                    torch.zeros_like(ligand_pos)
                    if shift_cond_t is None
                    else extract(self.k_t, t, batch_ligand) * shift_cond_t
                )
                pos0_from_e = self._predict_x0_from_eps(
                    xt=ligand_pos - current_shift_term,
                    eps=pred_pos_noise,
                    t=t,
                    batch=batch_ligand,
                )
                v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                pos0_from_e = preds['pred_ligand_pos']
                v0_from_e = preds['pred_ligand_v']
            else:
                raise ValueError

            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, t_minus1=t_minus1, batch=batch_ligand, shift=shift_cond_t, shift_minus1=shift_cond_t_minus1)
            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)

            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(ligand_pos)
            ligand_pos = ligand_pos_next

            gt_protein_pos = protein_pos.detach()
            gt_protein_v = protein_v.detach()
            gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
            gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
            pred_ligand_pos = pos0_from_e.detach()
            pred_lig_a_h = torch.argmax(v0_from_e.detach(), dim=1)

            hbap_ligand, hbap_protein = net_cond.extract_features(pred_ligand_pos, gt_protein_pos, pred_lig_a_h, gt_protein_a_h, gt_protein_r_h, batch_ligand, batch_protein)
            hbap_ligand, hbap_protein = hbap_ligand.detach(), hbap_protein.detach()

            shift_cond_t = shift_cond_t_minus1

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
        """
        Compute clash discount based on ligand-ligand and protein-ligand clashes.

        clash_sigmoid_slope: Sigmoid slope on the distance margin. Threaded as
        kwarg per 02.5-AUDIT Section 5 row 1.23; default 100.0 preserves
        production-inert behavior against the prior hardcode.
        """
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
                         batch_ligand, ligand_pos, shift_term=None,
                         shift_term_target=None):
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
        if shift_term is None:
            shift_term = torch.zeros_like(ligand_pos)
        if shift_term_target is None:
            shift_term_target = torch.zeros_like(ligand_pos)
        de_shifted_pos = ligand_pos - shift_term
        pred_epsilon = (
            de_shifted_pos
            - alpha_prod_t.unsqueeze(-1) ** (0.5) * pos0_from_e
        ) / beta_prod_t.unsqueeze(-1) ** (0.5)

        # DDIM eta=0 deterministic update (pred_sample_direction + x0 contribution)
        pred_sample_direction = beta_prod_t_prev.unsqueeze(-1) ** (0.5) * pred_epsilon
        pos = (
            alpha_prod_t_prev.unsqueeze(-1) ** (0.5) * pos0_from_e
            + pred_sample_direction
            + shift_term_target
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
    # DPM-Solver++(2S) singlestep midpoint variant in data-prediction mode.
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

    def _dpm_2s_midpoint_state(
        self,
        pos0_current,
        ligand_pos,
        t_scalar,
        s_i_scalar,
        batch_ligand,
        shift_term=None,
        shift_term_midpoint=None,
    ):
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
        if shift_term is None:
            shift_term = torch.zeros_like(ligand_pos)
        if shift_term_midpoint is None:
            shift_term_midpoint = torch.zeros_like(ligand_pos)
        # Apply the ODE update in y=x-S and add the midpoint shift back.
        x_s_i = (
            (sigma_s_i / sigma_cur) * (ligand_pos - shift_term)
            - (alpha_s_i * phi_11) * pos0_current
            + shift_term_midpoint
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

    def _dpm_solver_pp_2s_step(
        self,
        pos0_current,
        pos0_midpoint,
        time_step,
        prev_timestep,
        batch_ligand,
        ligand_pos,
        midpoint_timestep=None,
        shift_term=None,
        shift_term_target=None,
    ):
        """DPM-Solver++(2S) singlestep midpoint variant (Lu et al. 2022 Algorithm 1).

        Data-prediction mode (x0-parameterization); matches _dpm_solver_pp_step
        (2M, line 948) and _dpm_solver_step (1-order, line 1045) in style.

        Unlike 2M, singlestep 2S has NO multistep buffer -- the second-order
        correction uses a midpoint NFE inside the step (computed by the caller
        and passed in as pos0_midpoint). The caller is responsible for enforcing
        gate policy A (D-09): midpoint NFE uses SAME atom-type composition as
        primary NFE; has_transitioned mask is NOT updated between the two NFEs.

        Tiny-h fallback: caller checks h < 1e-6 before invoking this method
        and routes through shift-aware DDIM with eta=0.

        The requested lambda midpoint is rounded to an integer model timestep.
        ``midpoint_timestep`` is therefore used to recover the realized r;
        hard-coding r=0.5 gives a wrong second-order coefficient.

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

        if midpoint_timestep is None:
            r_i = torch.full_like(h, 0.5)
        else:
            t_midpoint = midpoint_timestep[batch_ligand]
            alpha_bar_midpoint = self.alphas_cumprod.index_select(
                0, t_midpoint
            )
            lambda_midpoint = 0.5 * torch.log(
                alpha_bar_midpoint / (1 - alpha_bar_midpoint + 1e-8)
            )
            r_i = (lambda_midpoint - lambda_current) / (h + 1e-8)
        # Integer rounding can collapse the midpoint onto the current time.
        # Dropping the undefined correction is exactly the first-order
        # fallback for those atoms.
        coeff = torch.where(
            r_i.abs() < 1e-6,
            torch.zeros_like(r_i),
            0.5 / r_i,
        )

        if shift_term is None:
            shift_term = torch.zeros_like(ligand_pos)
        if shift_term_target is None:
            shift_term_target = torch.zeros_like(ligand_pos)

        pos = (
            (sigma_target / sigma_current).unsqueeze(-1)
                * (ligand_pos - shift_term)
            - (alpha_target * phi_1).unsqueeze(-1) * pos0_current
            - coeff.unsqueeze(-1) * (alpha_target * phi_1).unsqueeze(-1)
                    * (pos0_midpoint - pos0_current)
            + shift_term_target
        )
        return pos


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
        num_atoms = ligand_pos.shape[0]
        k_actual = min(k, num_atoms - 1)  # Can't have more neighbors than atoms-1
        
        if k_actual > 0:
            # Get k nearest neighbors (smallest distances)
            topk_dists, topk_indices = torch.topk(masked_dists, k=k_actual, dim=-1, largest=False)
            
            # Initialize weights tensor
            weights = torch.zeros_like(dists)
            
            # Compute inverse distance weights for k nearest neighbors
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

    @staticmethod
    def _motion_confidence_from_displacement(
        displacement, temperature=1.0, schedule_divisor=None
    ):
        """Map a solver-mean Cartesian step (in Angstrom) to confidence.

        Motion is a type-commit readiness signal.  It must therefore measure
        how far the same continuous solver expects an atom to move at the next
        call, rather than the magnitude of a de-shifted diffusion residual.
        """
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
        """Legacy residual-based Motion score retained for reproducibility."""
        physical_residual = pred_epsilon * torch.sqrt(beta_prod_t).unsqueeze(-1)
        return self._motion_confidence_from_displacement(
            physical_residual, temperature=temperature
        )

    @staticmethod
    def _validate_dndm_solver(solver):
        """Production IPDiff confidence sampling is deliberately DDIM-only."""
        if solver != 'ddim':
            raise ValueError(
                f"IPDiff accelerated confidence sampling is DDIM-only; got "
                f"solver={solver!r}. DPM++ 2M has stale conditioning after "
                "dynamic commits, and higher-order midpoint solvers are not "
                "part of the supported IPDiff trajectory."
            )
        return 'ddim'

    @staticmethod
    def _initialize_commit_state(ligand_v, pos_only=False):
        """Initialize discrete state without violating ``pos_only``."""
        if pos_only:
            return ligand_v.clone(), torch.ones(
                ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device
            )
        return torch.zeros_like(ligand_v, dtype=torch.long), torch.zeros(
            ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device
        )

    @staticmethod
    def _compute_transition_hazards(tau):
        """Convert sparse categorical mass increments to conditional hazards.

        ``tau`` increases along reverse calls.  ``tau[i+1]-tau[i]`` is an
        absolute transition mass, not the probability for an atom known to
        have survived uncommitted until call ``i``.  Dividing by the remaining
        mass preserves the original categorical schedule under sparse calls.
        """
        tau_target = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        increments = torch.clamp(tau_target - tau, min=0.0)
        remaining_mass = torch.clamp(1.0 - tau, min=torch.finfo(tau.dtype).eps)
        hazards = torch.clamp(increments / remaining_mass, min=0.0, max=1.0)
        return increments, hazards

    @staticmethod
    def _sample_commit_count(num_remaining, hazard, device):
        """Draw an attempted commit quota without forcing a positive count."""
        if num_remaining <= 0:
            return 0
        hazard = min(max(float(hazard), 0.0), 1.0)
        count = torch.binomial(
            torch.tensor(float(num_remaining), dtype=torch.float32, device=device),
            torch.tensor(hazard, dtype=torch.float32, device=device),
        )
        return min(int(count.long().item()), int(num_remaining))

    def _compute_interaction_shift(self, hbap_ligand, timestep, batch_ligand):
        """Evaluate the cumulative affine shift S_t=k_t*psi(H,t) at ``t``."""
        atom_timestep = timestep[batch_ligand]
        raw_shift = self.shift_t_mlp_pos(
            torch.cat(
                [
                    hbap_ligand,
                    atom_timestep.to(hbap_ligand.dtype).unsqueeze(-1),
                ],
                dim=-1,
            )
        )
        return self.k_t.index_select(0, atom_timestep).unsqueeze(-1) * raw_shift

    def ddim_step(
        self,
        model_output,
        time_step,
        prev_timestep,
        batch_ligand,
        ligand_pos,
        eta=1.0,
        shift=None,
        shift_minus1=None,
        shift_term=None,
        shift_term_target=None,
        return_diagnostics=False,
    ):
        """DDIM step on the affine path ``x_t=y_t+S_t``.

        ``shift``/``shift_minus1`` are the legacy raw ``psi(H,t)`` values.
        New callers should pass the already time-aligned cumulative
        ``shift_term``/``shift_term_target`` values.  Diagnostics expose the
        conditional mean so Motion never depends on the sampled DDIM noise.
        """
        time_step_graph = torch.clamp(time_step, 0, self.num_timesteps - 1)
        target_timestep_graph = torch.clamp(
            prev_timestep, 0, self.num_timesteps - 1
        )
        time_step_atom = time_step_graph[batch_ligand]
        target_timestep_atom = target_timestep_graph[batch_ligand]

        alpha_prod_t = self.alphas_cumprod.index_select(0, time_step_atom)
        alpha_prod_t_prev = self.alphas_cumprod.index_select(
            0, target_timestep_atom
        )
        
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        
        if shift_term is not None and shift is not None:
            raise ValueError("Pass either shift_term or raw shift, not both")
        if shift_term_target is not None and shift_minus1 is not None:
            raise ValueError(
                "Pass either shift_term_target or raw shift_minus1, not both"
            )

        if shift_term is None:
            if shift is None:
                shift_term_t = torch.zeros_like(ligand_pos)
            else:
                shift_term_t = (
                    self.k_t.index_select(0, time_step_atom).unsqueeze(-1)
                    * shift
                )
        else:
            shift_term_t = shift_term

        if shift_term_target is None:
            if shift_minus1 is None:
                shift_term_prev = torch.zeros_like(ligand_pos)
            else:
                shift_term_prev = (
                    self.k_t.index_select(0, target_timestep_atom).unsqueeze(-1)
                    * shift_minus1
                )
        else:
            shift_term_prev = shift_term_target
        
        # Compute predicted x0
        if self.model_mean_type == 'noise':
            pred_pos_noise = model_output['pred_ligand_pos'] - ligand_pos
            # IMPORTANT: subtract shift_term_t from xt before predicting x0
            pos0_from_e = self._predict_x0_from_eps(
                xt=ligand_pos - shift_term_t,
                eps=pred_pos_noise,
                t=time_step_graph,
                batch=batch_ligand,
            )
        elif self.model_mean_type == 'C0':
            pos0_from_e = model_output['pred_ligand_pos']
        else:
            raise ValueError
        
        # DDIM sampling formula (with shifted epsilon)
        variance = (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
        std_dev_t = eta * variance ** (0.5)
        
        # epsilon_hat = (x_t - sqrt(a_t)*x0_hat - S_t) / sqrt(1-a_t)
        pred_epsilon = (ligand_pos - alpha_prod_t.unsqueeze(-1) ** (0.5) * pos0_from_e - shift_term_t) / (beta_prod_t.unsqueeze(-1) ** (0.5) + 1e-8)
        
        pred_sample_direction = (1 - alpha_prod_t_prev.unsqueeze(-1) - std_dev_t.unsqueeze(-1)**2) ** (0.5) * pred_epsilon
        
        # x_{t_prev} mean: sqrt(a_prev)*x0_hat + S_prev + direction
        prev_sample_mean = alpha_prod_t_prev.unsqueeze(-1) ** (0.5) * pos0_from_e + shift_term_prev + pred_sample_direction
        
        noise = torch.randn_like(ligand_pos)
        prev_sample_pos = prev_sample_mean + std_dev_t.unsqueeze(-1) * noise
        
        if return_diagnostics:
            return pos0_from_e, prev_sample_pos, prev_sample_mean, std_dev_t
        return pos0_from_e, prev_sample_pos

    def dndm_step(self, model_output, time_step, num_steps, batch_ligand, ligand_v, 
                  prev_timestep, update_indexs=None, transitioned_v=None, has_transitioned=None,
                  use_gumbel_for_sampling=True):
        """
        DNDM step for discrete atom type diffusion with predetermined transition times.
        
        Args:
            use_gumbel_for_sampling: Whether to use Gumbel for sampling (default: True).
        
        Returns:
            v_0_estimate: Current estimate for next step (sampled version)
            v_updated: Updated atom types for next step
            transitioned_v: Updated transitioned values
            has_transitioned: Updated transition mask
            v_0_estimate_for_bapnet: Deterministic version for BapNet (argmax for non-transitioned)
        """
        time_step_expanded = time_step[batch_ligand]
        
        if self.model_mean_type == 'noise':
            v0_from_e = model_output['pred_ligand_v']
        elif self.model_mean_type == 'C0':
            v0_from_e = model_output['pred_ligand_v']
        else:
            raise ValueError
        
        log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
        
        # For sampling: can use gumbel (random) or argmax (deterministic)
        if use_gumbel_for_sampling:
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
            v_0_pred_sampling = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
        else:
            v_0_pred_sampling = log_ligand_v_recon.argmax(dim=-1)
        
        # For BapNet: ALWAYS use argmax (deterministic, stable)
        v_0_pred_for_bapnet = log_ligand_v_recon.argmax(dim=-1)
        
        # Determine which atoms should transition at current timestep
        should_transition_now = (update_indexs == time_step_expanded)
        
        # Update transitioned_v: atoms transitioning now get their sampled v_0_pred value
        transitioned_v_new = transitioned_v.clone()
        transitioned_v_new[should_transition_now] = v_0_pred_sampling[should_transition_now]
        
        # Update has_transitioned mask
        has_transitioned_new = has_transitioned | should_transition_now
        
        # v_updated: the state for next step (using sampled values)
        v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
        
        # v_0_estimate: current best estimate of x_0 (using sampled values)
        v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_sampling)
        
        # v_0_estimate_for_bapnet: for BapNet conditioning
        # - For transitioned atoms: use the sampled transitioned value
        # - For non-transitioned atoms: use deterministic argmax
        v_0_estimate_for_bapnet = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_for_bapnet)
        
        return v_0_estimate, v_updated, transitioned_v_new, has_transitioned_new, v_0_estimate_for_bapnet

    def dndm_step_no_update_indexs(self, model_output, time_step, batch_ligand, ligand_v, 
                  prev_timestep, transitioned_v=None, has_transitioned=None, gumbel_argmax=True, update_mode='random'):
        """
        DNDM step for discrete atom type diffusion without predetermined transition times.
        
        Args:
            model_output: Model predictions
            time_step: Current timestep (graph-level)
            prev_timestep: Previous timestep according to the sampling schedule (graph-level, must be provided)
            batch_ligand: Batch index for ligand atoms
            ligand_v: Current ligand atom types (noisy state for non-transitioned atoms)
            transitioned_v: Finalized atom types for already-transitioned atoms
            has_transitioned: Boolean mask indicating which atoms have already transitioned
            gumbel_argmax: Whether to use Gumbel sampling
            update_mode: 'random' or 'greedy' for selecting atoms to transition
        
        Returns:
            v_0_pred: Current estimate of x_0 (clean atom types)
            v_updated: Updated atom types for next step
            transitioned_v: Updated transitioned values
            has_transitioned: Updated transition mask
        """
        time_step_expanded = time_step[batch_ligand]
        
        if self.model_mean_type == 'noise':
            v0_from_e = model_output['pred_ligand_v']
        elif self.model_mean_type == 'C0':
            v0_from_e = model_output['pred_ligand_v']
        else:
            raise ValueError
        
        log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
        
        # For sampling: use gumbel or argmax based on parameter
        if gumbel_argmax:
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
            v_0_pred_sampling = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
        else:
            v_0_pred_sampling = log_ligand_v_recon.argmax(dim=-1)
        
        # For BapNet: ALWAYS deterministic
        v_0_pred_for_bapnet = log_ligand_v_recon.argmax(dim=-1)
            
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
            probs = log_ligand_v_recon.exp()
            node_score = probs.max(dim=-1).values

            should_transition_now = torch.zeros_like(has_transitioned, dtype=torch.bool)
            for g in torch.unique(batch_ligand):
                candidates_g = ((batch_ligand == g) & (~has_transitioned)).nonzero(as_tuple=False).view(-1)
                if candidates_g.numel() == 0:
                    continue

                scores_g = node_score[candidates_g]
                chosen_g = candidates_g[scores_g.argmax()].view(1)
                should_transition_now[chosen_g] = True
        else:
            raise ValueError(
                f"Unknown update_mode={update_mode!r}. Supported: 'random', 'greedy' (per-molecule)."
            )
        
        # Update transitioned_v: atoms transitioning now get their sampled v_0_pred value
        transitioned_v_new = transitioned_v.clone()
        transitioned_v_new[should_transition_now] = v_0_pred_sampling[should_transition_now]
        
        # Update has_transitioned mask
        has_transitioned_new = has_transitioned | should_transition_now
        
        # v_updated: the state for next step (using sampled values)
        v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
        
        # v_0_estimate: current best estimate of x_0 (using sampled values)
        v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_sampling)
        
        # For BapNet: transitioned use sampled value, non-transitioned use deterministic argmax
        v_0_estimate_for_bapnet = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_for_bapnet)
        
        return v_0_estimate, v_updated, transitioned_v_new, has_transitioned_new, v_0_estimate_for_bapnet

    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0,
                         net_cond=None, cond_dim=128,
                         # Phase 03.4 Plan 03.4-01 D-03: schedule plumbing into IPDiff
                         # basic pipeline. Mirrors TD basic pipeline edit at line 725
                         # and the existing IPDiff threshold method shim. BAPNet wiring
                         # (shift_t_mlp_pos, hbap_*) is preserved verbatim per Pitfall 4.
                         schedule='uniform', beta=1.0, solver='ddim'):
        """
        Basic DNDM + DDIM sampling pipeline (IPDiff version with BapNet integration).
        """
        # Phase 03.4 D-03 method-entry shim: logsnr -> coupling_aware beta=0.0.
        if schedule == 'logsnr':
            schedule = 'coupling_aware'
            beta = 0.0
        if solver != 'ddim':
            raise ValueError(
                f"IPDiff basic pipeline supports solver='ddim' only (got {solver!r})"
            )

        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        
        # IPDiff specific: Initialize BapNet features
        hbap_protein = torch.zeros([batch_protein.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        hbap_ligand = torch.zeros([batch_ligand.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        
        # Setup timesteps
        # Phase 03.4 Plan 03.4-01 D-03: delegate to ported helper (mirrors TD basic
        # pipeline edit and IPDiff threshold-mode method). The 'uniform' branch is
        # bit-identical to the previous inline construction.
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))
        timesteps = self._build_sampling_timesteps(num_steps, schedule=schedule, beta=beta).to(
            self.alphas_cumprod.device).long()
        num_steps = int(timesteps.numel())

        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        transition_probability, _transition_hazard = (
            self._compute_transition_hazards(tau)
        )
        
        indices = torch.multinomial(transition_probability, num_samples=init_ligand_v.shape[0], replacement=True)
        update_indexs = timesteps[indices]
        
        # Track transitioned atoms
        transitioned_v = torch.zeros_like(ligand_v)
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)
        
        # The initial Gaussian has no applied interaction shift.
        shift_term_t = torch.zeros_like(ligand_pos)
        
        for step_idx, t in enumerate(tqdm(timesteps, desc='DNDM sampling', total=len(timesteps))):
            t_scalar = int(t.item())
            # Phase 03.4 D-03: schedule-agnostic prev timestep (Phase 03.1 EDIT C.4 +
            # Phase 03.2 D-26 item 6 precedent). The previous max(t_scalar - stride, 0)
            # form was uniform-stride-specific.
            if step_idx + 1 < len(timesteps):
                prev_t_scalar = int(timesteps[step_idx + 1].item())
            else:
                prev_t_scalar = 0

            t = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            shift_term_target = self._compute_interaction_shift(
                hbap_ligand, prev_timestep, batch_ligand
            )
            
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t,
                hbap_protein=hbap_protein,
                hbap_ligand=hbap_ligand
            )
                
            pos0_from_e, pos = self.ddim_step(
                model_output=preds,
                time_step=t,
                prev_timestep=prev_timestep,
                batch_ligand=batch_ligand,
                ligand_pos=ligand_pos,
                eta=eta,
                shift_term=shift_term_t,
                shift_term_target=shift_term_target,
            )
                
            v0_from_e, v, transitioned_v, has_transitioned, v_0_for_bapnet = self.dndm_step(
                model_output=preds,
                time_step=t,
                num_steps=num_steps,
                batch_ligand=batch_ligand,
                ligand_v=ligand_v,
                prev_timestep=prev_timestep,
                update_indexs=update_indexs, 
                transitioned_v=transitioned_v, 
                has_transitioned=has_transitioned,
                use_gumbel_for_sampling=True  # preserve Gumbel stochasticity during sampling
            )
            
            # IPDiff specific: Extract BapNet features using deterministic v_0
            if net_cond is not None:
                gt_protein_pos = protein_pos.detach()
                gt_protein_v = protein_v.detach()
                gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
                gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
                
                pred_ligand_pos = pos0_from_e.detach()
                pred_lig_a_h = v_0_for_bapnet.detach()  # use deterministic estimate
                
                hbap_ligand, hbap_protein = net_cond.extract_features(
                    pred_ligand_pos, gt_protein_pos, pred_lig_a_h,
                    gt_protein_a_h, gt_protein_r_h,
                    batch_ligand, batch_protein
                )
                hbap_ligand, hbap_protein = hbap_ligand.detach(), hbap_protein.detach()
            
            shift_term_t = shift_term_target

            # Finalization
            if t_scalar == 0:
                ligand_pos = pos0_from_e
                ligand_v = v0_from_e
            else:
                ligand_pos = pos
                ligand_v = v
                
            pos_traj.append((ligand_pos + offset[batch_ligand]).clone().cpu())
            v_traj.append(ligand_v.clone().cpu())
            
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

    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline_same_size(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand, pos_only=False, center_pos_mode=None, eta=1.0, update_mode='random',
                         net_cond=None, cond_dim=128):
        """
        DNDM + DDIM sampling with same-size molecule constraint (IPDiff version).
        Uses num_atoms as num_steps and samples transition timesteps accordingly.
        """
        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        
        # IPDiff specific: Initialize BapNet features
        hbap_protein = torch.zeros([batch_protein.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        hbap_ligand = torch.zeros([batch_ligand.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        
        # For "same size" setting, use number of ligand atoms in graph 0 as num_steps
        num_steps = int(torch.sum(batch_ligand == 0))
        original_timesteps = torch.arange(1000).long().to(self.alphas_cumprod.device)
        original_timesteps = torch.flip(original_timesteps, dims=[0])
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, original_timesteps))
        tau_prev = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        transition_probability = tau_prev - tau
        
        # Remove first and last element
        transition_probability = transition_probability[1:-1]
        
        indices = torch.multinomial(transition_probability, num_samples=num_steps, replacement=False)
        update_indexs = original_timesteps[1:-1][indices]
        ranked_update_indexs = torch.sort(update_indexs, descending=True)[0]
        
        whole_timesteps = torch.cat([original_timesteps[0].unsqueeze(0), ranked_update_indexs, original_timesteps[-1].unsqueeze(0)]).long()
        
        # Track transitioned atoms
        transitioned_v = torch.zeros_like(ligand_v)
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)
        
        shift_term_t = torch.zeros_like(ligand_pos)
        
        for i, t in enumerate(tqdm(whole_timesteps, desc='DNDM sampling (same size)', total=len(whole_timesteps))):
            if i == 0:
                t_scalar = int(t.item())
                prev_t_scalar = int(whole_timesteps[i+1].item())
                
                t = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
                prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
                shift_term_target = self._compute_interaction_shift(
                    hbap_ligand, prev_timestep, batch_ligand
                )
                
                current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
                
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,
                    init_ligand_pos=ligand_pos,
                    init_ligand_v=current_input_v,
                    batch_ligand=batch_ligand,
                    time_step=t,
                    hbap_protein=hbap_protein,
                    hbap_ligand=hbap_ligand
                )
                
                pos0_from_e, pos = self.ddim_step(
                    model_output=preds,
                    time_step=t,
                    prev_timestep=prev_timestep,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                    eta=eta,
                    shift_term=shift_term_t,
                    shift_term_target=shift_term_target,
                )
                ligand_pos = pos
                
                # IPDiff specific: Extract BapNet features
                if net_cond is not None:
                    if self.model_mean_type == 'noise':
                        pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                        pos0_calc = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                    elif self.model_mean_type == 'C0':
                        pos0_calc = preds['pred_ligand_pos']
                    
                    v0_from_e_calc = preds['pred_ligand_v']
                    log_ligand_v_recon = F.log_softmax(v0_from_e_calc, dim=-1)
                    v_0_pred_calc = log_ligand_v_recon.argmax(dim=-1)
                    
                    gt_protein_pos = protein_pos.detach()
                    gt_protein_v = protein_v.detach()
                    gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
                    gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
                    
                    hbap_ligand, hbap_protein = net_cond.extract_features(
                        pos0_calc.detach(), gt_protein_pos, v_0_pred_calc.detach(),
                        gt_protein_a_h, gt_protein_r_h,
                        batch_ligand, batch_protein
                    )
                    hbap_ligand, hbap_protein = hbap_ligand.detach(), hbap_protein.detach()
                
                shift_term_t = shift_term_target
                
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
                    time_step=t,
                    hbap_protein=hbap_protein,
                    hbap_ligand=hbap_ligand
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
                shift_term_target = self._compute_interaction_shift(
                    hbap_ligand, prev_timestep, batch_ligand
                )
                
                current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
                
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,
                    init_ligand_pos=ligand_pos,
                    init_ligand_v=current_input_v,
                    batch_ligand=batch_ligand,
                    time_step=t,
                    hbap_protein=hbap_protein,
                    hbap_ligand=hbap_ligand
                )
                
                pos0_from_e, pos = self.ddim_step(
                    model_output=preds,
                    time_step=t,
                    prev_timestep=prev_timestep,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                    eta=eta,
                    shift_term=shift_term_t,
                    shift_term_target=shift_term_target,
                )
                ligand_pos = pos
                
                v0_from_e, v, transitioned_v, has_transitioned, v_0_for_bapnet = self.dndm_step_no_update_indexs(
                    model_output=preds,
                    time_step=t,
                    batch_ligand=batch_ligand,
                    ligand_v=ligand_v,
                    prev_timestep=prev_timestep,
                    transitioned_v=transitioned_v,
                    has_transitioned=has_transitioned,
                    gumbel_argmax=False,  # sample with argmax
                    update_mode=update_mode,
                )
                ligand_v = v
                
                # IPDiff specific: Extract BapNet features
                if net_cond is not None:
                    gt_protein_pos = protein_pos.detach()
                    gt_protein_v = protein_v.detach()
                    gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
                    gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
                    
                    pred_ligand_pos = pos0_from_e.detach()
                    pred_lig_a_h = v_0_for_bapnet.detach()  # use deterministic estimate
                    
                    hbap_ligand, hbap_protein = net_cond.extract_features(
                        pred_ligand_pos, gt_protein_pos, pred_lig_a_h,
                        gt_protein_a_h, gt_protein_r_h,
                        batch_ligand, batch_protein
                    )
                    hbap_ligand, hbap_protein = hbap_ligand.detach(), hbap_protein.detach()
                
                shift_term_t = shift_term_target
                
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

    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline_with_highest_probability(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0, use_gumbel=False,
                         save_probability_stats=False, prob_stats_save_path=None,
                         net_cond=None, cond_dim=128):
        """
        Sample using DNDM+DDIM with confidence-based atom selection (IPDiff version).
        At each timestep, select the highest-confidence atoms (per molecule) to transition.
        
        Args:
            save_probability_stats: bool, whether to save top-k probability distributions
            prob_stats_save_path: str, path to save the probability statistics
        """
        pos_traj, v_traj = [], []
        pos_0_traj, v_0_traj = [], []
        
        # Initialize probability statistics
        if save_probability_stats:
            if prob_stats_save_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                prob_stats_save_path = f"probability_stats_{timestamp}.json"
            if not os.path.isabs(prob_stats_save_path):
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(os.path.dirname(current_file_dir))
                prob_stats_save_path = os.path.join(project_root, prob_stats_save_path)
            probability_stats = []
        
        num_graphs = batch_protein.max().item() + 1
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        
        # IPDiff specific: Initialize BapNet features
        hbap_protein = torch.zeros([batch_protein.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        hbap_ligand = torch.zeros([batch_ligand.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        
        # Setup timesteps
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))
        stride = max(1, self.num_timesteps // num_steps)
        timesteps = torch.arange(
            self.num_timesteps - stride,
            -1,
            -stride,
            device=self.alphas_cumprod.device,
        ).long()
        if timesteps.numel() == 0 or timesteps[-1].item() != 0:
            timesteps = torch.cat([timesteps, timesteps.new_zeros(1)], dim=0)
        if timesteps.numel() >= num_steps:
            if num_steps == 1:
                timesteps = timesteps.new_zeros(1)
            else:
                timesteps = torch.cat([timesteps[: num_steps - 1], timesteps.new_zeros(1)], dim=0)
        
        # Calculate transition probabilities
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        transition_probability, _transition_hazard = (
            self._compute_transition_hazards(tau)
        )
        
        # Sample transition schedule per molecule
        atoms_to_transition_per_step = {}
        for graph_idx in range(num_graphs):
            mask = (batch_ligand == graph_idx)
            num_atoms_in_graph = mask.sum().item()
            
            indices = torch.multinomial(
                transition_probability, 
                num_samples=num_atoms_in_graph, 
                replacement=True
            )
            
            counts = torch.zeros(len(timesteps), dtype=torch.long, device=timesteps.device)
            for idx in indices:
                counts[idx] += 1
            
            atoms_to_transition_per_step[graph_idx] = counts
        
        # Track transitioned atoms
        transitioned_v = torch.zeros_like(ligand_v)
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)
        
        shift_term_t = torch.zeros_like(ligand_pos)
        
        for step_idx, t in enumerate(tqdm(timesteps, desc='DNDM sampling (confidence-based)', total=len(timesteps))):
            t_scalar = int(t.item())
            prev_t_scalar = max(t_scalar - stride, 0)

            t_graph = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            shift_term_target = self._compute_interaction_shift(
                hbap_ligand, prev_timestep, batch_ligand
            )
            
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t_graph,
                hbap_protein=hbap_protein,
                hbap_ligand=hbap_ligand
            )
                
            pos0_from_e, pos = self.ddim_step(
                model_output=preds,
                time_step=t_graph,
                prev_timestep=prev_timestep,
                batch_ligand=batch_ligand,
                ligand_pos=ligand_pos,
                eta=eta,
                shift_term=shift_term_t,
                shift_term_target=shift_term_target,
            )
            
            # Confidence-based DNDM step
            v0_from_e = preds['pred_ligand_v']
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            
            # Compute confidence as maximum probability
            confidence_scores = torch.exp(log_ligand_v_recon.max(dim=-1)[0])
            
            if save_probability_stats:
                timestep_stats = {
                    't': t_scalar,
                    'molecules': {}
                }
            
            # Select top-k atoms to transition per molecule
            should_transition_now = torch.zeros_like(has_transitioned)
            
            for graph_idx in range(num_graphs):
                molecule_mask = (batch_ligand == graph_idx)
                molecule_indices = torch.where(molecule_mask)[0]
                
                not_transitioned_mask = ~has_transitioned[molecule_mask]
                available_indices = molecule_indices[not_transitioned_mask]
                
                if len(available_indices) == 0:
                    continue
                
                num_to_transition = atoms_to_transition_per_step[graph_idx][step_idx].item()
                num_to_transition = min(num_to_transition, len(available_indices))
                
                if num_to_transition > 0:
                    available_confidence = confidence_scores[available_indices]
                    
                    top_k_values, top_k_indices = torch.topk(available_confidence, k=num_to_transition)
                    atoms_to_transition = available_indices[top_k_indices]
                    
                    should_transition_now[atoms_to_transition] = True
                    
                    if save_probability_stats:
                        timestep_stats['molecules'][f'mol_{graph_idx}'] = {
                            'num_to_transition': num_to_transition,
                            'top_k_probabilities': top_k_values.cpu().tolist(),
                            'top_k_atom_indices': atoms_to_transition.cpu().tolist(),
                            'num_available_atoms': len(available_indices),
                        }
            
            # Sample v_0_pred for actual sampling (can use gumbel)
            if use_gumbel:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
                v_0_pred_sampling = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
            else:
                v_0_pred_sampling = log_ligand_v_recon.argmax(dim=-1)
            
            # For BapNet: ALWAYS use argmax (deterministic)
            v_0_pred_for_bapnet = log_ligand_v_recon.argmax(dim=-1)
            
            # Update transitioned atoms (use sampled version)
            transitioned_v_new = transitioned_v.clone()
            transitioned_v_new[should_transition_now] = v_0_pred_sampling[should_transition_now]
            
            has_transitioned_new = has_transitioned | should_transition_now
            
            v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
            v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_sampling)
            
            # For BapNet: use deterministic version for non-transitioned atoms
            v_0_estimate_for_bapnet = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_for_bapnet)
            
            transitioned_v = transitioned_v_new
            has_transitioned = has_transitioned_new
            
            # IPDiff specific: Extract BapNet features
            if net_cond is not None:
                gt_protein_pos = protein_pos.detach()
                gt_protein_v = protein_v.detach()
                gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
                gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
                
                pred_ligand_pos = pos0_from_e.detach()
                pred_lig_a_h = v_0_estimate_for_bapnet.detach()  # use deterministic estimate
                
                hbap_ligand, hbap_protein = net_cond.extract_features(
                    pred_ligand_pos, gt_protein_pos, pred_lig_a_h,
                    gt_protein_a_h, gt_protein_r_h,
                    batch_ligand, batch_protein
                )
                hbap_ligand, hbap_protein = hbap_ligand.detach(), hbap_protein.detach()
            
            shift_term_t = shift_term_target
            
            if save_probability_stats:
                probability_stats.append(timestep_stats)

            # Finalization
            if t_scalar == 0:
                ligand_pos = pos0_from_e
                ligand_v = v_0_estimate
            else:
                ligand_pos = pos
                ligand_v = v_updated
                
            pos_traj.append((ligand_pos + offset[batch_ligand]).clone().cpu())
            v_traj.append(ligand_v.clone().cpu())
            
            pos_0_traj.append((pos0_from_e + offset[batch_ligand]).clone().cpu())
            v_0_traj.append(v_0_estimate.clone().cpu())

            if t_scalar == 0:
                break
    
        ligand_pos = ligand_pos + offset[batch_ligand]
        
        # Save probability statistics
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
    def sample_diffusion_DNDM_DDIM_pipeline_threshold(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0, 
                         threshold=0.8, use_gumbel=False,
                         net_cond=None, cond_dim=128):
        """
        Dynamic confidence-based DNDM sampling with DDIM for position (IPDiff version).
        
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
        
        # IPDiff specific: Initialize BapNet features
        hbap_protein = torch.zeros([batch_protein.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        hbap_ligand = torch.zeros([batch_ligand.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        
        # Setup timesteps
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))
        stride = max(1, self.num_timesteps // num_steps)
        timesteps = torch.arange(
            self.num_timesteps - stride,
            -1,
            -stride,
            device=self.alphas_cumprod.device,
        ).long()
        if timesteps.numel() == 0 or timesteps[-1].item() != 0:
            timesteps = torch.cat([timesteps, timesteps.new_zeros(1)], dim=0)
        if timesteps.numel() >= num_steps:
            if num_steps == 1:
                timesteps = timesteps.new_zeros(1)
            else:
                timesteps = torch.cat([timesteps[: num_steps - 1], timesteps.new_zeros(1)], dim=0)
        
        # Calculate transition probabilities
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        _transition_probability, transition_hazard = (
            self._compute_transition_hazards(tau)
        )
        
        # Track transitioned atoms
        transitioned_v = torch.zeros_like(ligand_v, dtype=torch.long)
        has_transitioned = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=ligand_v.device)
        
        shift_term_t = torch.zeros_like(ligand_pos)
        
        # Main sampling loop
        for step_idx, t in enumerate(tqdm(timesteps, desc='DNDM sampling with threshold', total=len(timesteps))):
            t_scalar = int(t.item())
            prev_t_scalar = max(t_scalar - stride, 0)
            is_final_step = (t_scalar == 0)
            
            t_graph = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            shift_term_target = self._compute_interaction_shift(
                hbap_ligand, prev_timestep, batch_ligand
            )
            
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t_graph,
                hbap_protein=hbap_protein,
                hbap_ligand=hbap_ligand
            )
            
            # DDIM step for position
            pos0_from_e, pos = self.ddim_step(
                model_output=preds,
                time_step=t_graph,
                prev_timestep=prev_timestep,
                batch_ligand=batch_ligand,
                ligand_pos=ligand_pos,
                eta=eta,
                shift_term=shift_term_t,
                shift_term_target=shift_term_target,
            )
            
            # Dynamic Confidence-based DNDM step
            v0_from_e = preds['pred_ligand_v']
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            
            # Compute confidence
            prob_ligand_v = torch.exp(log_ligand_v_recon)
            confidence_scores, _ = prob_ligand_v.max(dim=-1)
            
            # Sample v_0_pred for actual sampling
            if use_gumbel:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
                v_0_pred_sampling = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
            else:
                v_0_pred_sampling = log_ligand_v_recon.argmax(dim=-1)
            
            # For BapNet: ALWAYS argmax
            v_0_pred_for_bapnet = log_ligand_v_recon.argmax(dim=-1)
            
            # Track which atoms should transition
            should_transition_now = torch.zeros_like(has_transitioned)
            
            # Process each molecule separately
            for graph_idx in range(num_graphs):
                molecule_mask = (batch_ligand == graph_idx)
                molecule_indices = torch.where(molecule_mask)[0]
                
                not_transitioned_mask = ~has_transitioned[molecule_mask]
                available_indices = molecule_indices[not_transitioned_mask]
                num_remaining = len(available_indices)
                
                if num_remaining == 0:
                    continue
                
                if is_final_step:
                    atoms_to_consider = available_indices
                else:
                    remaining_steps = len(timesteps) - step_idx
                    if remaining_steps > 1:
                        p = transition_hazard[step_idx].item()
                        k = self._sample_commit_count(
                            num_remaining, p, ligand_v.device
                        )
                    else:
                        k = num_remaining
                    
                    available_confidence = confidence_scores[available_indices]
                    if k >= num_remaining:
                        atoms_to_consider = available_indices
                    else:
                        _, top_k_local_indices = torch.topk(available_confidence, k=k)
                        atoms_to_consider = available_indices[top_k_local_indices]
                
                # Apply threshold filter
                if is_final_step:
                    atoms_to_transition = atoms_to_consider
                else:
                    confidence_mask = confidence_scores[atoms_to_consider] >= threshold
                    atoms_to_transition = atoms_to_consider[confidence_mask]
                
                should_transition_now[atoms_to_transition] = True
            
            # Update transitioned atoms (use sampled version)
            transitioned_v_new = transitioned_v.clone()
            transitioned_v_new[should_transition_now] = v_0_pred_sampling[should_transition_now]
            
            has_transitioned_new = has_transitioned | should_transition_now
            
            v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
            v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_sampling)
            
            # For BapNet
            v_0_estimate_for_bapnet = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_for_bapnet)
            
            transitioned_v = transitioned_v_new
            has_transitioned = has_transitioned_new
            
            # IPDiff specific: Extract BapNet features
            if net_cond is not None:
                gt_protein_pos = protein_pos.detach()
                gt_protein_v = protein_v.detach()
                gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
                gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
                
                pred_ligand_pos = pos0_from_e.detach()
                pred_lig_a_h = v_0_estimate_for_bapnet.detach()  # use deterministic estimate
                
                hbap_ligand, hbap_protein = net_cond.extract_features(
                    pred_ligand_pos, gt_protein_pos, pred_lig_a_h,
                    gt_protein_a_h, gt_protein_r_h,
                    batch_ligand, batch_protein
                )
                hbap_ligand, hbap_protein = hbap_ligand.detach(), hbap_protein.detach()
            
            shift_term_t = shift_term_target
            
            # Finalization
            if is_final_step:
                ligand_pos = pos0_from_e
                ligand_v = v_0_estimate
            else:
                ligand_pos = pos
                ligand_v = v_updated
            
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

    @torch.no_grad()
    def sample_diffusion_DNDM_DDIM_pipeline_threshold_confidence_mode(
        self, protein_pos, protein_v, batch_protein,
        init_ligand_pos, init_ligand_v, batch_ligand,
        num_steps=50, center_pos_mode=None, pos_only=False, eta=1.0,
        threshold=0.8, use_gumbel=False, confidence_modes=None,
        save_motion_confidence_stats=False,
        motion_confidence_stats_save_path=None,
        save_stability_confidence_stats=False,
        stability_confidence_stats_save_path=None,
        apply_clash_discount=False,
        apply_neighbor_smoothing=False,
        neighbor_smoothing_weight=0.1,
        ligand_clash_threshold=1.0,
        protein_clash_threshold=2.5,
        smoothing_sigma=1.5,
        motion_temperature=1.0,
        motion_metric='solver_mean_step',
        clash_sigmoid_slope=100.0,
        schedule='uniform',
        beta=1.0,
        solver='ddim',
        net_cond=None,
        cond_dim=128,
        motion_schedule_scale='none',
        motion_selection_policy='legacy',
        motion_probability_floor=None,
        motion_rank_weight=1.0,
        motion_late_relax_start=None,
        bapnet_feature_chunk_size=None,
    ):
        """
        DNDM + DDIM + Confidence-based sampling + BapNet self-conditioning (IPDiff version)

        ``motion_metric='solver_mean_step'`` measures the next conditional
        coordinate update.  ``legacy_shift_residual`` reproduces only the old
        Motion score; the corrected shift timing intentionally changes the
        previously misaligned trajectory.  ``schedule='logsnr'`` is remapped
        to coupling-aware sampling with beta=0.
        """
        # Phase 3.1 D-23 item 3: logsnr is coupling_aware with beta=0
        # (Phase 1 Plan 01-03 precedent; method-entry shim)
        if schedule == 'logsnr':
            schedule = 'coupling_aware'
            beta = 0.0

        solver = self._validate_dndm_solver(solver)
        allowed_motion_metrics = {
            'solver_mean_step',
            'legacy_shift_residual',
        }
        if motion_metric not in allowed_motion_metrics:
            raise ValueError(
                f"Unknown motion_metric={motion_metric!r}. Supported: "
                f"{sorted(allowed_motion_metrics)}"
            )
        if motion_schedule_scale not in {'none', 'logsnr'}:
            raise ValueError(
                "motion_schedule_scale must be 'none' or 'logsnr'"
            )
        if motion_schedule_scale == 'logsnr' and motion_metric != 'solver_mean_step':
            raise ValueError(
                "motion_schedule_scale='logsnr' requires "
                "motion_metric='solver_mean_step'"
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
        if motion_rank_weight < 0:
            raise ValueError("motion_rank_weight must be non-negative")
        resolved_motion_probability_floor = (
            float(threshold)
            if motion_probability_floor is None
            else float(motion_probability_floor)
        )
        if not 0.0 <= resolved_motion_probability_floor <= 1.0:
            raise ValueError("motion_probability_floor must be in [0, 1]")

        # Set default confidence modes
        if confidence_modes is None:
            confidence_modes = ['prob', 'stability']
        else:
            allowed_modes = {'prob', 'stability', 'motion'}
            unknown_modes = set(confidence_modes) - allowed_modes
            if len(unknown_modes) > 0:
                raise ValueError(
                    f"Unknown confidence_modes={sorted(unknown_modes)}. "
                    f"Supported: {sorted(allowed_modes)}"
                )   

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
                    "save_motion_confidence_stats=True requires 'motion' in confidence_modes."
                )
            if motion_confidence_stats_save_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                motion_confidence_stats_save_path = f"motion_confidence_stats_{timestamp}.json"
            if not os.path.isabs(motion_confidence_stats_save_path):
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(os.path.dirname(current_file_dir))
                motion_confidence_stats_save_path = os.path.join(project_root, motion_confidence_stats_save_path)
            motion_confidence_stats = []
        
        # Initialize stability confidence statistics collection
        stability_confidence_stats = None
        if save_stability_confidence_stats:
            if 'stability' not in confidence_modes:
                raise ValueError(
                    "save_stability_confidence_stats=True requires 'stability' in confidence_modes."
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
        
        # IPDiff specific: Initialize BapNet features
        hbap_protein = torch.zeros([batch_protein.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        hbap_ligand = torch.zeros([batch_ligand.shape[0], cond_dim], dtype=torch.float).to(ligand_v.device)
        
        # IPDiff specific: Initialize shift conditioning
        # Phase 3.1 Plan 03.1-02: schedule-aware timesteps via _build_sampling_timesteps helper.
        # For schedule='uniform' this produces bit-identical output to the prior
        # inline block (verified by test_ipdiff_dndm_reproduces_uniform_baseline).
        timesteps = self._build_sampling_timesteps(
            num_steps, schedule=schedule, beta=beta
        )
        num_steps = int(timesteps.numel())  # in case the helper truncated

        # The initial Gaussian state was not generated with a BAP shift.  Keep
        # its exact cumulative shift, then evaluate each target S_s just in
        # time at the target timestep.  Precomputing raw psi(H,t) and later
        # multiplying it by k_s caused a one-call timestep lag.
        shift_term_t = torch.zeros_like(ligand_pos)

        # Calculate transition probabilities for each timestep
        tau = torch.exp(self.log_alphas_cumprod_v.index_select(0, timesteps))
        _transition_probability, transition_hazard = (
            self._compute_transition_hazards(tau)
        )
        
        # Initialize tracking for transitioned atoms
        transitioned_v, has_transitioned = self._initialize_commit_state(
            ligand_v, pos_only=pos_only
        )
        
        # Legacy experimental solver buffers.  The production validator above
        # rejects every non-DDIM solver, so these are unreachable and retained
        # only until the old experimental helpers/tests are removed.
        prev_pos0_from_e = None
        prev_prev_timestep_graph = None

        # Main sampling loop
        for step_idx, t in enumerate(tqdm(timesteps, desc='DNDM sampling', total=len(timesteps))):
            t_scalar = int(t.item())
            # Phase 3.1 Plan 03.1-02 D-23 item 6: schedule-agnostic prev_t_scalar
            # replaces the uniform-schedule hardcode `max(t_scalar - stride, 0)`.
            # Works for uniform, coupling_aware, and (remapped) logsnr alike.
            if step_idx + 1 < len(timesteps):
                prev_t_scalar = int(timesteps[step_idx + 1].item())
            else:
                prev_t_scalar = 0
            is_final_step = (t_scalar == 0)
            
            t_graph = torch.full(size=(num_graphs,), fill_value=t_scalar, dtype=torch.long, device=protein_pos.device)
            prev_timestep = torch.full(size=(num_graphs,), fill_value=prev_t_scalar, dtype=torch.long, device=protein_pos.device)
            shift_term_target = self._compute_interaction_shift(
                hbap_ligand, prev_timestep, batch_ligand
            )
            
            # Use transitioned values for transitioned atoms, noisy ligand_v for others
            current_input_v = torch.where(has_transitioned, transitioned_v, ligand_v)
            
            # Model inference (IPDiff specific: with hbap features)
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,
                init_ligand_pos=ligand_pos,
                init_ligand_v=current_input_v,
                batch_ligand=batch_ligand,
                time_step=t_graph,
                hbap_protein=hbap_protein,
                hbap_ligand=hbap_ligand
            )
            
            # The production branch is DDIM.  Legacy experimental branches
            # remain unreachable because _validate_dndm_solver runs before the
            # loop; in particular, no 2M/2S state is used in this sampler.
            if solver == 'ddim':
                pos0_from_e, pos, solver_mean, _solver_std = self.ddim_step(
                    model_output=preds,
                    time_step=t_graph,
                    prev_timestep=prev_timestep,
                    batch_ligand=batch_ligand,
                    ligand_pos=ligand_pos,
                    eta=eta,
                    shift_term=shift_term_t,
                    shift_term_target=shift_term_target,
                    return_diagnostics=True,
                )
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
                    shift_term=shift_term_t,
                    shift_term_target=shift_term_target,
                )
                solver_mean = pos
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
                # DPM-Solver++(2S) singlestep midpoint variant.  Integer
                # midpoint rounding means the realized r is computed below;
                # it is not assumed to be exactly 0.5.
                # Gate policy A (D-09): midpoint NFE uses FROZEN current_input_v;
                # has_transitioned is NOT read or modified between the two NFEs.
                # NO multistep buffer (unlike 2M); 2nd-order info comes from the
                # midpoint NFE INSIDE this step.
                pos0_current = preds['pred_ligand_pos']

                if self._is_tiny_h(t_scalar, prev_t_scalar, tol=1e-6):
                    # D-11 tiny-h fallback: 1st-order DDIM-bit-id step.
                    # WR-02 fix (quick-task 260423-krp, 2026-04-23):
                    # Route through the shift-aware DDIM helper at eta=0
                    # rather than the shift-blind 1st-order DPM-Solver
                    # helper. At eta=0 the two paths compute the same
                    # deterministic DDIM update for the shift-free case
                    # (x0-param, equivalent x_0 and epsilon arithmetic);
                    # the DDIM helper additionally applies the exact cached
                    # current and target cumulative BAP shifts. Reusing it
                    # keeps one source of truth for the affine update.
                    # RNG parity: both helpers consume exactly one
                    # torch.randn_like(ligand_pos) draw per step (the
                    # DDIM helper at L1485 and the DPM-Solver helper at
                    # L1085 -- the latter was added precisely for this
                    # parity), so RNG state advances identically on
                    # either path when eta=0.
                    _pos0_unused, pos, solver_mean, _solver_std = self.ddim_step(
                        model_output=preds,
                        time_step=t_graph,
                        prev_timestep=prev_timestep,
                        batch_ligand=batch_ligand,
                        ligand_pos=ligand_pos,
                        eta=0.0,
                        shift_term=shift_term_t,
                        shift_term_target=shift_term_target,
                        return_diagnostics=True,
                    )
                    pos0_from_e = pos0_current
                else:
                    # Stage 2: compute midpoint timestep s_i in lambda-space
                    s_i_scalar, _, _ = self._compute_midpoint_timestep(
                        t_scalar=t_scalar, prev_t_scalar=prev_t_scalar,
                    )
                    s_i_graph = torch.full_like(t_graph, s_i_scalar)
                    shift_term_midpoint = self._compute_interaction_shift(
                        hbap_ligand, s_i_graph, batch_ligand
                    )
                    # Stage 3: intermediate state x_{s_i} via 1st-order partial step
                    x_s_i = self._dpm_2s_midpoint_state(
                        pos0_current=pos0_current,
                        ligand_pos=ligand_pos,
                        t_scalar=t_scalar,
                        s_i_scalar=s_i_scalar,
                        batch_ligand=batch_ligand,
                        shift_term=shift_term_t,
                        shift_term_midpoint=shift_term_midpoint,
                    )
                    # Stage 4: SECOND NFE at midpoint with FROZEN atom types
                    # and BAP features.  The midpoint shift was explicitly
                    # evaluated above because model.forward does not apply it.
                    preds_mid = self(
                        protein_pos=protein_pos,
                        protein_v=protein_v,
                        batch_protein=batch_protein,
                        init_ligand_pos=x_s_i,
                        init_ligand_v=current_input_v,  # FROZEN (policy A)
                        batch_ligand=batch_ligand,
                        time_step=s_i_graph,
                        hbap_protein=hbap_protein,
                        hbap_ligand=hbap_ligand,
                    )
                    pos0_midpoint = preds_mid['pred_ligand_pos']
                    # Stage 5: final 2S update combining both predictions
                    pos = self._dpm_solver_pp_2s_step(
                        pos0_current=pos0_current,
                        pos0_midpoint=pos0_midpoint,
                        time_step=t_graph,
                        prev_timestep=prev_timestep,
                        midpoint_timestep=s_i_graph,
                        batch_ligand=batch_ligand,
                        ligand_pos=ligand_pos,
                        shift_term=shift_term_t,
                        shift_term_target=shift_term_target,
                    )
                    pos0_from_e = pos0_current
                    solver_mean = pos
                # 2S is singlestep: no buffer maintenance.
            else:
                raise ValueError(
                    f"Unknown solver {solver!r}. "
                    f"Expected 'ddim', 'dpm_solver', 'dpm_solver_pp', or "
                    f"'dpm_solver_pp_2s'."
                )

            if is_final_step:
                # Finalization below returns x0 directly rather than the
                # nominal t=0 solver sample.  Keep Motion diagnostics aligned
                # with the coordinate state that is actually emitted.
                solver_mean = pos0_from_e

            # The deterministic/conditional solver mean is the coordinate
            # quantity relevant to type-commit readiness.  It includes both
            # the diffusion update and S_target-S_current, but excludes the
            # fresh DDIM random draw.
            solver_mean_displacement = solver_mean - ligand_pos

            # Keep the old de-shifted residual for explicit reproducibility
            # and diagnostics.  It is no longer the default Motion metric.
            alpha_prod_t = self.alphas_cumprod.index_select(0, t_graph)
            alpha_prod_t_expanded = alpha_prod_t[batch_ligand]
            beta_prod_t_expanded = 1 - alpha_prod_t_expanded
            
            # Compute shift term for epsilon calculation (must match ddim_step logic)
            # epsilon_hat = (x_t - sqrt(a_t)*x0_hat - S_t) / sqrt(1-a_t)
            pred_epsilon = (
                ligand_pos - alpha_prod_t_expanded.unsqueeze(-1) ** 0.5 * pos0_from_e - shift_term_t
            ) / (beta_prod_t_expanded.unsqueeze(-1) ** 0.5 + 1e-8)
            solver_mean_displacement_norm = torch.linalg.vector_norm(
                solver_mean_displacement, ord=2, dim=-1
            )
            legacy_residual_norm = torch.linalg.vector_norm(
                pred_epsilon * torch.sqrt(beta_prod_t_expanded).unsqueeze(-1),
                ord=2,
                dim=-1,
            )
            
            # Dynamic Confidence-based DNDM step
            v0_from_e = preds['pred_ligand_v']
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            prob_ligand_v = torch.exp(log_ligand_v_recon)
            
            # Compute confidence from multiple sources
            confidence_components = {}
            
            if 'prob' in confidence_modes:
                confidence_components['prob'] = self._compute_prob_confidence(prob_ligand_v)
            
            if 'stability' in confidence_modes:
                if previous_prob_distribution is None:
                    num_classes = prob_ligand_v.shape[-1]
                    uniform_dist = torch.ones_like(prob_ligand_v) / num_classes
                    stability_conf = self._compute_stability_confidence(prob_ligand_v, uniform_dist)
                else:
                    stability_conf = self._compute_stability_confidence(prob_ligand_v, previous_prob_distribution)
                confidence_components['stability'] = stability_conf
            
            if 'motion' in confidence_modes:
                if motion_metric == 'solver_mean_step':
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
                    motion_distance = (
                        solver_mean_displacement_norm / motion_schedule_divisor
                    )
                else:
                    motion_conf = self._compute_motion_confidence(
                        pred_epsilon=pred_epsilon,
                        beta_prod_t=beta_prod_t_expanded,
                        temperature=motion_temperature,
                    )
                    motion_distance = legacy_residual_norm
                motion_conf = self._apply_motion_late_relaxation(
                    motion_conf,
                    step_idx=step_idx,
                    num_steps=num_steps,
                    relax_start=motion_late_relax_start,
                )
                confidence_components['motion'] = motion_conf
            
            # Combine all confidence scores using geometric mean
            confidence_scores = self._combine_confidences(confidence_components)

            # Physics-Guided Confidence Refinement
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
                confidence_scores = confidence_scores * discount_factor

            if apply_neighbor_smoothing:
                neighbor_conf = self._compute_spatial_neighbor_confidence(
                    ligand_pos=ligand_pos,
                    current_confidence=confidence_scores,
                    has_transitioned=has_transitioned,
                    batch_ligand=batch_ligand,
                    sigma=smoothing_sigma
                )
                
                mask_update = ~has_transitioned
                confidence_scores[mask_update] = (
                    (1.0 - neighbor_smoothing_weight) * confidence_scores[mask_update] + 
                    neighbor_smoothing_weight * neighbor_conf[mask_update]
                )
            
            # Update previous_prob_distribution for next iteration
            previous_prob_distribution = prob_ligand_v.detach().clone()
            
            # Sample v_0_pred using gumbel or argmax for actual sampling
            if use_gumbel:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(log_ligand_v_recon) + 1e-30) + 1e-30)
                v_0_pred_sampling = (log_ligand_v_recon + gumbel_noise).argmax(dim=-1)
            else:
                v_0_pred_sampling = log_ligand_v_recon.argmax(dim=-1)
            
            # For BapNet: ALWAYS argmax (deterministic)
            v_0_pred_for_bapnet = log_ligand_v_recon.argmax(dim=-1)
            
            # Track which atoms should transition at this step
            should_transition_now = torch.zeros_like(has_transitioned)

            # Per-timestep motion confidence stats (Fix-now row 1.28; mirrors
            # TargetDiff lines ~2790-2798)
            timestep_motion_stats = None
            if motion_confidence_stats is not None:
                timestep_motion_stats = {
                    't': t_scalar,
                    'target_t': prev_t_scalar,
                    'motion_metric': motion_metric,
                    'motion_late_relax_start': motion_late_relax_start,
                    'motion_late_relax_weight': (
                        self._motion_late_relaxation_weight(
                            step_idx, num_steps, motion_late_relax_start
                        )
                    ),
                    'molecules': {},
                }

            # Per-timestep stability confidence stats (Fix-now row 1.28;
            # mirrors TargetDiff lines ~2790-2798)
            timestep_stability_stats = None
            if stability_confidence_stats is not None:
                timestep_stability_stats = {'t': t_scalar, 'molecules': {}}

            # Process each molecule separately
            for graph_idx in range(num_graphs):
                molecule_mask = (batch_ligand == graph_idx)
                molecule_indices = torch.where(molecule_mask)[0]

                not_transitioned_mask = ~has_transitioned[molecule_mask]
                available_indices = molecule_indices[not_transitioned_mask]
                num_remaining = len(available_indices)

                if num_remaining == 0:
                    continue

                # Sample k: number of atoms to attempt updating at this step
                if is_final_step:
                    k = num_remaining
                else:
                    remaining_steps = len(timesteps) - step_idx
                    if remaining_steps > 1:
                        p = transition_hazard[step_idx].item()
                        k = self._sample_commit_count(
                            num_remaining, p, ligand_v.device
                        )
                    else:
                        k = num_remaining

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
                    # Legacy behavior: top-k and threshold both use the
                    # geometrically combined confidence.
                    available_confidence = confidence_scores[available_indices]
                    if k >= num_remaining:
                        atoms_to_consider = available_indices
                    else:
                        _, top_k_local_indices = torch.topk(available_confidence, k=k)
                        atoms_to_consider = available_indices[top_k_local_indices]

                    confidence_mask = confidence_scores[atoms_to_consider] >= threshold
                    atoms_to_transition = atoms_to_consider[confidence_mask]

                # Record the atoms that the sampler actually committed, after
                # combined-confidence ranking and thresholding.  The previous
                # telemetry silently reported a different Motion-only top-k.
                if timestep_motion_stats is not None:
                    available_step = solver_mean_displacement_norm[
                        available_indices
                    ]
                    available_legacy = legacy_residual_norm[available_indices]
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
                        probability_eligible = int(
                            probability_mask.sum().item()
                        )
                        if motion_selection_policy == 'prob_floor_motion_gate':
                            available_rank_score = (
                                available_probability
                                * motion_conf[available_indices]
                            )
                            gate_mask = probability_mask & (
                                available_rank_score >= float(threshold) ** 2
                            )
                            motion_gate_eligible = int(gate_mask.sum().item())

                    if motion_selection_policy == 'prob_floor_motion_gate':
                        selection_mode = 'probability_floor_then_motion_gate'
                    elif motion_selection_policy == 'prob_floor_rerank':
                        selection_mode = (
                            'probability_floor_then_motion_clash_rerank'
                            if apply_clash_discount
                            else 'probability_floor_then_motion_rerank'
                        )
                    else:
                        selection_mode = 'combined_topk_then_threshold'

                    timestep_motion_stats['molecules'][f'mol_{graph_idx}'] = {
                        'is_final_step': bool(is_final_step),
                        'num_available_atoms': int(num_remaining),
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
                        'committed_clash_rank_discounts': (
                            clash_discount[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'committed_solver_mean_displacements_angstrom': (
                            solver_mean_displacement_norm[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'committed_legacy_residuals_angstrom': (
                            legacy_residual_norm[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'available_mean_solver_mean_displacement_angstrom': (
                            float(available_step.mean().item())
                        ),
                        'available_mean_legacy_residual_angstrom': (
                            float(available_legacy.mean().item())
                        ),
                        'motion_metric': motion_metric,
                        'motion_schedule_scale': motion_schedule_scale,
                        'motion_selection_policy': motion_selection_policy,
                        'motion_probability_floor': (
                            resolved_motion_probability_floor
                        ),
                        'motion_rank_weight': float(motion_rank_weight),
                        'motion_late_relax_start': motion_late_relax_start,
                        'num_probability_eligible': probability_eligible,
                        'num_motion_gate_eligible': motion_gate_eligible,
                        'committed_motion_distances': (
                            motion_distance[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'selection_mode': selection_mode,
                    }

                if timestep_stability_stats is not None:
                    available_stability = stability_conf[available_indices]
                    timestep_stability_stats['molecules'][f'mol_{graph_idx}'] = {
                        'num_available_atoms': int(num_remaining),
                        'num_requested': int(k),
                        'num_considered': int(atoms_to_consider.numel()),
                        'num_committed': int(atoms_to_transition.numel()),
                        'committed_atom_indices': (
                            atoms_to_transition.detach().cpu().tolist()
                        ),
                        'committed_stability_confidences': (
                            stability_conf[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'committed_combined_confidences': (
                            confidence_scores[atoms_to_transition]
                            .detach().cpu().tolist()
                        ),
                        'available_mean_stability': float(
                            available_stability.mean().item()
                        ),
                        'selection_mode': 'combined_topk_then_threshold',
                    }

                should_transition_now[atoms_to_transition] = True

            # Append per-timestep stats to outer lists (Fix-now row 1.32;
            # mirrors TargetDiff lines ~2918-2922)
            if motion_confidence_stats is not None:
                motion_confidence_stats.append(timestep_motion_stats)

            if stability_confidence_stats is not None:
                stability_confidence_stats.append(timestep_stability_stats)

            # Update transitioned_v and has_transitioned (use sampled version)
            transitioned_v_new = transitioned_v.clone()
            transitioned_v_new[should_transition_now] = v_0_pred_sampling[should_transition_now]
            
            has_transitioned_new = has_transitioned | should_transition_now
            
            v_updated = torch.where(has_transitioned_new, transitioned_v_new, ligand_v)
            v_0_estimate = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_sampling)
            
            # For BapNet: deterministic version
            v_0_estimate_for_bapnet = torch.where(has_transitioned_new, transitioned_v_new, v_0_pred_for_bapnet)
            
            # Update states for next iteration
            transitioned_v = transitioned_v_new
            has_transitioned = has_transitioned_new
            
            # IPDiff specific: Extract BapNet features using deterministic v_0_estimate
            gt_protein_pos = protein_pos.detach()
            gt_protein_v = protein_v.detach()
            gt_protein_a_h = torch.argmax(gt_protein_v[:, :6], dim=1)
            gt_protein_r_h = torch.argmax(gt_protein_v[:, 6:26], dim=1)
            
            pred_ligand_pos = pos0_from_e.detach()
            # Use deterministic v_0_estimate for BapNet
            pred_lig_a_h = v_0_estimate_for_bapnet.detach()
            
            if net_cond is not None:
                hbap_ligand, hbap_protein = net_cond.extract_features_chunked(
                    pred_ligand_pos, gt_protein_pos, pred_lig_a_h, 
                    gt_protein_a_h, gt_protein_r_h, 
                    batch_ligand, batch_protein,
                    max_graphs_per_chunk=bapnet_feature_chunk_size,
                )
                hbap_ligand, hbap_protein = hbap_ligand.detach(), hbap_protein.detach()
            
            # Cache the exact S_s that generated the next state.  Do not
            # recompute it after BAP features change: the next solver must
            # subtract the shift that is actually present in x_s.
            shift_term_t = shift_term_target
            
            # Finalization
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

        # Save statistics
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
            'sampling_config': {
                'num_steps': int(num_steps),
                'schedule': schedule,
                'beta': float(beta),
                'solver': solver,
                'eta': float(eta),
                'confidence_modes': list(confidence_modes),
                'threshold': float(threshold),
                'use_gumbel': bool(use_gumbel),
                'motion_metric': motion_metric,
                'motion_temperature': float(motion_temperature),
                'motion_schedule_scale': motion_schedule_scale,
                'motion_selection_policy': motion_selection_policy,
                'motion_probability_floor': (
                    resolved_motion_probability_floor
                    if motion_selection_policy in motion_floor_policies
                    else None
                ),
                'motion_rank_weight': float(motion_rank_weight),
                'bapnet_feature_chunk_size': (
                    int(bapnet_feature_chunk_size)
                    if bapnet_feature_chunk_size is not None else None
                ),
                'apply_clash_discount': bool(apply_clash_discount),
                'ligand_clash_threshold': float(ligand_clash_threshold),
                'protein_clash_threshold': float(protein_clash_threshold),
                'clash_sigmoid_slope': float(clash_sigmoid_slope),
                'apply_neighbor_smoothing': bool(apply_neighbor_smoothing),
                'neighbor_smoothing_weight': float(neighbor_smoothing_weight),
                'smoothing_sigma': float(smoothing_sigma),
                'pos_only': bool(pos_only),
            },
        }


def extract(coef, t, batch):
    out = coef[t][batch]
    return out.unsqueeze(-1)
