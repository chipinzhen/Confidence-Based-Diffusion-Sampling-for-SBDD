# DNDM (Discrete Non-autoregressive Diffusion Model) acceleration for DecompDiff.
# Inherits from DecompScorePosNet3D; adds DDIM + confidence-based discrete transitions.

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import utils.guidance_funcs as guidance
from models.decompdiff import DecompScorePosNet3D, center_pos
from models.transitions import index_to_log_onehot, log_sample_categorical
from models.common import extract


class DecompScorePosNet3D_DNDM(DecompScorePosNet3D):
    """DecompDiff with DNDM acceleration: DDIM for positions + confidence-based
    discrete transitions for atom types and bond types."""

    # ------------------------------------------------------------------
    # DDIM step adapted for decomposed prior
    # ------------------------------------------------------------------
    def ddim_step_decomp(self, preds, t_graph, prev_t_graph, batch_ligand,
                         ligand_pos, ligand_decomp_batch, prior_centers, prior_stds,
                         eta=1.0):
        """DDIM update in prior-centered space.

        Returns:
            pos0_from_e:      predicted clean position x_0
            prev_sample_pos:  denoised position x_{t-1}
            prev_sample_mean: mean of x_{t-1} (before noise), for drift correction
            std_dev_t:        per-atom std used to add noise
            pred_epsilon:     predicted noise (for motion confidence)
            beta_prod_t:      1 - alpha_cumprod_t per atom
        """
        t_expanded = t_graph[batch_ligand]
        prev_t_expanded = prev_t_graph[batch_ligand]

        dev = ligand_pos.device
        alpha_prod_t = self.alphas_cumprod.to(dev).index_select(0, t_expanded)
        alpha_prod_t_prev = self.alphas_cumprod.to(dev).index_select(0, prev_t_expanded)
        beta_prod_t = 1.0 - alpha_prod_t
        beta_prod_t_prev = 1.0 - alpha_prod_t_prev

        # Predicted x_0
        if self.model_mean_type == 'C0':
            pos0_from_e = preds['pred_ligand_pos']
        elif self.model_mean_type == 'noise':
            pred_noise = preds['pred_ligand_pos'] - ligand_pos
            pos0_from_e = self._predict_x0_from_eps(
                xt=ligand_pos, eps=pred_noise, t=t_graph, batch=batch_ligand)
        else:
            raise ValueError(self.model_mean_type)

        # Per-atom prior parameters
        batch_centers = prior_centers[ligand_decomp_batch]
        batch_stds = prior_stds[ligand_decomp_batch]

        # Work in centered space
        xt_shifted = ligand_pos - batch_centers
        x0_shifted = pos0_from_e - batch_centers

        # Predict epsilon in centered space (accounting for prior std)
        pred_epsilon = (xt_shifted - alpha_prod_t.unsqueeze(-1).sqrt() * x0_shifted) / \
                       (beta_prod_t.unsqueeze(-1).sqrt() * batch_stds + 1e-8)

        # DDIM variance
        variance = (beta_prod_t_prev / beta_prod_t) * (1.0 - alpha_prod_t / alpha_prod_t_prev)
        std_dev_t = eta * variance.sqrt()

        # Direction term (in centered space, with prior std)
        pred_direction = (1.0 - alpha_prod_t_prev.unsqueeze(-1) - std_dev_t.unsqueeze(-1) ** 2) \
            .clamp(min=0).sqrt() * pred_epsilon * batch_stds

        # Mean in world space
        prev_sample_mean = alpha_prod_t_prev.unsqueeze(-1).sqrt() * x0_shifted \
                           + pred_direction + batch_centers

        # Add noise
        noise = torch.randn_like(ligand_pos)
        prev_sample_pos = prev_sample_mean + std_dev_t.unsqueeze(-1) * noise * batch_stds

        return pos0_from_e, prev_sample_pos, prev_sample_mean, std_dev_t, pred_epsilon, beta_prod_t

    # ------------------------------------------------------------------
    # Confidence computation helpers (ported from TargetDiff DNDM)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_prob_confidence(prob_distribution):
        """Max probability confidence. Shape: [N]."""
        confidence, _ = prob_distribution.max(dim=-1)
        return confidence

    @staticmethod
    def _compute_stability_confidence(current_prob, previous_prob):
        """L1-distance based stability. Range [0,1]."""
        l1_dist = torch.abs(current_prob - previous_prob).sum(dim=-1)
        return 1.0 - torch.clamp(l1_dist / 2.0, 0.0, 1.0)

    @staticmethod
    def _compute_motion_confidence(pred_epsilon, beta_prod_t, temperature=1.0):
        """Exponential decay of predicted physical displacement."""
        scale_factor = torch.sqrt(beta_prod_t).unsqueeze(-1)
        physical_motion = pred_epsilon * scale_factor
        motion_norm = torch.norm(physical_motion, p=2, dim=-1)
        return torch.exp(-motion_norm / temperature)

    @staticmethod
    def _combine_confidences(confidence_dict):
        """Geometric mean of multiple confidence scores."""
        vals = list(confidence_dict.values())
        if len(vals) == 1:
            return vals[0]
        product = torch.ones_like(vals[0])
        for c in vals:
            product = product * c
        return torch.pow(product, 1.0 / len(vals))

    def _compute_clash_discount(self, ligand_pos, protein_pos, batch_ligand, batch_protein,
                                ligand_clash_threshold=1.0, protein_clash_threshold=2.5,
                                clash_sigmoid_slope=100.0):
        """Sigmoid steric clash penalty."""
        alpha = clash_sigmoid_slope
        N = ligand_pos.shape[0]
        # Ligand-ligand
        d_ll = torch.cdist(ligand_pos, ligand_pos)
        batch_mask_ll = (batch_ligand.unsqueeze(1) == batch_ligand.unsqueeze(0))
        diag_mask = torch.eye(N, device=ligand_pos.device).bool()
        d_ll = d_ll.masked_fill(~batch_mask_ll | diag_mask, float('inf'))
        min_dist_ll, _ = d_ll.min(dim=-1)
        discount_ll = torch.sigmoid(alpha * (min_dist_ll - ligand_clash_threshold))
        # Ligand-protein
        d_lp = torch.cdist(ligand_pos, protein_pos)
        batch_mask_lp = (batch_ligand.unsqueeze(1) == batch_protein.unsqueeze(0))
        d_lp = d_lp.masked_fill(~batch_mask_lp, float('inf'))
        min_dist_lp, _ = d_lp.min(dim=-1)
        discount_lp = torch.sigmoid(alpha * (min_dist_lp - protein_clash_threshold))
        return torch.min(discount_ll, discount_lp)

    def _compute_spatial_neighbor_confidence(self, ligand_pos, current_confidence,
                                             has_transitioned, batch_ligand, k=4):
        """k-NN inverse-distance weighted neighbor confidence."""
        ref_confidence = current_confidence.clone()
        if has_transitioned is not None:
            ref_confidence[has_transitioned] = 1.0
        dists = torch.cdist(ligand_pos, ligand_pos)
        batch_mask = (batch_ligand.unsqueeze(1) == batch_ligand.unsqueeze(0))
        diag_mask = torch.eye(ligand_pos.shape[0], device=ligand_pos.device).bool()
        masked_dists = dists.clone()
        masked_dists[~batch_mask | diag_mask] = float('inf')
        k_actual = min(k, ligand_pos.shape[0] - 1)
        if k_actual <= 0:
            return ref_confidence
        topk_dists, topk_indices = torch.topk(masked_dists, k=k_actual, dim=-1, largest=False)
        eps = 0.01
        knn_weights = 1.0 / (topk_dists + eps)
        knn_weights = knn_weights * (~torch.isinf(topk_dists)).float()
        weights = torch.zeros_like(dists)
        weights.scatter_(1, topk_indices, knn_weights)
        weighted_sum = torch.matmul(weights, ref_confidence.unsqueeze(-1)).squeeze(-1)
        weight_norm = weights.sum(dim=-1) + 1e-6
        smoothed = weighted_sum / weight_norm
        no_neighbor = (weights.sum(dim=-1) < 1e-6)
        smoothed[no_neighbor] = ref_confidence[no_neighbor]
        return smoothed

    # ------------------------------------------------------------------
    # Schedule helpers (ported from TargetDiff per CONTEXT D-26 items 2+5)
    # ------------------------------------------------------------------
    def _build_sampling_timesteps(self, num_steps, schedule='uniform', beta=1.0):
        """Construct the descending timestep tensor for DNDM sampling.

        Byte-identical port of
        targetdiff/models/molopt_score_model_dndm.py::_build_sampling_timesteps
        (lines 2295-2375 as of Phase 3.2 Plan 03.2-02). Preserves the uniform
        branch bit-for-bit with the pre-port inline expression at DecompDiff
        decompdiff_dndm.py:219-228 so that default behavior is unchanged.

        Per CONTEXT D-26 item 5: REPLACES the DecompDiff inline timestep
        construction so --schedule coupling_aware takes effect.

        Args:
            num_steps: int, target number of sampling steps (K).
            schedule: 'uniform' (default - preserves prior behavior) or
                'coupling_aware'.
            beta: float, used only when schedule='coupling_aware'.

        Returns:
            timesteps: torch.long 1-D tensor on self.alphas_cumprod.device.
                DESCENDING with last element 0.

        Raises:
            ValueError: if `schedule` is neither 'uniform' nor 'coupling_aware'.
        """
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))

        if schedule == 'uniform':
            # PRESERVED VERBATIM from the previous inline block (DecompDiff
            # decompdiff_dndm.py pre-Plan-03.2-02 lines 219-228). Must remain
            # bit-identical so default --schedule uniform is unchanged.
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

    def _dpm_solver_pp_step(self, pos0_from_e, prev_pos0_from_e,
                            time_step, prev_timestep, prev_prev_timestep,
                            batch_ligand, ligand_pos):
        """DPM-Solver++ 2nd-order multistep position update (data prediction mode).

        Byte-identical port of
        targetdiff/models/molopt_score_model_dndm.py::_dpm_solver_pp_step
        (lines 948-1043 as of Phase 3.2 Plan 03.2-02). Kept for helper parity
        per CONTEXT D-26 item 2 even though DecompDiff's current solver
        dispatch only wires 'ddim' (D-05 drops 2S). Future extensions can
        enable additional solvers without re-porting.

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

    # ------------------------------------------------------------------
    # Main DNDM sampling pipeline
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_diffusion_DNDM(
            self,
            # === same interface as sample_diffusion ===
            protein_pos, protein_v, batch_protein, protein_group_idx,
            init_ligand_pos, init_ligand_v, ligand_v_aux, batch_ligand, ligand_group_idx,
            prior_centers, prior_stds, prior_num_atoms, batch_prior, prior_group_idx,
            ligand_decomp_batch, ligand_decomp_index,
            ligand_atom_mask=None,
            ligand_fc_bond_index=None, init_ligand_fc_bond_type=None, batch_ligand_bond=None,
            center_pos_mode=None,
            energy_drift_opt=None,
            full_protein_pos=None, full_batch_protein=None,
            # === DNDM-specific parameters ===
            num_steps=50,
            eta=1.0,
            threshold=0.8,
            bond_threshold=0.8,
            use_gumbel=True,
            confidence_modes=None,
            apply_clash_discount=False,
            apply_neighbor_smoothing=False,
            neighbor_smoothing_weight=0.1,
            ligand_clash_threshold=1.0,
            protein_clash_threshold=2.5,
            clash_sigmoid_slope=100.0,
            motion_temperature=1.0,
            random_transition=False,
            # === Phase 03.4 Plan 03.4-01 D-04: no_confidence basic-pipeline-equivalent branch ===
            # When True, atom + bond selection inside the per-step loop is replaced by a
            # multinomial pre-sampled transition step (mirrors TD/IPDiff basic pipeline);
            # bond-consistency-check remains UNCONDITIONAL to preserve the both_atoms_frozen
            # invariant (Phase 03.2 D-26 item 7 / Pitfall 2). Default False = pre-edit
            # bit-identical behavior.
            no_confidence: bool = False,
            # === Phase 3.2 Plan 03.2-02: schedule/beta/solver plumbing (D-26 items 3-6) ===
            schedule='uniform',
            beta=1.0,
            solver='ddim',
    ):
        """DNDM-accelerated sampling: DDIM positions + confidence-based atom/bond transitions."""

        if confidence_modes is None:
            confidence_modes = ['prob']
        allowed = {'prob', 'stability', 'motion'}
        unknown = set(confidence_modes) - allowed
        if unknown:
            raise ValueError(f"Unknown confidence_modes={sorted(unknown)}. Allowed: {sorted(allowed)}")

        # Phase 3.2 Plan 03.2-02 D-26 items 3-4: method-entry shim.
        # logsnr -> coupling_aware beta=0 remap (Phase 1 Plan 01-03 precedent;
        # IPDiff Plan 03.1-02 analog). Keeps the internal dispatch 2-branch
        # (uniform / coupling_aware) while exposing 3 names at the CLI.
        if schedule == 'logsnr':
            schedule = 'coupling_aware'
            beta = 0.0
        # D-05: Phase 3.2 DecompDiff restricts solver to 'ddim'. No 2S code
        # path ported (D-28). Fail-loud guard against accidental future grid
        # entries.
        if solver != 'ddim':
            raise ValueError(
                f"DecompDiff fast sampling supports solver='ddim' only (got "
                f"{solver!r})."
            )

        device = init_ligand_pos.device
        num_graphs = batch_protein.max().item() + 1

        # Center positions
        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        prior_centers = prior_centers - offset[batch_prior]

        ligand_pos = init_ligand_pos
        ligand_v = init_ligand_v
        ligand_bond = init_ligand_fc_bond_type

        # ------ Timestep schedule ------
        # Phase 3.2 Plan 03.2-02 D-26 item 5: delegate to ported helper.
        # Uniform branch is bit-identical to the previous inline construction;
        # coupling_aware branch enables --schedule coupling_aware / logsnr.
        num_steps = int(min(max(1, num_steps), int(self.num_timesteps)))
        timesteps = self._build_sampling_timesteps(num_steps, schedule=schedule, beta=beta)
        timesteps = timesteps.to(device).long()

        # ------ Transition probability schedule (from atom cosine alpha schedule) ------
        log_alphas_cumprod_v = self.atom_type_trans.log_alphas_cumprod_v.to(device)
        tau = torch.exp(log_alphas_cumprod_v.index_select(0, timesteps))
        tau_prev = torch.cat([tau[1:], torch.ones_like(tau[:1])])
        transition_probability = tau_prev - tau

        # Bond transition probability (from bond cosine schedule)
        log_alphas_cumprod_b = self.bond_type_trans.log_alphas_cumprod_v.to(device)
        tau_b = torch.exp(log_alphas_cumprod_b.index_select(0, timesteps))
        tau_b_prev = torch.cat([tau_b[1:], torch.ones_like(tau_b[:1])])
        bond_transition_probability = tau_b_prev - tau_b

        # === Phase 03.4 D-04: no_confidence pre-sampled transition steps ===
        # Mirrors TD/IPDiff basic pipeline pattern (multinomial draw over per-step
        # transition probabilities; atoms/bonds whose pre-assigned step matches
        # the current loop t are committed via dndm_step + frozen).
        update_indexs_v = None
        update_indexs_b = None
        if no_confidence:
            indices_v = torch.multinomial(
                transition_probability,
                num_samples=ligand_v.shape[0],
                replacement=True,
            )
            update_indexs_v = timesteps[indices_v]
            if ligand_bond is not None:
                indices_b = torch.multinomial(
                    bond_transition_probability,
                    num_samples=ligand_bond.shape[0],
                    replacement=True,
                )
                update_indexs_b = timesteps[indices_b]

        # ------ Initialize transition tracking ------
        has_transitioned_v = torch.zeros(ligand_v.shape[0], dtype=torch.bool, device=device)
        transitioned_v = torch.zeros_like(ligand_v, dtype=torch.long)
        has_transitioned_b = None
        transitioned_b = None
        bond_checked = None
        if ligand_bond is not None:
            has_transitioned_b = torch.zeros(ligand_bond.shape[0], dtype=torch.bool, device=device)
            transitioned_b = torch.zeros_like(ligand_bond, dtype=torch.long)
            bond_checked = torch.zeros(ligand_bond.shape[0], dtype=torch.bool, device=device)

        # Trajectory storage
        pos_traj, v_traj, bond_traj = [], [], []
        v0_pred_traj, bt_pred_traj = [], []

        previous_prob_distribution = None

        # ====== Main sampling loop ======
        for step_idx, t in enumerate(tqdm(timesteps, desc='DNDM sampling', total=len(timesteps))):
            t_scalar = int(t.item())
            # Phase 3.2 Plan 03.2-02 D-26 item 6: schedule-agnostic prev timestep.
            # Old uniform-hardcoded form (max of t_scalar minus stride vs zero)
            # silently breaks coupling_aware / logSNR schedules because they
            # do not have a constant stride. Mirrors IPDiff Plan 03.1-02
            # EDIT C.4 at IPDiff line 2193.
            if step_idx + 1 < len(timesteps):
                prev_t_scalar = int(timesteps[step_idx + 1].item())
            else:
                prev_t_scalar = 0
            is_final_step = (t_scalar == 0)

            t_graph = torch.full((num_graphs,), t_scalar, dtype=torch.long, device=device)
            prev_t_graph = torch.full((num_graphs,), prev_t_scalar, dtype=torch.long, device=device)

            # Compose input: transitioned use frozen value, others use noisy value
            current_input_v = torch.where(has_transitioned_v, transitioned_v, ligand_v)
            current_input_bond = None
            if ligand_bond is not None and has_transitioned_b is not None:
                current_input_bond = torch.where(has_transitioned_b, transitioned_b, ligand_bond)

            # ---- Forward pass ----
            preds = self.forward(
                protein_pos=protein_pos, protein_v=protein_v,
                batch_protein=batch_protein, protein_group_idx=protein_group_idx,
                init_ligand_pos=ligand_pos, init_ligand_v=current_input_v,
                init_ligand_v_aux=ligand_v_aux,
                batch_ligand=batch_ligand, ligand_group_idx=ligand_group_idx,
                ligand_fc_bond_index=ligand_fc_bond_index,
                init_ligand_fc_bond_type=current_input_bond,
                prior_centers=prior_centers, prior_stds=prior_stds,
                batch_prior=batch_prior, prior_group_idx=prior_group_idx,
                ligand_atom_mask=ligand_atom_mask, time_step=t_graph
            )

            # ---- DDIM step for positions ----
            pos0_from_e, prev_sample_pos, prev_sample_mean, std_dev_t, pred_epsilon, beta_prod_t = \
                self.ddim_step_decomp(
                    preds, t_graph, prev_t_graph, batch_ligand,
                    ligand_pos, ligand_decomp_batch, prior_centers, prior_stds,
                    eta=eta)

            # ---- Energy drift (same logic as original DDPM, applied to DDIM mean) ----
            if energy_drift_opt is not None:
                all_energy_grad = 0.
                xt = ligand_pos.detach().requires_grad_(True)
                for drift_cfg in energy_drift_opt:
                    energy_grad = 0.
                    if drift_cfg['type'] == 'center_prox':
                        with torch.enable_grad():
                            energy = guidance.compute_center_prox_loss(
                                xt, prior_centers[ligand_decomp_batch])
                            energy_grad = torch.autograd.grad(energy, xt)[0]
                    elif drift_cfg['type'] == 'armsca_prox':
                        with torch.enable_grad():
                            energy, n_valid = guidance.compute_batch_armsca_prox_loss(
                                xt, batch_ligand, ligand_decomp_index,
                                min_d=drift_cfg['min_d'], max_d=drift_cfg['max_d'])
                            if n_valid > 0:
                                energy_grad = torch.autograd.grad(energy, xt)[0]
                                if drift_cfg.get('scale', False):
                                    energy_grad *= extract(self.pos_score_coef, t_graph, batch_ligand)
                            else:
                                energy_grad = 0.
                    elif drift_cfg['type'] == 'clash':
                        with torch.enable_grad():
                            ori_x0 = xt + offset[batch_ligand]
                            energy = guidance.compute_batch_clash_loss(
                                full_protein_pos, ori_x0, full_batch_protein, batch_ligand,
                                sigma=drift_cfg['sigma'], surface_ct=drift_cfg['gamma'])
                            energy_grad = torch.autograd.grad(energy, xt)[0]
                            if drift_cfg.get('scale', False):
                                energy_grad *= extract(self.pos_score_coef, t_graph, batch_ligand)
                    else:
                        raise ValueError(drift_cfg['type'])
                    all_energy_grad += energy_grad

                # Correct DDIM mean and recompute sample
                prev_sample_mean = prev_sample_mean - all_energy_grad
                batch_stds = prior_stds[ligand_decomp_batch]
                noise = torch.randn_like(ligand_pos)
                prev_sample_pos = prev_sample_mean + std_dev_t.unsqueeze(-1) * noise * batch_stds

            # ===================================================
            # Atom type: confidence-based transition
            # ===================================================
            v0_from_e = preds['pred_ligand_v']
            log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
            prob_ligand_v = torch.exp(log_ligand_v_recon)

            # -- Compute confidence --
            if not random_transition:
                alpha_prod_t_atoms = self.alphas_cumprod.to(device).index_select(0, t_graph)[batch_ligand]
                beta_prod_t_atoms = 1.0 - alpha_prod_t_atoms

                conf_components = {}
                if 'prob' in confidence_modes:
                    conf_components['prob'] = self._compute_prob_confidence(prob_ligand_v)
                if 'stability' in confidence_modes:
                    if previous_prob_distribution is None:
                        uniform = torch.ones_like(prob_ligand_v) / prob_ligand_v.shape[-1]
                        conf_components['stability'] = self._compute_stability_confidence(prob_ligand_v, uniform)
                    else:
                        conf_components['stability'] = self._compute_stability_confidence(
                            prob_ligand_v, previous_prob_distribution)
                if 'motion' in confidence_modes:
                    conf_components['motion'] = self._compute_motion_confidence(
                        pred_epsilon, beta_prod_t_atoms, temperature=motion_temperature)

                confidence_scores = self._combine_confidences(conf_components)

                # Physics refinement
                if apply_clash_discount:
                    discount = self._compute_clash_discount(
                        ligand_pos, protein_pos, batch_ligand, batch_protein,
                        ligand_clash_threshold, protein_clash_threshold,
                        clash_sigmoid_slope=clash_sigmoid_slope)
                    confidence_scores = confidence_scores * discount
                if apply_neighbor_smoothing:
                    neighbor_conf = self._compute_spatial_neighbor_confidence(
                        ligand_pos, confidence_scores, has_transitioned_v, batch_ligand)
                    mask_upd = ~has_transitioned_v
                    confidence_scores[mask_upd] = (
                        (1.0 - neighbor_smoothing_weight) * confidence_scores[mask_upd] +
                        neighbor_smoothing_weight * neighbor_conf[mask_upd])

            previous_prob_distribution = prob_ligand_v.detach().clone()

            # -- Sample v_0 prediction --
            if use_gumbel:
                v_0_pred = log_sample_categorical(log_ligand_v_recon)
            else:
                v_0_pred = log_ligand_v_recon.argmax(dim=-1)

            # -- Per-molecule atom transition selection --
            if no_confidence:
                # === Phase 03.4 D-04: pre-assigned transition step matches current t_scalar.
                # Atoms whose pre-sampled timestep equals the current loop t commit
                # this step; on the final step force any not-yet-transitioned atoms
                # to commit (ensures all atoms have a final value). update_indexs_v
                # is computed before the loop via torch.multinomial(transition_probability).
                should_transition_v = (update_indexs_v == t_scalar)
                if is_final_step:
                    should_transition_v = should_transition_v | (~has_transitioned_v)
            else:
                should_transition_v = torch.zeros_like(has_transitioned_v)
                for graph_idx in range(num_graphs):
                    mol_mask = (batch_ligand == graph_idx)
                    mol_indices = torch.where(mol_mask)[0]
                    available_mask = ~has_transitioned_v[mol_mask]
                    available_indices = mol_indices[available_mask]
                    num_remaining = len(available_indices)
                    if num_remaining == 0:
                        continue

                    if is_final_step:
                        k = num_remaining
                    else:
                        p = transition_probability[step_idx].item()
                        k = int(torch.binomial(
                            torch.tensor(float(num_remaining), device=device),
                            torch.tensor(p, device=device)).item())
                        k = max(1, min(k, num_remaining))

                    if random_transition:
                        # Random selection: pick k atoms randomly, no threshold
                        if is_final_step:
                            atoms_to_transition = available_indices
                        else:
                            perm = torch.randperm(num_remaining, device=device)[:k]
                            atoms_to_transition = available_indices[perm]
                    else:
                        # Top-k by confidence + threshold filter
                        if is_final_step:
                            atoms_to_consider = available_indices
                        else:
                            avail_conf = confidence_scores[available_indices]
                            if k >= num_remaining:
                                atoms_to_consider = available_indices
                            else:
                                _, topk_local = torch.topk(avail_conf, k=k)
                                atoms_to_consider = available_indices[topk_local]

                        if is_final_step:
                            atoms_to_transition = atoms_to_consider
                        else:
                            conf_mask = confidence_scores[atoms_to_consider] >= threshold
                            atoms_to_transition = atoms_to_consider[conf_mask]

                    should_transition_v[atoms_to_transition] = True

            # Apply atom transitions (UNCHANGED; both branches commit identically per D-04)
            transitioned_v[should_transition_v] = v_0_pred[should_transition_v]
            has_transitioned_v = has_transitioned_v | should_transition_v

            v0_pred_traj.append(log_ligand_v_recon.clone().cpu())

            # ===================================================
            # Bond consistency check: unfreeze frozen bonds that
            # disagree with model prediction after both atoms confirmed
            # ===================================================
            if self.bond_diffusion and ligand_bond is not None:
                log_ligand_b_recon = F.log_softmax(preds['pred_bond'], dim=-1)
                prob_ligand_b = torch.exp(log_ligand_b_recon)
                bond_conf = prob_ligand_b.max(dim=-1).values

                src, dst = ligand_fc_bond_index
                both_atoms_frozen = has_transitioned_v[src] & has_transitioned_v[dst]
                needs_check = has_transitioned_b & both_atoms_frozen & ~bond_checked

                if needs_check.any():
                    current_pred = log_ligand_b_recon[needs_check].argmax(dim=-1)
                    frozen_val = transitioned_b[needs_check]
                    disagree = (current_pred != frozen_val)
                    disagree_indices = torch.where(needs_check)[0][disagree]
                    # Unfreeze disagreeing bonds
                    has_transitioned_b[disagree_indices] = False
                    # Mark all checked bonds to prevent re-checking
                    bond_checked[needs_check] = True

            # ===================================================
            # Bond type: independent confidence-based transition
            # (same mechanism as atom type, no eligibility gate)
            # ===================================================
            if self.bond_diffusion and ligand_bond is not None:
                # Sample b_0 prediction
                if use_gumbel:
                    b_0_pred = log_sample_categorical(log_ligand_b_recon)
                else:
                    b_0_pred = log_ligand_b_recon.argmax(dim=-1)

                if no_confidence:
                    # === Phase 03.4 D-04: pre-assigned transition step matches current t_scalar.
                    # update_indexs_b is computed before the loop via
                    # torch.multinomial(bond_transition_probability). On the final step force
                    # any not-yet-transitioned bonds to commit.
                    should_transition_b = (update_indexs_b == t_scalar)
                    if is_final_step:
                        should_transition_b = should_transition_b | (~has_transitioned_b)
                else:
                    should_transition_b = torch.zeros_like(has_transitioned_b)

                    # Per-molecule bond transition selection
                    for graph_idx in range(num_graphs):
                        bond_mol_mask = (batch_ligand_bond == graph_idx)
                        bond_mol_indices = torch.where(bond_mol_mask)[0]
                        avail_mask = ~has_transitioned_b[bond_mol_mask]
                        avail_indices = bond_mol_indices[avail_mask]
                        num_remaining_b = len(avail_indices)
                        if num_remaining_b == 0:
                            continue

                        if is_final_step:
                            k_b = num_remaining_b
                        else:
                            p_b = bond_transition_probability[step_idx].item()
                            k_b = int(torch.binomial(
                                torch.tensor(float(num_remaining_b), device=device),
                                torch.tensor(p_b, device=device)).item())
                            k_b = max(1, min(k_b, num_remaining_b))

                        if random_transition:
                            if is_final_step:
                                bonds_to_transition = avail_indices
                            else:
                                perm = torch.randperm(num_remaining_b, device=device)[:k_b]
                                bonds_to_transition = avail_indices[perm]
                        else:
                            if is_final_step:
                                bonds_to_consider = avail_indices
                            else:
                                avail_conf_b = bond_conf[avail_indices]
                                if k_b >= num_remaining_b:
                                    bonds_to_consider = avail_indices
                                else:
                                    _, topk_local = torch.topk(avail_conf_b, k=k_b)
                                    bonds_to_consider = avail_indices[topk_local]

                            if is_final_step:
                                bonds_to_transition = bonds_to_consider
                            else:
                                conf_mask = bond_conf[bonds_to_consider] >= bond_threshold
                                bonds_to_transition = bonds_to_consider[conf_mask]

                        should_transition_b[bonds_to_transition] = True

                # Apply bond transitions (UNCHANGED; both branches commit identically per D-04)
                transitioned_b[should_transition_b] = b_0_pred[should_transition_b]
                has_transitioned_b = has_transitioned_b | should_transition_b

                # Assemble bond state: frozen use clean value, non-frozen keep current
                ligand_bond = torch.where(has_transitioned_b, transitioned_b, ligand_bond)

                bt_pred_traj.append(log_ligand_b_recon.clone().cpu())
                bond_traj.append(ligand_bond.clone().cpu())

            # ===================================================
            # Assemble atom state: frozen use clean value, non-frozen keep current
            # (no posterior sampling — consistent with TargetDiff DNDM)
            # ===================================================
            if is_final_step:
                # Final step: force all remaining atoms to predicted clean value
                ligand_v = torch.where(has_transitioned_v, transitioned_v, v_0_pred)
            else:
                ligand_v = torch.where(has_transitioned_v, transitioned_v, ligand_v)

            # ===================================================
            # Update position
            # ===================================================
            if is_final_step:
                ligand_pos = pos0_from_e
            else:
                ligand_pos = prev_sample_pos

            # Save trajectory (add offset back)
            ori_ligand_pos = ligand_pos + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_v.clone().cpu())

            if is_final_step:
                break

        # Add offset to final positions
        ligand_pos = ligand_pos + offset[batch_ligand]

        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'bond': ligand_bond,
            'bond_traj': bond_traj,
            'bt_traj': bt_pred_traj,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': [],
        }
