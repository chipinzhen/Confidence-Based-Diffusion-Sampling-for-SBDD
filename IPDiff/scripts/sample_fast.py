import argparse
import os
import shutil
import time

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.transforms import Compose
from torch_scatter import scatter_sum, scatter_mean
from tqdm.auto import tqdm

import utils.misc as misc
import utils.transforms as trans
from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
from models.molopt_score_model_dndm import ScorePosNet3D, log_sample_categorical
from utils.evaluation import atom_num


def _resolve_sampling_mode(schedule, beta, solver):
    """Resolve the one supported solver and the effective sparse schedule."""
    if solver != 'ddim':
        raise ValueError(
            "IPDiff accelerated confidence sampling is DDIM-only; "
            f"got solver={solver!r}."
        )
    if schedule not in {'uniform', 'coupling_aware', 'logsnr'}:
        raise ValueError(f"Unknown IPDiff sampling schedule: {schedule!r}")

    requested_schedule = schedule
    requested_beta = float(beta)
    if schedule == 'logsnr':
        schedule = 'coupling_aware'
        beta = 0.0

    return {
        'requested_schedule': requested_schedule,
        'requested_beta': requested_beta,
        'schedule': schedule,
        'beta': float(beta),
        'solver': 'ddim',
    }


def _validate_pos_only_request(pos_only, sample_num_atoms, has_reference_ligand):
    """Reject position-only requests that cannot supply one type per atom."""
    if not pos_only:
        return
    if sample_num_atoms != 'ref':
        raise ValueError(
            "pos_only=True requires sample_num_atoms='ref' so the fixed "
            "reference types and sampled coordinates have the same length."
        )
    if not has_reference_ligand:
        raise ValueError(
            "pos_only=True requires a reference ligand with fixed atom types; "
            "it is not available for an empty/arbitrary pocket input."
        )


def unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms):
    all_step_v = [[] for _ in range(n_data)]
    for v in ligand_v_traj:  # step_i
        v_array = v.cpu().numpy()
        for k in range(n_data):
            all_step_v[k].append(v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
    all_step_v = [np.stack(step_v) for step_v in all_step_v]  # num_samples * [num_steps, num_atoms_i]
    return all_step_v


def _batch_stats_save_path(path, batch_index, num_batches, stats_kind):
    """Return a non-colliding JSON path for one sampling batch.

    The model writes its statistics with ``'w'``.  Reusing one path for every
    batch therefore silently kept only the final batch.  Preserve the exact
    user-supplied path for a single batch and add a stable batch suffix when a
    run is split across multiple batches.
    """
    if path is None:
        path = f"{stats_kind}_confidence_stats.json"
    if num_batches <= 1:
        return path
    stem, extension = os.path.splitext(path)
    return f"{stem}.batch_{batch_index:04d}{extension}"


def sample_diffusion_ligand_DNDM(model, data, num_samples, batch_size=16, device='cuda:0',
                            pos_only=False, center_pos_mode='protein',
                            sample_num_atoms='prior',
                            num_steps=50,
                            eta=1.0,
                            use_gumbel=True,
                            threshold=0.8,
                            confidence_modes=None,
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
                            motion_metric='solver_mean_step',
                            motion_temperature=1.0,
                            motion_schedule_scale='none',
                            motion_selection_policy='legacy',
                            motion_probability_floor=None,
                            motion_rank_weight=1.0,
                            motion_late_relax_start=None,
                            clash_sigmoid_slope=100.0,
                            schedule='uniform', beta=1.0, solver='ddim',
                            net_cond=None,
                            cond_dim=128,
                            bapnet_feature_chunk_size=None):
    reference_types = getattr(data, 'ligand_atom_feature_full', None)
    has_reference_ligand = (
        reference_types is not None and int(reference_types.shape[0]) > 0
    )
    _validate_pos_only_request(
        pos_only, sample_num_atoms, has_reference_ligand
    )
    
    if confidence_modes is None:
        confidence_modes = ['prob']
    
    all_pred_pos, all_pred_v = [], []
    all_pred_pos_traj, all_pred_v_traj = [], []
    all_pred_v0_traj, all_pred_vt_traj = [], []
    
    time_list = []
    
    num_batch = int(np.ceil(num_samples / batch_size))
    current_i = 0
    stats_timestamp = time.strftime("%Y%m%d_%H%M%S")
    # Seconds alone collide when several pocket jobs start together.  Keep
    # one run token across all batches while making concurrent jobs distinct.
    stats_run_token = (
        f"{stats_timestamp}_pid{os.getpid()}_{time.time_ns()}"
    )
    motion_stats_base_path = motion_confidence_stats_save_path
    if save_motion_confidence_stats and motion_stats_base_path is None:
        motion_stats_base_path = (
            f"motion_confidence_stats_{stats_run_token}.json"
        )
    stability_stats_base_path = stability_confidence_stats_save_path
    if save_stability_confidence_stats and stability_stats_base_path is None:
        stability_stats_base_path = (
            f"stability_confidence_stats_{stats_run_token}.json"
        )

    # Pass absolute paths to the model so relative-path resolution cannot
    # silently move the files to a different project root.  Create requested
    # parent directories before the model opens the JSON with mode='w'.
    def prepare_stats_path(stats_path):
        if stats_path is None:
            return None
        stats_path = os.path.abspath(stats_path)
        os.makedirs(os.path.dirname(stats_path), exist_ok=True)
        return stats_path

    motion_stats_base_path = prepare_stats_path(motion_stats_base_path)
    stability_stats_base_path = prepare_stats_path(stability_stats_base_path)
    
    for i in tqdm(range(num_batch)):
        n_data = batch_size if i < num_batch - 1 else num_samples - batch_size * (num_batch - 1)
        batch = Batch.from_data_list([data.clone() for _ in range(n_data)], follow_batch=FOLLOW_BATCH).to(device)

        t1 = time.time()
        
        with torch.no_grad():
            batch_protein = batch.protein_element_batch
            
            if sample_num_atoms == 'prior':
                pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
                ligand_num_atoms = [atom_num.sample_atom_num(pocket_size).astype(int) for _ in range(n_data)]
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'ref':
                batch_ligand = batch.ligand_element_batch
                ligand_num_atoms = scatter_sum(torch.ones_like(batch_ligand), batch_ligand, dim=0).tolist()
            elif isinstance(sample_num_atoms, int):
                ligand_num_atoms = [sample_num_atoms] * n_data
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            else:
                raise ValueError
            
            # init ligand pos
            center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
            batch_center_pos = center_pos[batch_ligand]
            init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)
            
            # init ligand v
            if pos_only:
                init_ligand_v = batch.ligand_atom_feature_full
            else:
                uniform_logits = torch.zeros(len(batch_ligand), model.num_classes).to(device)
                init_ligand_v = log_sample_categorical(uniform_logits)   
            
            # ===== Commented Sampling Modes (for reference/future use) =====
            
            # Basic DNDM+DDIM pipeline
            # r = model.sample_diffusion_DNDM_DDIM_pipeline(
            #     protein_pos=batch.protein_pos,
            #     protein_v=batch.protein_atom_feature.float(),
            #     batch_protein=batch_protein,
            #     init_ligand_pos=init_ligand_pos,
            #     init_ligand_v=init_ligand_v,
            #     batch_ligand=batch_ligand,
            #     num_steps=num_steps,
            #     pos_only=pos_only,
            #     center_pos_mode=center_pos_mode,
            #     net_cond=net_cond,
            #     cond_dim=cond_dim
            # )
            
            # Same-size sampling (num_atoms = num_steps)
            # r = model.sample_diffusion_DNDM_DDIM_pipeline_same_size(
            #     protein_pos=batch.protein_pos,
            #     protein_v=batch.protein_atom_feature.float(),
            #     batch_protein=batch_protein,
            #     init_ligand_pos=init_ligand_pos,
            #     init_ligand_v=init_ligand_v,
            #     batch_ligand=batch_ligand,
            #     pos_only=pos_only,
            #     center_pos_mode=center_pos_mode,
            #     net_cond=net_cond,
            #     cond_dim=cond_dim
            # )
            
            # # Highest probability sampling (top-k confidence selection)
            # r = model.sample_diffusion_DNDM_DDIM_pipeline_with_highest_probability(
            #     protein_pos=batch.protein_pos,
            #     protein_v=batch.protein_atom_feature.float(),
            #     batch_protein=batch_protein,
            #     init_ligand_pos=init_ligand_pos,
            #     init_ligand_v=init_ligand_v,
            #     batch_ligand=batch_ligand,
            #     num_steps=num_steps,
            #     pos_only=pos_only,
            #     center_pos_mode=center_pos_mode,
            #     use_gumbel=use_gumbel,
            #     net_cond=net_cond,
            #     cond_dim=cond_dim
            # )
            
            # Threshold-based sampling (basic version without multi-mode confidence)
            # r = model.sample_diffusion_DNDM_DDIM_pipeline_threshold(
            #     protein_pos=batch.protein_pos,
            #     protein_v=batch.protein_atom_feature.float(),
            #     batch_protein=batch_protein,
            #     init_ligand_pos=init_ligand_pos,
            #     init_ligand_v=init_ligand_v,
            #     batch_ligand=batch_ligand,
            #     num_steps=num_steps,
            #     pos_only=pos_only,
            #     center_pos_mode=center_pos_mode,
            #     use_gumbel=use_gumbel,
            #     threshold=threshold,
            #     net_cond=net_cond,
            #     cond_dim=cond_dim
            # )
            
            # ===== Active Sampling Mode =====
            # Threshold + Confidence Mode (supports multiple confidence types and physics-guided refinement)
            
            # Build kwargs for optional parameters
            model_kwargs = {
                'protein_pos': batch.protein_pos,
                'protein_v': batch.protein_atom_feature.float(),
                'batch_protein': batch_protein,
                'init_ligand_pos': init_ligand_pos,
                'init_ligand_v': init_ligand_v,
                'batch_ligand': batch_ligand,
                'center_pos_mode': center_pos_mode,
                'num_steps': num_steps,
                'pos_only': pos_only,
                'eta': eta,
                'use_gumbel': use_gumbel,
                'threshold': threshold,
                'confidence_modes': confidence_modes,
                'save_motion_confidence_stats': save_motion_confidence_stats,
                'motion_confidence_stats_save_path': _batch_stats_save_path(
                    motion_stats_base_path, i, num_batch, 'motion'
                ) if save_motion_confidence_stats else motion_stats_base_path,
                'save_stability_confidence_stats': save_stability_confidence_stats,
                'stability_confidence_stats_save_path': _batch_stats_save_path(
                    stability_stats_base_path, i, num_batch, 'stability'
                ) if save_stability_confidence_stats else stability_stats_base_path,
                'apply_clash_discount': apply_clash_discount,
                'apply_neighbor_smoothing': apply_neighbor_smoothing,
                'neighbor_smoothing_weight': neighbor_smoothing_weight,
                'ligand_clash_threshold': ligand_clash_threshold,
                'protein_clash_threshold': protein_clash_threshold,
                'smoothing_sigma': smoothing_sigma,
                'motion_metric': motion_metric,
                'motion_temperature': motion_temperature,
                'motion_schedule_scale': motion_schedule_scale,
                'motion_selection_policy': motion_selection_policy,
                'motion_probability_floor': motion_probability_floor,
                'motion_rank_weight': motion_rank_weight,
                'motion_late_relax_start': motion_late_relax_start,
                'clash_sigmoid_slope': clash_sigmoid_slope,
                'schedule': schedule,
                'beta': beta,
                'solver': solver,
                'net_cond': net_cond,
                'cond_dim': cond_dim,
                'bapnet_feature_chunk_size': bapnet_feature_chunk_size,
            }
            
            r = model.sample_diffusion_DNDM_DDIM_pipeline_threshold_confidence_mode(**model_kwargs)
            
            ligand_pos, ligand_v, ligand_pos_traj, ligand_v_traj = r['pos'], r['v'], r['pos_traj'], r['v_traj']
            
            # unbatch pos
            ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)
            ligand_pos_array = ligand_pos.cpu().numpy().astype(np.float64)
            all_pred_pos += [ligand_pos_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in
                             range(n_data)]  # num_samples * [num_atoms_i, 3]

            all_step_pos = [[] for _ in range(n_data)]
            for p in ligand_pos_traj:  # step_i
                p_array = p.cpu().numpy().astype(np.float64)
                for k in range(n_data):
                    all_step_pos[k].append(p_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
            all_step_pos = [np.stack(step_pos) for step_pos in
                            all_step_pos]  # num_samples * [num_steps, num_atoms_i, 3]
            all_pred_pos_traj += [p for p in all_step_pos]

            ligand_v_array = ligand_v.cpu().numpy()
            all_pred_v += [ligand_v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)]

            all_step_v = unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms)
            all_pred_v_traj += [v for v in all_step_v]
            
        t2 = time.time()
        time_list.append(t2 - t1)
        current_i += n_data        
            
    return all_pred_pos, all_pred_v, all_pred_pos_traj, all_pred_v_traj, None, None, time_list        


def sample_diffusion_ligand_DNDM_same_size(model, data, num_samples, batch_size=16, device='cuda:0',
                            pos_only=False, center_pos_mode='protein',
                            sample_num_atoms='prior',
                            update_mode='random',
                            net_cond=None,
                            cond_dim=128):
    """
    Sample using DNDM+DDIM with same-size constraint (num_atoms = num_steps).
    
    Args:
        model: The ScorePosNet3D model
        data: Input data
        num_samples: Number of samples to generate
        batch_size: Batch size for sampling
        device: Device to run on
        pos_only: If True, only sample positions (use reference atom types)
        center_pos_mode: How to center positions ('protein' or None)
        sample_num_atoms: How to determine number of atoms ('prior', 'ref', or int)
        update_mode: Update mode for DNDM ('random' or other modes)
        net_cond: BapNet model for IPDiff self-conditioning
        cond_dim: Conditioning dimension for IPDiff
        
    Returns:
        Tuple of (positions, atom_types, position_trajectories, atom_type_trajectories, v0_traj, vt_traj, time_list)
    """
    all_pred_pos, all_pred_v = [], []
    all_pred_pos_traj, all_pred_v_traj = [], []
    all_pred_v0_traj, all_pred_vt_traj = [], []
    
    time_list = []
    
    num_batch = int(np.ceil(num_samples / batch_size))
    current_i = 0
    
    for i in tqdm(range(num_batch)):
        n_data = batch_size if i < num_batch - 1 else num_samples - batch_size * (num_batch - 1)
        batch = Batch.from_data_list([data.clone() for _ in range(n_data)], follow_batch=FOLLOW_BATCH).to(device)

        t1 = time.time()
        
        with torch.no_grad():
            batch_protein = batch.protein_element_batch
            
            # For same_size sampling, all molecules in batch should have the same number of atoms
            if sample_num_atoms == 'prior':
                pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
                random_size = atom_num.sample_atom_num(pocket_size).astype(int)
                ligand_num_atoms = [random_size] * n_data
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'ref':
                batch_ligand = batch.ligand_element_batch
                ligand_num_atoms = scatter_sum(torch.ones_like(batch_ligand), batch_ligand, dim=0).tolist()
            elif isinstance(sample_num_atoms, int):
                ligand_num_atoms = [sample_num_atoms] * n_data
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            else:
                raise ValueError
            
            # init ligand pos
            center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
            batch_center_pos = center_pos[batch_ligand]
            init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)
            
            # init ligand v
            if pos_only:
                init_ligand_v = batch.ligand_atom_feature_full
            else:
                uniform_logits = torch.zeros(len(batch_ligand), model.num_classes).to(device)
                init_ligand_v = log_sample_categorical(uniform_logits)   
            
            r = model.sample_diffusion_DNDM_DDIM_pipeline_same_size(
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch_protein,
                init_ligand_pos=init_ligand_pos,
                init_ligand_v=init_ligand_v,
                batch_ligand=batch_ligand,
                pos_only=pos_only,
                center_pos_mode=center_pos_mode,
                update_mode=update_mode,
                net_cond=net_cond,
                cond_dim=cond_dim
            )
        
            ligand_pos, ligand_v, ligand_pos_traj, ligand_v_traj = r['pos'], r['v'], r['pos_traj'], r['v_traj']
            
            # unbatch pos
            ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)
            ligand_pos_array = ligand_pos.cpu().numpy().astype(np.float64)
            all_pred_pos += [ligand_pos_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in
                             range(n_data)]  # num_samples * [num_atoms_i, 3]

            all_step_pos = [[] for _ in range(n_data)]
            for p in ligand_pos_traj:  # step_i
                p_array = p.cpu().numpy().astype(np.float64)
                for k in range(n_data):
                    all_step_pos[k].append(p_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
            all_step_pos = [np.stack(step_pos) for step_pos in
                            all_step_pos]  # num_samples * [num_steps, num_atoms_i, 3]
            all_pred_pos_traj += [p for p in all_step_pos]

            ligand_v_array = ligand_v.cpu().numpy()
            all_pred_v += [ligand_v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)]

            all_step_v = unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms)
            all_pred_v_traj += [v for v in all_step_v]
            
        t2 = time.time()
        time_list.append(t2 - t1)
        current_i += n_data        
            
    return all_pred_pos, all_pred_v, all_pred_pos_traj, all_pred_v_traj, None, None, time_list        


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('-i', '--data_id', type=int)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=20)
    parser.add_argument(
        '--bapnet_feature_chunk_size', type=int, default=None,
        help='Optional number of independent complexes per BAPNet feature '
             'microbatch. This bounds memory without changing the outer '
             'sampling batch or random-number stream.'
    )
    parser.add_argument('--result_path', type=str, default='./outputs')
    
    # Confidence mode parameters
    parser.add_argument('--use_gumbel', action='store_true', default=True,
                        help='Whether to use Gumbel sampling')
    parser.add_argument('--no_gumbel', dest='use_gumbel', action='store_false',
                        help='Disable Gumbel sampling')
    parser.add_argument('--threshold', type=float, default=0.8,
                        help='Confidence threshold for filtering (default: 0.8)')
    parser.add_argument('--eta', type=float, default=1.0,
                        help='DDIM stochasticity (default: 1.0)')
    parser.add_argument('--confidence_modes', type=str, nargs='+', default=['prob'],
                        help='Confidence modes (e.g., --confidence_modes prob stability motion). '
                             'Valid options: prob, stability, motion')
    parser.add_argument('--save_motion_confidence_stats', action='store_true', default=False,
                        help='Save motion confidence statistics')
    parser.add_argument('--motion_confidence_stats_save_path', type=str, default=None,
                        help='Path to save motion confidence stats (JSON format)')
    parser.add_argument('--save_stability_confidence_stats', action='store_true', default=False,
                        help='Save stability confidence statistics')
    parser.add_argument('--stability_confidence_stats_save_path', type=str, default=None,
                        help='Path to save stability confidence stats (JSON format)')
    
    # Physics-guided confidence refinement parameters
    parser.add_argument('--apply_clash_discount', action='store_true', default=False,
                        help='Apply steric clash discount to confidence')
    parser.add_argument('--apply_neighbor_smoothing', action='store_true', default=False,
                        help='Apply spatial neighbor smoothing to confidence')
    parser.add_argument('--neighbor_smoothing_weight', type=float, default=0.1,
                        help='Weight for neighbor smoothing in fusion (default: 0.1)')
    parser.add_argument('--ligand_clash_threshold', type=float, default=1.0,
                        help='Threshold for ligand-ligand clash in Angstroms (default: 1.0)')
    parser.add_argument('--protein_clash_threshold', type=float, default=2.5,
                        help='Threshold for protein-ligand clash in Angstroms (default: 2.5)')
    parser.add_argument('--smoothing_sigma', type=float, default=1.5,
                        help='Sigma for Gaussian kernel in neighbor smoothing (default: 1.5)')
    parser.add_argument('--motion_metric',
                        choices=['solver_mean_step', 'legacy_shift_residual'],
                        default='solver_mean_step',
                        help='Motion-confidence metric (default: solver_mean_step)')
    parser.add_argument('--motion_temperature', type=float, default=1.0,
                        help='Temperature for motion confidence (default: 1.0)')
    parser.add_argument('--motion_schedule_scale',
                        choices=['none', 'logsnr'], default='none',
                        help='Optional scaling of solver-step displacement.')
    parser.add_argument('--motion_selection_policy',
                        choices=['legacy', 'prob_floor_rerank',
                                 'prob_floor_motion_gate'], default='legacy',
                        help='Legacy combined threshold, Probability-floor-first '
                             'reranking, or Probability-safe Motion delay gate.')
    parser.add_argument('--motion_probability_floor', type=float, default=None,
                        help='Probability floor for prob_floor_rerank; defaults to --threshold.')
    parser.add_argument('--motion_rank_weight', type=float, default=1.0,
                        help='Exponent on Motion confidence during eligible-atom reranking.')
    parser.add_argument(
        '--motion_late_relax_start', type=float, default=None,
        help='Optional reverse-call progress in [0,1) after which Motion '
             'linearly relaxes toward Probability-only gating.'
    )
    parser.add_argument('--clash_sigmoid_slope', type=float, default=100.0,
                        help='Slope of the clash-confidence sigmoid (default: 100.0)')
    
    parser.add_argument('--num_steps', type=int, default=None,
                        help='Number of fast sampling steps (default: config.sample.num_steps or 50)')

    parser.add_argument('--schedule', choices=['uniform', 'coupling_aware', 'logsnr'],
                        default=None,
                        help='Timestep schedule (logsnr corresponds to coupling_aware with beta=0). '
                             'Default: read from YAML config.sample.schedule, else "uniform".')
    parser.add_argument('--beta', type=float, default=None,
                        help='Coupling-aware schedule weight (used when --schedule coupling_aware). '
                             'Default: read from YAML config.sample.beta, else 1.0.')
    parser.add_argument('--solver',
                        choices=['ddim'],
                        default=None,
                        help='Coordinate solver (DDIM). Default: read from YAML config.sample.solver, else "ddim".')
    parser.add_argument('--data_split', choices=['train', 'test'], default='test',
                        help='Dataset split to index (default: test).')

    args = parser.parse_args()

    import sys as _sys
    from pathlib import Path as _Path
    _outer_scripts = _Path(__file__).resolve().parent.parent.parent / "scripts"
    if str(_outer_scripts) not in _sys.path:
        _sys.path.insert(0, str(_outer_scripts))
    from check_schedules_sync import check_schedules_sync
    check_schedules_sync()

    logger = misc.get_logger('sampling')
    print("Confidence modes:", args.confidence_modes)

    # Load config
    config = misc.load_config(args.config)
    logger.info(config)
    _validate_pos_only_request(
        bool(config.sample.pos_only), config.sample.sample_num_atoms, True
    )

    # Schedule / beta / solver resolution (CLI overrides YAML config)
    num_steps = args.num_steps if args.num_steps is not None else getattr(
        config.sample, 'num_steps', 50
    )
    schedule = args.schedule if args.schedule is not None else getattr(
        config.sample, 'schedule', 'uniform'
    )
    beta = args.beta if args.beta is not None else getattr(
        config.sample, 'beta', 1.0
    )
    requested_solver = args.solver if args.solver is not None else getattr(
        config.sample, 'solver', 'ddim'
    )
    resolved_sampling = _resolve_sampling_mode(
        schedule, beta, requested_solver
    )
    requested_schedule = resolved_sampling['requested_schedule']
    requested_beta = resolved_sampling['requested_beta']
    schedule = resolved_sampling['schedule']
    beta = resolved_sampling['beta']
    solver = resolved_sampling['solver']
    logger.info(
        "Sampling request: "
        f"schedule={requested_schedule}, beta={requested_beta}, "
        f"solver={requested_solver}; effective schedule={schedule}, "
        f"beta={beta}, solver={solver}"
    )

    misc.seed_all(config.sample.seed)

    # Load checkpoint
    ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    logger.info(f"Training Config: {ckpt['config']}")

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
    ])

    if os.path.exists('./data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb'):
        ckpt['config'].data.path = './data/crossdocked_v1.1_rmsd1.0'
        ckpt['config'].data.split = './data/crossdocked_pocket10_pose_split.pt'
    else:
        ckpt['config'].data.path = './datasets/targetdiff/crossdocked_v1.1_rmsd1.0'
        ckpt['config'].data.split = './datasets/targetdiff/crossdocked_pocket10_pose_split.pt'


    # Load dataset
    dataset, subsets = get_dataset(
        config=ckpt['config'].data,
        transform=transform
    )
    train_set, test_set = subsets['train'], subsets['test']
    logger.info(f'Successfully load the dataset (size: {len(test_set)})!')

    # Load model
    model = ScorePosNet3D(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim
    ).to(args.device)
    model.load_state_dict(ckpt['model'])
    logger.info(f'Successfully load the model! {config.model.checkpoint}')

    # IPDiff specific: Load BAPNet
    from graphbap.bapnet import BAPNet
    # Use local checkpoint path if the one in config doesn't exist
    bapnet_ckpt_path = ckpt['config'].net_cond.ckpt_path
    local_bapnet_path = './pretrained_models/ipnet'
    if not os.path.exists(bapnet_ckpt_path) and os.path.exists(local_bapnet_path):
        bapnet_ckpt_path = local_bapnet_path
        logger.info(f'Using local BAPNet checkpoint: {local_bapnet_path}')
    
    net_cond = BAPNet(
        ckpt_path=bapnet_ckpt_path,
        hidden_nf=ckpt['config'].net_cond.hidden_dim
    ).to(args.device)
    logger.info('Successfully load BAPNet from checkpoint!')

    data_set = train_set if args.data_split == 'train' else test_set
    data = data_set[args.data_id]
    
    # Log confidence settings
    logger.info(f"Confidence settings: use_gumbel={args.use_gumbel}, threshold={args.threshold}, "
                f"confidence_modes={args.confidence_modes}")
    logger.info(f"Physics refinement: clash_discount={args.apply_clash_discount}, "
                f"neighbor_smoothing={args.apply_neighbor_smoothing}")
    if args.save_motion_confidence_stats:
        logger.info(f"Saving motion confidence stats to: {args.motion_confidence_stats_save_path}")
    if args.save_stability_confidence_stats:
        logger.info(f"Saving stability confidence stats to: {args.stability_confidence_stats_save_path}")
    
    pred_pos, pred_v, pred_pos_traj, pred_v_traj, pred_v0_traj, pred_vt_traj, time_list = sample_diffusion_ligand_DNDM(
        model, data, config.sample.num_samples,
        batch_size=args.batch_size, device=args.device,
        pos_only=config.sample.pos_only,
        center_pos_mode=config.sample.center_pos_mode,
        sample_num_atoms=config.sample.sample_num_atoms,
        num_steps=num_steps,
        eta=args.eta,
        use_gumbel=args.use_gumbel,
        threshold=args.threshold,
        confidence_modes=args.confidence_modes,
        save_motion_confidence_stats=args.save_motion_confidence_stats,
        motion_confidence_stats_save_path=args.motion_confidence_stats_save_path,
        save_stability_confidence_stats=args.save_stability_confidence_stats,
        stability_confidence_stats_save_path=args.stability_confidence_stats_save_path,
        apply_clash_discount=args.apply_clash_discount,
        apply_neighbor_smoothing=args.apply_neighbor_smoothing,
        neighbor_smoothing_weight=args.neighbor_smoothing_weight,
        ligand_clash_threshold=args.ligand_clash_threshold,
        protein_clash_threshold=args.protein_clash_threshold,
        smoothing_sigma=args.smoothing_sigma,
        motion_metric=args.motion_metric,
        motion_temperature=args.motion_temperature,
        motion_schedule_scale=args.motion_schedule_scale,
        motion_selection_policy=args.motion_selection_policy,
        motion_probability_floor=args.motion_probability_floor,
        motion_rank_weight=args.motion_rank_weight,
        motion_late_relax_start=args.motion_late_relax_start,
        clash_sigmoid_slope=args.clash_sigmoid_slope,
        schedule=schedule, beta=beta, solver=solver,
        net_cond=net_cond,
        cond_dim=ckpt['config'].model.cond_dim,
        bapnet_feature_chunk_size=args.bapnet_feature_chunk_size,
    )
    
    result = {
        'data': data,
        'pred_ligand_pos': pred_pos,
        'pred_ligand_v': pred_v,
        'pred_ligand_pos_traj': pred_pos_traj,
        'pred_ligand_v_traj': pred_v_traj,
        'time': time_list,
        'sampling_config': {
            'num_steps': int(num_steps),
            'requested_schedule': requested_schedule,
            'requested_beta': float(requested_beta),
            'schedule': schedule,
            'beta': float(beta),
            'solver': solver,
            'eta': float(args.eta),
            'confidence_modes': list(args.confidence_modes),
            'threshold': float(args.threshold),
            'use_gumbel': bool(args.use_gumbel),
            'motion_metric': args.motion_metric,
            'motion_temperature': float(args.motion_temperature),
            'motion_schedule_scale': args.motion_schedule_scale,
            'motion_selection_policy': args.motion_selection_policy,
            'motion_probability_floor': (
                float(args.motion_probability_floor)
                if args.motion_probability_floor is not None
                else (
                    float(args.threshold)
                    if args.motion_selection_policy in {
                        'prob_floor_rerank', 'prob_floor_motion_gate'
                    }
                    else None
                )
            ),
            'motion_rank_weight': float(args.motion_rank_weight),
            'motion_late_relax_start': (
                float(args.motion_late_relax_start)
                if args.motion_late_relax_start is not None else None
            ),
            'apply_clash_discount': bool(args.apply_clash_discount),
            'ligand_clash_threshold': float(args.ligand_clash_threshold),
            'protein_clash_threshold': float(args.protein_clash_threshold),
            'clash_sigmoid_slope': float(args.clash_sigmoid_slope),
            'apply_neighbor_smoothing': bool(args.apply_neighbor_smoothing),
            'neighbor_smoothing_weight': float(args.neighbor_smoothing_weight),
            'smoothing_sigma': float(args.smoothing_sigma),
            'pos_only': bool(config.sample.pos_only),
            'seed': int(config.sample.seed),
            'data_split': args.data_split,
            'data_id': int(args.data_id),
            'batch_size': int(args.batch_size),
            'bapnet_feature_chunk_size': (
                int(args.bapnet_feature_chunk_size)
                if args.bapnet_feature_chunk_size is not None else None
            ),
        },
    }
    logger.info('Sample done!')
    
    result_path = args.result_path
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    torch.save(result, os.path.join(result_path, f'result_{args.data_id}.pt'))
    logger.info(f'Results saved to {result_path}')
