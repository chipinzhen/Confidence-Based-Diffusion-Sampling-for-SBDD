import argparse
import os
import shutil
import sys
import time
from pathlib import Path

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

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from scripts.check_schedules_sync import check_schedules_sync


def unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms):
    all_step_v = [[] for _ in range(n_data)]
    for v in ligand_v_traj:
        v_array = v.cpu().numpy()
        for k in range(n_data):
            all_step_v[k].append(v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
    all_step_v = [np.stack(step_v) for step_v in all_step_v]
    return all_step_v


def sample_diffusion_ligand_fast(
    model,
    data,
    num_samples,
    batch_size=16,
    device='cuda:0',
    pos_only=False,
    center_pos_mode='protein',
    sample_num_atoms='prior',
    use_gumbel=True,
    threshold=0.8,
    confidence_modes=('prob',),
    apply_clash_discount=False,
    apply_neighbor_smoothing=False,
    neighbor_smoothing_weight=0.5,
    ligand_clash_threshold=1.0,
    protein_clash_threshold=2.5,
    smoothing_sigma=1.5,
    num_steps=50,
    motion_temperature=1.0,
    motion_metric='legacy_residual',
    motion_schedule_scale='none',
    motion_selection_policy='legacy',
    motion_probability_floor=None,
    motion_rank_weight=1.0,
    motion_late_relax_start=None,
    commit_count_mode='legacy_absolute',
    clash_sigmoid_slope=100.0,
    schedule='coupling_aware',
    beta=1.0,
    solver='ddim',
    eta=None,
):
    all_pred_pos, all_pred_v = [], []
    all_pred_pos_traj, all_pred_v_traj = [], []
    time_list = []

    num_batch = int(np.ceil(num_samples / batch_size))
    current_i = 0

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
                raise ValueError(f"Unsupported sample_num_atoms: {sample_num_atoms}")

            # Initialize ligand positions and atom types
            center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
            batch_center_pos = center_pos[batch_ligand]
            init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)

            if pos_only:
                raise ValueError("pos_only=True is not supported by fast joint atom-type/coordinate sampling")
            uniform_logits = torch.zeros(len(batch_ligand), model.num_classes).to(device)
            init_ligand_v = log_sample_categorical(uniform_logits)

            model_kwargs = {
                'protein_pos': batch.protein_pos,
                'protein_v': batch.protein_atom_feature.float(),
                'batch_protein': batch_protein,
                'init_ligand_pos': init_ligand_pos,
                'init_ligand_v': init_ligand_v,
                'batch_ligand': batch_ligand,
                'center_pos_mode': center_pos_mode,
                'use_gumbel': use_gumbel,
                'threshold': threshold,
                'confidence_modes': list(confidence_modes),
                'apply_clash_discount': apply_clash_discount,
                'apply_neighbor_smoothing': apply_neighbor_smoothing,
                'neighbor_smoothing_weight': neighbor_smoothing_weight,
                'ligand_clash_threshold': ligand_clash_threshold,
                'protein_clash_threshold': protein_clash_threshold,
                'smoothing_sigma': smoothing_sigma,
                'num_steps': num_steps,
                'motion_temperature': motion_temperature,
                'motion_metric': motion_metric,
                'motion_schedule_scale': motion_schedule_scale,
                'motion_selection_policy': motion_selection_policy,
                'motion_probability_floor': motion_probability_floor,
                'motion_rank_weight': motion_rank_weight,
                'motion_late_relax_start': motion_late_relax_start,
                'commit_count_mode': commit_count_mode,
                'clash_sigmoid_slope': clash_sigmoid_slope,
                'schedule': schedule,
                'beta': beta,
                'solver': solver,
            }
            if eta is not None:
                model_kwargs['eta'] = eta

            r = model.sample_diffusion_DNDM_DDIM_pipeline_threshold_confidence_mode(**model_kwargs)
            ligand_pos, ligand_v, ligand_pos_traj, ligand_v_traj = r['pos'], r['v'], r['pos_traj'], r['v_traj']

            ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)
            ligand_pos_array = ligand_pos.cpu().numpy().astype(np.float64)
            all_pred_pos += [
                ligand_pos_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)
            ]

            all_step_pos = [[] for _ in range(n_data)]
            for p in ligand_pos_traj:
                p_array = p.cpu().numpy().astype(np.float64)
                for k in range(n_data):
                    all_step_pos[k].append(p_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
            all_pred_pos_traj += [np.stack(step_pos) for step_pos in all_step_pos]

            ligand_v_array = ligand_v.cpu().numpy()
            all_pred_v += [
                ligand_v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)
            ]

            all_step_v = unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms)
            all_pred_v_traj += [v for v in all_step_v]

        t2 = time.time()
        time_list.append(t2 - t1)
        current_i += n_data

    return all_pred_pos, all_pred_v, all_pred_pos_traj, all_pred_v_traj, time_list


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Confidence-based accelerated diffusion sampling for TargetDiff'
    )
    parser.add_argument('config', type=str, help='Path to YAML sampling config')
    parser.add_argument('-i', '--data_id', type=int, required=True, help='Pocket index in dataset split')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--result_path', type=str, default='./outputs')
    parser.add_argument('--data_split', choices=['train', 'test'], default='test')
    parser.add_argument('--seed', type=int, default=None, help='Override config random seed')

    # Accelerated schedule & solver controls
    parser.add_argument('--num_steps', type=int, default=None, help='Number of fast sampling steps (default: config or 50)')
    parser.add_argument('--schedule', choices=['uniform', 'coupling_aware', 'logsnr'], default=None,
                        help='Timestep schedule (logsnr corresponds to coupling_aware with beta=0)')
    parser.add_argument('--beta', type=float, default=None, help='Coupling weight beta for coupling_aware schedule')
    parser.add_argument('--solver', choices=['ddim', 'dpm_solver', 'dpm_solver_pp', 'dpm_solver_pp_2s'], default=None,
                        help='Coordinate solver (default: config or ddim)')
    parser.add_argument('--eta', type=float, default=None, help='DDIM stochasticity parameter (default: 1.0)')

    # Confidence & geometric readiness controls
    parser.add_argument('--confidence_modes', type=str, nargs='+', default=['prob'],
                        help='Confidence components, e.g., prob, motion, stability')
    parser.add_argument('--threshold', type=float, default=0.8, help='Confidence threshold for atom-type commitment')
    parser.add_argument('--use_gumbel', action='store_true', default=True, help='Use Gumbel sampling for discrete transitions')
    parser.add_argument('--no_gumbel', dest='use_gumbel', action='store_false', help='Disable Gumbel sampling')
    parser.add_argument('--apply_clash_discount', action='store_true', default=False,
                        help='Apply steric clash penalty to confidence')
    parser.add_argument('--ligand_clash_threshold', type=float, default=1.0,
                        help='Ligand-ligand clash threshold in Angstroms')
    parser.add_argument('--protein_clash_threshold', type=float, default=2.5,
                        help='Protein-ligand clash threshold in Angstroms')
    parser.add_argument('--clash_sigmoid_slope', type=float, default=100.0,
                        help='Sigmoid slope for steric clash discount')
    parser.add_argument('--apply_neighbor_smoothing', action='store_true', default=False,
                        help='Apply spatial neighbor smoothing to confidence')
    parser.add_argument('--neighbor_smoothing_weight', type=float, default=0.5)
    parser.add_argument('--smoothing_sigma', type=float, default=1.5)
    parser.add_argument('--motion_temperature', type=float, default=1.0)
    parser.add_argument('--motion_metric', choices=['legacy_residual', 'solver_mean_step'], default='legacy_residual')
    parser.add_argument('--motion_schedule_scale', choices=['none', 'logsnr'], default='none')
    parser.add_argument('--motion_selection_policy',
                        choices=['legacy', 'prob_floor_rerank', 'prob_floor_motion_gate'], default='legacy')
    parser.add_argument('--motion_probability_floor', type=float, default=None)
    parser.add_argument('--motion_rank_weight', type=float, default=1.0)
    parser.add_argument('--motion_late_relax_start', type=float, default=None)
    parser.add_argument('--commit_count_mode', choices=['legacy_absolute', 'conditional_hazard'], default='legacy_absolute')

    args = parser.parse_args()
    check_schedules_sync()

    logger = misc.get_logger('sampling')
    config = misc.load_config(args.config)
    logger.info(config)

    num_steps = args.num_steps if args.num_steps is not None else getattr(config.sample, 'num_steps', 50)
    requested_schedule = args.schedule if args.schedule is not None else getattr(config.sample, 'schedule', 'coupling_aware')
    requested_beta = args.beta if args.beta is not None else getattr(config.sample, 'beta', 0.25)
    solver = args.solver if args.solver is not None else getattr(config.sample, 'solver', 'ddim')
    if requested_schedule == 'logsnr':
        schedule, beta = 'coupling_aware', 0.0
    else:
        schedule, beta = requested_schedule, float(requested_beta)

    logger.info(f"Fast sampling config: num_steps={num_steps}, schedule={schedule}, beta={beta}, solver={solver}")
    seed = args.seed if args.seed is not None else config.sample.seed
    misc.seed_all(seed)

    # Load checkpoint
    ckpt = torch.load(config.model.checkpoint, map_location=args.device)

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
    ])

    # Load dataset
    dataset, subsets = get_dataset(config=ckpt['config'].data, transform=transform)
    train_set, test_set = subsets['train'], subsets['test']
    data_set = train_set if args.data_split == 'train' else test_set
    data = data_set[args.data_id]

    # Load model
    model = ScorePosNet3D(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
    ).to(args.device)
    model.load_state_dict(ckpt['model'])
    logger.info(f'Loaded checkpoint: {config.model.checkpoint}')

    pred_pos, pred_v, pred_pos_traj, pred_v_traj, time_list = sample_diffusion_ligand_fast(
        model,
        data,
        config.sample.num_samples,
        batch_size=args.batch_size,
        device=args.device,
        pos_only=config.sample.pos_only,
        center_pos_mode=config.sample.center_pos_mode,
        sample_num_atoms=config.sample.sample_num_atoms,
        use_gumbel=args.use_gumbel,
        threshold=args.threshold,
        confidence_modes=args.confidence_modes,
        apply_clash_discount=args.apply_clash_discount,
        apply_neighbor_smoothing=args.apply_neighbor_smoothing,
        neighbor_smoothing_weight=args.neighbor_smoothing_weight,
        ligand_clash_threshold=args.ligand_clash_threshold,
        protein_clash_threshold=args.protein_clash_threshold,
        smoothing_sigma=args.smoothing_sigma,
        num_steps=num_steps,
        motion_temperature=args.motion_temperature,
        motion_metric=args.motion_metric,
        motion_schedule_scale=args.motion_schedule_scale,
        motion_selection_policy=args.motion_selection_policy,
        motion_probability_floor=args.motion_probability_floor,
        motion_rank_weight=args.motion_rank_weight,
        motion_late_relax_start=args.motion_late_relax_start,
        commit_count_mode=args.commit_count_mode,
        clash_sigmoid_slope=args.clash_sigmoid_slope,
        schedule=schedule,
        beta=beta,
        solver=solver,
        eta=args.eta,
    )

    result = {
        'data': data,
        'pred_ligand_pos': pred_pos,
        'pred_ligand_v': pred_v,
        'pred_ligand_pos_traj': pred_pos_traj,
        'pred_ligand_v_traj': pred_v_traj,
        'time': time_list,
    }
    logger.info('Sample done!')

    os.makedirs(args.result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(args.result_path, 'sample.yml'))
    torch.save(result, os.path.join(args.result_path, f'result_{args.data_id}.pt'))
