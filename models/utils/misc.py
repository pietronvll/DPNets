import os
from typing import Mapping 
import rich.progress
import rich.table
import rich
import wandb
import shutil
import matplotlib.pyplot as plt

def set_rc(font_size:int = 11):
    plt.rcParams.update({
        'text.usetex': True,
        'font.family': 'serif',
        'font.serif': ['Times'],
        'font.size': font_size,
    })

def get_wandb_run(run_name:str, project_name:str, entity:str='csml'):
    api = wandb.Api()
    runs = [run for run in api.runs(entity + '/' + project_name)]
    for run in runs:
        if run.name == run_name:
            return run.config
    else:
        raise ValueError(f'Run {run_name} not found')

def rich_pbar(fields : Mapping[str, float] ) -> rich.progress.Progress:
    fstr = '[grey93]'
    for k in fields.keys():
        fstr += f'{k}:{{task.fields[{k}]:.2e}} - '
    fstr = fstr[:-3] #Remove last dash
    progress = rich.progress.Progress(
        rich.progress.SpinnerColumn(),
        rich.progress.TextColumn("[grey93]{task.description}", justify="right"),
        rich.progress.BarColumn(complete_style="grey93"),
        rich.progress.MofNCompleteColumn(),
        rich.progress.TextColumn(fstr, justify="left"),
        transient=True,
    )
    return progress

def wandb_runs(entity: str, project_name: str) -> set[str]:
    return set([run.name for run in wandb.Api().runs(path=entity + '/' + project_name)])

def saved_ckpts(ckpt_dir: os.PathLike) -> set[str]:
    return set([f.name for f in os.scandir(ckpt_dir) if f.is_dir()])

def purge_local(ckpt_dir: os.PathLike, sacrifices: set[str]):
    for local_run in sacrifices:
        shutil.rmtree(ckpt_dir / local_run)

def purge_online(sacrifices: set[str], entity: str, project_name: str):
    for online_run in sacrifices:
        wandb.Api().run(f'{entity}/{project_name}/{online_run}').delete(delete_artifacts=True)

def sync_wandb(entity: str, project_name: str, ckpt_dir: os.PathLike):
    online_runs = wandb_runs(entity, project_name)
    local_runs = saved_ckpts(ckpt_dir)
    common_runs = online_runs.intersection(local_runs)
    local_only_runs = local_runs.difference(online_runs)
    online_only_runs = online_runs.difference(local_runs)
    purge_local(ckpt_dir, local_only_runs)
    purge_online(online_only_runs, entity, project_name)  
    #Printing the outcome  
    set_lenghts = [len(common_runs), len(local_only_runs), len(online_only_runs)]
    #Create a list of lists with the run names adding '' to pad the shorter lists
    run_names = [list(common_runs), list(local_only_runs), list(online_only_runs)]
    for i in range(len(run_names)):
        run_names[i].extend([''] * (max(set_lenghts) - set_lenghts[i]))
    #Transpose the list of lists to get the runs grouped by type
    run_names = list(map(list, zip(*run_names)))
    #Report table in rich console with the followin columns 'Synced', 'Local', 'Wandb'
    table = rich.table.Table(title='Synced runs')
    table.add_column('Synced', justify='center', style='green')
    table.add_column('Local', justify='center', style='red')
    table.add_column('Wandb', justify='center', style='red')

    for run in run_names:
        table.add_row(*run)
    rich.print(table)