import wandb
import os
import rich
import shutil
from koopnet.io import load_json
from koopnet.typing import JsonObj
from pathlib import Path

model_dir = Path(__file__).parent.parent
ckpt_dir = model_dir / 'checkpoints'

def wandb_runs(configs: JsonObj) -> set[str]:
    project_name = configs.project_name
    return set([run.name for run in wandb.Api().runs(path='csml/' + project_name)])

def saved_ckpts() -> set[str]:
    return set([f.name for f in os.scandir(ckpt_dir) if f.is_dir()])

def purge_local(sacrifices: set[str]):
    for local_run in sacrifices:
        shutil.rmtree(ckpt_dir / local_run)

def purge_online(sacrifices: set[str]):
    for online_run in sacrifices:
        wandb.Api().run(f'csml/{configs.project_name}/{online_run}').delete(delete_artifacts=True)

if __name__ == '__main__':
    configs = load_json(model_dir / 'configs.json')
    online_runs = wandb_runs(configs)
    local_runs = saved_ckpts()
    common_runs = online_runs.intersection(local_runs)
    local_only_runs = local_runs.difference(online_runs)
    online_only_runs = online_runs.difference(local_runs)
    purge_local(local_only_runs)
    #purge_online(online_only_runs)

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
