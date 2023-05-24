import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.init as init
from torch import nn


def set_seed(seed=0):
    """Set one seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(cpu=False):
    """Get a gpu if available."""
    if torch.cuda.device_count() > 0 and not cpu:
        device = select_gpu_with_highest_free_memory()
        print(f"Connected to GPU {device}")
    else:
        print("Using the CPU")
        device = torch.device('cpu')
    return device


def add_channels(X):
    if len(X.shape) == 2:
        return X.reshape(X.shape[0], 1, X.shape[1],1)

    elif len(X.shape) == 3:
        return X.reshape(X.shape[0], 1, X.shape[1], X.shape[2])

    else:
        return "dimenional error"


def weights_init(m):
    if isinstance(m, nn.Linear):
        if m.weight is not None:
            init.xavier_uniform_(m.weight)
        if m.bias is not None:
            init.constant_(m.bias, 0.0)


def save_results(results: dict, folder = ''):
    for name, res in results.items():
        np.save(folder + f'/000_{name}.npy', res)


def print_errors(errors: dict, folder = ''):
    for (e_name, e_values) in errors.items():
        mean_error = e_values.mean(axis=0)
        min_error = e_values.min(axis=0)
        max_error = e_values.max(axis=0)

        print(f'Mean (max-min) {e_name} of first pred: ', mean_error[0], f'({max_error[0]} - {min_error[0]})')
        print(f'Mean (max-min) {e_name} of second pred: ', mean_error[1], f'({max_error[1]} - {min_error[1]})')
        print(f'Mean (max-min) std {e_name} of last pred: ', mean_error[-1], f'({max_error[-1]} - {min_error[-1]})')
        print(f'Mean (max-min) std {e_name} overarll pred: ', np.mean(mean_error), f'({e_values.max()} - {e_values.min()})')
        print('\n')


def plot_results(results: dict, folder='', xlabel='Time= step'):
    for (r_name, r_values) in results.items():
        fig = plt.figure(figsize=(15,12))
        plt.plot(r_values.mean(axis=0), 'o--', lw=3, label='', color='#377eb8')
        plt.fill_between(x=range(r_values.shape[1]),y1=np.min(r_values, axis=0), y2=np.max(r_values, axis=0), color='#377eb8', alpha=0.2)

        plt.tick_params(axis='x', labelsize=22)
        plt.tick_params(axis='y', labelsize=22)
        plt.locator_params(axis='y', nbins=10)
        plt.locator_params(axis='x', nbins=10)

        plt.ylabel(f'{r_name}', fontsize=22)
        plt.xlabel(f'{xlabel}', fontsize=22)
        plt.grid(False)

        if (not np.isnan(r_values.max())) and (not np.isnan(r_values.min())) and \
           (not np.isinf(r_values.max())) and (not np.isinf(r_values.min())):
            ymin = 0.0 if r_values.min() >=0 else r_values.min()
            if ymin == 0.0:
                plt.yscale("log")
            else:
                plt.yscale("linear")
            plt.ylim([ymin, r_values.max()])
        #plt.legend(fontsize=22)
        fig.tight_layout()
        plt.savefig(folder +f'/000{r_name}'+'.png')
        # plt.savefig(folder +'/000prediction' +'.eps')
        plt.show()
        plt.close()

def plot_eigenvalues(w, folder='', prefix=''):
    fig = plt.figure(figsize=(6.1, 6.1), facecolor="white",  edgecolor='k', dpi=150)
    plt.scatter(w.real, w.imag, c = '#dd1c77', marker = 'o', s=15*6, zorder=2, label='Eigenvalues')

    maxeig = 1.4
    plt.xlim([-maxeig, maxeig])
    plt.ylim([-maxeig, maxeig])
    plt.locator_params(axis='x',nbins=4)
    plt.locator_params(axis='y',nbins=4)

    #plt.xlabel('Real', fontsize=22)
    #plt.ylabel('Imaginary', fontsize=22)
    plt.tick_params(axis='y', labelsize=22)
    plt.tick_params(axis='x', labelsize=22)
    plt.axhline(y=0,color='#636363',ls='-', lw=3, zorder=1 )
    plt.axvline(x=0,color='#636363',ls='-', lw=3, zorder=1 )

    #plt.legend(loc="upper left", fontsize=16)
    t = np.linspace(0,np.pi*2,100)
    plt.plot(np.cos(t), np.sin(t), ls='-', lw=3, c='#636363', zorder=1 )
    plt.tight_layout()
    if folder is not None:
        plt.savefig(folder +f'/000{prefix}eigs' +'.png')
        plt.savefig(folder +f'/000{prefix}eigs' +'.eps')
    plt.show()
    plt.close()

    plt.close('all')


def evaluate_predictions(model, Xinput, Xtarget, device, pred_steps, m, n, n_sequences=30,
                         random_seq=False):
    model.eval()

    sequences = list(range(n_sequences)) if not random_seq else np.random.choice(list(range(Xinput.shape[0]-pred_steps-1)),
                                                                                 n_sequences)

    error = []
    preds = []
    truths = []
    abs_error = []
    with torch.no_grad():
        for i in sequences:
                    error_temp = []
                    preds_temp = []
                    truths_temp = []
                    abs_error_temp = []

                    data_x = Xinput[i].float().to(device).unsqueeze(0)

                    for j, x_pred in enumerate(model.predict(data_x, pred_steps)):

                        x_pred_cpu = x_pred.data.cpu().numpy().reshape(m,n)
                        target_temp = Xtarget[i+j].data.cpu().numpy().reshape(m,n)

                        preds_temp.append(x_pred_cpu)
                        truths_temp.append(target_temp)
                        abs_error_temp.append(np.linalg.norm(x_pred_cpu - target_temp))
                        error_temp.append(np.linalg.norm(x_pred_cpu - target_temp) / np.linalg.norm(target_temp))


                    error.append(np.asarray(error_temp))
                    preds.append(np.asarray(preds_temp))
                    truths.append(np.asarray(truths_temp))
                    abs_error.append(np.asarray(abs_error_temp))

    error = np.asarray(error)
    abs_error = np.asarray(abs_error)
    preds = np.asarray(preds[:10])
    truths = np.asarray(truths[:10])

    results = dict(error=error, abs_error=abs_error, preds=preds, truths=truths)
    errors = dict(error=error, abs_error=abs_error)

    return results, errors

def print_bash_command(filename, args):
    bash_command = f"python {filename}"
    for arg, value in vars(args).items():
        if isinstance(value, list):
            bash_command += f" --{arg} {' '.join(map(str, value))}"
        elif isinstance(value, bool):
            if value:
                bash_command += f" --{arg}"
        else:
            bash_command += f" --{arg} {value}"
    print(bash_command)


class MiniBatchGenerator:
    def __init__(self, data, batch_size, shuffle=False):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = data[0].size(0)
        self.indices = torch.arange(self.num_samples)

    def __iter__(self):
        if self.shuffle:
            self.indices = self.indices[torch.randperm(self.num_samples)]

        num_batches = self.num_samples // self.batch_size

        for batch_idx in range(num_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = (batch_idx + 1) * self.batch_size
            batch_indices = self.indices[start_idx:end_idx]
            mini_batch = tuple(tensor[batch_indices] for tensor in self.data)
            yield mini_batch

        if self.num_samples % self.batch_size != 0:
            start_idx = num_batches * self.batch_size
            batch_indices = self.indices[start_idx:]
            mini_batch = tuple(tensor[batch_indices] for tensor in self.data)
            yield mini_batch


class Tee:
    def __init__(self, filename):
        self.file = open(filename, 'w')
        self.stdout = sys.stdout

    def write(self, message):
        self.file.write(message)
        self.stdout.write(message)

    def flush(self):
        self.file.flush()
        self.stdout.flush()


class Multiply(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        x = torch.mul(x, self.alpha)
        return x


def compute_gradient_norm(model):
    total_norm = 0
    parameters = [p for p in model.parameters() if p.grad is not None and p.requires_grad]
    for p in parameters:
        param_norm = p.grad.detach().data.norm(2)
        total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm


def compare_with_true_eigendecomposition(model, true_eigendec, device, plot=False, folder=None):
    with torch.no_grad():
        approx_eigf = model.get_eigenfunctions(torch.from_numpy(true_eigendec['domain_sample']).float().unsqueeze(1).to(device))

        true_eigf = torch.from_numpy(true_eigendec['vectors'][:, :approx_eigf.shape[1]]).to(device)
        true_eigv = torch.from_numpy(true_eigendec['values'][:approx_eigf.shape[1]]).to(device)

        e_dist, v_dist, e_true, e_approx, v_true, v_approx = eigspace_matching(true_eigf.T.float().real, approx_eigf.T.float().real,
                                                                               true_eigv.float().real, model.L.float().real)

        if plot:
            plot_eigenfunctions(true_eigendec['domain_sample'], e_true, e_approx, v_true, v_approx, folder)

        return dict(distance_eigv=v_dist, distance_eigf=e_dist)


def get_metrics_on_covariances(c00, ctt, c0t):
    m_prec = 1e-7
    res = dict()
    for c, name in ((c00, '00'), (ctt, 'tt'), (c0t, '0t')):
        _, s, _ = torch.svd(c)

        cond = (s[0]/(torch.min(s[s > m_prec]))).cpu()
        res[f'cond_{name}'] = cond
        res = {**res, **{f'eigvc{name}_{i}': v.cpu() for i, v in enumerate(s)}}

    return res


def compare_with_true_eigenvals(model, true_eigenvals, device, top):
    approx_eigvals = model.L.to(device)
    true_eigenvals = torch.from_numpy(true_eigenvals[:approx_eigvals.shape[0]]).to(device)

    differences = true_eigenvals.view(-1, 1) - approx_eigvals.view(1, -1)
    norms = torch.abs(differences)

    distances = []
    rel_distances = []

    distances_top = []
    rel_distances_top = []
    while len(distances) < true_eigenvals.shape[0]:
        index = torch.argmin(norms)
        (i, j) = (index // norms.shape[0], index % norms.shape[1])

        dist = norms[i, j].item()
        rel_dist = dist/torch.abs(true_eigenvals[i]).item()

        distances.append(dist)
        rel_distances.append(rel_dist)

        if i < top:
            distances_top.append(dist)
            rel_distances_top.append(rel_dist)

        norms[i, :] = float('inf')
        norms[:, j] = float('inf')

    v_dist = np.mean(np.array(distances))
    v_dist_rel = np.mean(np.array(rel_distances))

    v_dist_top = np.mean(np.array(distances_top))
    v_dist_rel_top = np.mean(np.array(rel_distances_top))

    return dict(distance_eigv=v_dist, distance_eigv_rel=v_dist_rel,
                distance_eigv_top=v_dist_top, distance_eigv_rel_top=v_dist_rel_top,
                **{f'eigv_{i}':v.cpu() for i,v in enumerate(approx_eigvals)})



def compute_dataset_statistics(dataset):
    # Compute statistics for each feature
    num_features = dataset.shape[1]
    statistics = []
    for feature_idx in range(num_features):
        feature_data = dataset[:, feature_idx]
        feature_statistics = {
            'mean': torch.mean(feature_data).item(),
            'std': torch.std(feature_data).item(),
            'min': torch.min(feature_data).item(),
            'max': torch.max(feature_data).item()
        }
        statistics.append(feature_statistics)

    # Compute overall dataset statistics
    dataset_statistics = {
        'num_samples': dataset.shape[0],
        'num_features': num_features,
        'feature_statistics': statistics
    }

    return dataset_statistics

def eigspace_matching(e1, e2, v1, v2):
    n = e1.shape[0]

    distances = torch.cdist(e1, e2)
    distances_minus = torch.cdist(e1, - e2)
    sign_mat = torch.sign(distances_minus - distances)

    mask_plus = torch.zeros_like(sign_mat)
    mask_plus[sign_mat == 1] = 1
    mask_minus = torch.zeros_like(sign_mat)
    mask_minus[sign_mat == -1] = 1

    distances = distances * mask_plus + distances_minus * mask_minus

    match_1, match_2, mult = [], [], []
    while len(mult) < n:
        index = torch.argmin(distances)
        (i, j) = (index // distances.shape[0], index % distances.shape[1])

        distances[i, :] = float('inf')
        distances[:, j] = float('inf')
        assert i not in match_1
        assert j not in match_2
        match_1.append(i)
        match_2.append(j)
        mult.append(sign_mat[i, j])

    match_1 = torch.asarray(match_1)
    match_2 = torch.asarray(match_2)
    mult = torch.asarray(mult).unsqueeze(1)

    e1_new = e1[match_1].cpu()
    e2_new = mult * e2[match_2].cpu()
    v1_new = v1[match_1].cpu()
    v2_new = v2[match_2].cpu()

    e_distance = torch.norm(e1_new - e2_new, dim=1).mean()
    v_distance = torch.abs(v1_new - v2_new).mean()

    return e_distance, v_distance, e1_new, e2_new, v1_new, v2_new,
    






def plot_eigenfunctions(x, e_true, e_approx, v_true, v_approx, folder= None):
    for i, (e_1, e_2, v_1, v_2) in enumerate(zip(e_true, e_approx, v_true, v_approx)):
        dist_e = torch.norm(e_1- e_2)
        dist_v = torch.norm(v_1-v_2)
        plt.title(f"eigv t, a: {v_1.item():.2e}, {v_2.item():.2e}, dist ef,"
                  f" ev: {dist_e:.2e}, {dist_v:.2e}")
        plt.plot(x, e_1, color='black', label='true')
        plt.plot(x, e_2, color='blue', linestyle='dashed', label='approx')
        plt.legend()
        if folder is not None:
            plt.savefig(folder + f'/eigf{i}.png')
        plt.show()
        plt.close()

def select_gpu_with_highest_free_memory() -> torch.device:
    devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]

    # Initialize with the first device
    selected_device = devices[0]
    max_free_memory = torch.cuda.mem_get_info(selected_device)[0]

    # Find the device with the least memory allocated
    for device in devices[1:]:
        free_memory = torch.cuda.mem_get_info(device)[0]
        if free_memory > max_free_memory:
            selected_device = device
            max_free_memory = free_memory

    return selected_device


def get_r_singular_value_truncation(matrix, r):
    # Compute Singular Value Decomposition (SVD)
    u, s, v = torch.svd(matrix)

    # Check if singular values are already sorted
    if not torch.all(torch.eq(s, torch.sort(s, descending=True).values)):
        # Sort singular values and vectors
        s_sorted, indices = torch.sort(s, descending=True)
        u_sorted = u[:, indices]
        v_sorted = v[:, indices]
        # Truncate singular values and vectors
        u_truncated = u_sorted[:, :r]
        s_truncated = s_sorted[:r]
        v_truncated = v_sorted[:, :r]
    else:
        # Truncate singular values and vectors directly
        u_truncated = u[:, :r]
        s_truncated = s[:r]
        v_truncated = v[:, :r]

    # Reconstruct the matrix using truncated singular values and vectors
    reconstructed_matrix = torch.matmul(torch.matmul(u_truncated, torch.diag(s_truncated)), v_truncated.t())

    return reconstructed_matrix


def inverse_sqrt_matrix(matrix):
    # Compute singular value decomposition
    u, s, v = torch.svd(matrix)

    # Take the square root of singular values and compute their inverses
    sqrt_s = torch.sqrt(s)
    inv_sqrt_s = 1.0 / sqrt_s

    # Construct the diagonal matrix with inverse square root singular values
    inv_sqrt_matrix = torch.matmul(u, torch.matmul(torch.diag(inv_sqrt_s), v.t()))

    return inv_sqrt_matrix

def create_directory(path):
    # Check if the directory already exists
    if not os.path.exists(path):
        # Create the directory and all parent directories
        os.makedirs(path)
        print(f"Directory created: {path}")
    else:
        print(f"Directory already exists: {path}")

