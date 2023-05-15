import scipy.io
import numpy as np
from rich.progress import track
from pathlib import Path

def regularize_mesh(x, y, dx = 0.05, dy = 0.05):
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)
    x_new = np.arange(x_min, x_max, dx)
    y_new = np.arange(y_min, y_max, dy)
    return np.meshgrid(x_new, y_new)

def make_mask(x, y):
    #Control mask
    total_area = np.prod([np.max(x) - np.min(x), np.max(y) - np.min(y)])
    circle_area = np.pi*(0.5**2)
    expected_ratio = circle_area/total_area

    x_reg, y_reg = regularize_mesh(x, y)
    z = np.stack([x, y], axis = 1)
    z_reg = np.stack([x_reg.flatten(), y_reg.flatten()], axis = 1)
    mask = []
    num_added = 0
    num_empty = 0
    for pt_idx, pt in track(enumerate(z_reg), total = z_reg.shape[0], description = "Remeshing..."):
        dist = np.linalg.norm(z - pt, axis = 1)
        argmin_idx = np.argmin(dist)
        if dist[argmin_idx] < 1e-6:
            mask.append([argmin_idx, pt_idx])
            num_added += 1
        else:
            num_empty += 1
    print(f"Added {num_added} points, {num_empty} empty points. Ratio is {num_empty/num_added:.5f}, expected {expected_ratio:.5f}.")
    mask = np.array(mask)
    return mask

def remesh_variable(x, y, var, mask, fill_value = 0.0):
    x, y = regularize_mesh(x, y)
    var_remesh = np.zeros((x.flatten().shape[0], var.shape[1]), dtype = var.dtype)
    var_remesh.fill(fill_value)
    var_remesh[mask[:, 1]] = var[mask[:, 0]]
    return np.reshape(var_remesh, x.shape + (var.shape[1],))


if __name__ == "__main__":
    model_dir = Path(__file__).parent.parent
    data_dir = model_dir / 'data'
    #Check if the file cylinder2d.npz already exists
    if not (data_dir / 'cylinder2d_remesh.npz').exists():
        #Check if cylinder2d_original_mesh.mat already exists
        if not (data_dir / 'Cylinder2D.mat').exists():
            raise FileNotFoundError(f"File {data_dir / 'cylinder2d_original_mesh.mat'} not found. Please download Cylinder2d.mat from https://o365coloradoedu-my.sharepoint.com/:f:/g/personal/mara4513_colorado_edu/EnMZcTjA6BVBjovGVJT3hk4BIemGxYF9lO6ry0SyizIjoQ?e=fuHKi2 and place it in {data_dir}.")
        else:
            data = scipy.io.loadmat(data_dir / "Cylinder2D.mat")
            x, y = data['x_star'][:,0], data['y_star'][:,0]
            times = data['t_star'][:,0]
            C = data['C_star']
            P = data['P_star']
            U = data['U_star']
            V = data['V_star']
            mask = make_mask(x, y)
            x_remesh, y_remesh = regularize_mesh(x, y)
            data_dict = {
                'x': x_remesh,
                'y': y_remesh,
                'P': remesh_variable(x, y, P, mask),
                'U': remesh_variable(x, y, U, mask),
                'V': remesh_variable(x, y, V, mask),
                'C': remesh_variable(x, y, C, mask),
                'times': times
            }
            np.savez(data_dir / 'cylinder2d_remesh.npz', **data_dict)