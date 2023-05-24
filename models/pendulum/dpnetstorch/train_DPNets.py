import copy
from collections import defaultdict

import torch
from torch.linalg import eigh

from dpnetstorch.model_DPNets import covariances, DPNet
from dpnetstorch.utils import *


def train_DPNet(model: DPNet, train_loader, train_set, lr, weight_decay,
                lamb, num_epochs, learning_rate_change, epoch_update, gradclip=1, remove_mean=False, mode=None,
                log_interval=20, device=None, validation_loader=None, optimizer='adamW',
                mode_inv='trunc', call_back=None, folder=None):

    if optimizer == 'adamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        NotImplementedError(f"optimizer {optimizer} not implemented")

    def lr_scheduler(optimizer, epoch, lr_decay_rate, decayEpoch=[]):
                    """Decay learning rate by a factor of lr_decay_rate every lr_decay_epoch epochs"""
                    if epoch in decayEpoch:
                        for param_group in optimizer.param_groups:
                            param_group['lr'] *= lr_decay_rate
                        return optimizer
                    else:
                        return optimizer

    epoch_hist = []

    loss_hist = []
    corr_hist = []
    corr_term_hist = []
    P_score_hist = []
    P_score_alt_hist = []
    reg_hist = []
    grad_norm_hist = []


    val_loss_hist = []
    val_corr_hist = []
    val_corr_term_hist = []
    val_P_score_hist = []
    val_P_score_alt_hist = []
    val_reg_hist = []

    cov_metrics_hist = defaultdict(list)

    best_model = copy.deepcopy(model)
    best_P_score = 0
    best_epoch = 0

    for epoch in range(num_epochs):
        model.train()
        for batch_idx, (x, y) in enumerate(train_loader):
            data_x = x.to(device)
            data_y = y.to(device)

            loss, corr_term, corr, reg_term, P_score, P_score_alt, cov_metrics = \
                get_loss(model, data_x, data_y, lamb, remove_mean=remove_mean, mode=mode,
                         device=device, mode_inv=mode_inv)

            # ===================backward====================
            optimizer.zero_grad()
            loss.backward()
            grad_norm = compute_gradient_norm(model)
            if gradclip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradclip)  # gradient clip
            optimizer.step()

            epoch_hist.append(epoch)
            loss_hist.append(loss.detach().cpu().numpy())

            corr_hist.append(corr.detach().cpu().numpy())
            corr_term_hist.append(corr_term.detach().cpu().numpy())
            P_score_hist.append(P_score.detach().cpu().numpy())
            P_score_alt_hist.append(P_score_alt.detach().cpu().numpy())
            reg_hist.append(reg_term.detach().cpu().numpy())
            grad_norm_hist.append(grad_norm)
            for k in ['cond_00', 'cond_tt']:
                cov_metrics_hist[f"train_{k}"].append(cov_metrics[k])

        # schedule learning rate decay
        lr_scheduler(optimizer, epoch, lr_decay_rate=learning_rate_change, decayEpoch=epoch_update)

        if (epoch) % log_interval == 0 or epoch ==num_epochs-1:

            print('********** Epoch %s **********' %(epoch+1))

            print("loss: ", loss.item())
            print("corr_term: ", corr_term.item())
            print("corr: ", corr.item())
            print("reg: ", reg_term.item())
            print("P_score: ", P_score.item())
            print("P_score_alt: ", P_score_alt.item())
            print("grad norm: ", grad_norm)
            for k in ['cond_00', 'cond_tt', 'cond_0t']:
                print(f"train {k}: {cov_metrics[k]}")

            if P_score_alt.item() > best_P_score:
                with torch.no_grad():
                    model.predictor_init(*train_set)
                    best_model = copy.deepcopy(model)
                    best_P_score = P_score_alt.item()
                    best_epoch = epoch

            if call_back is not None:
                with torch.no_grad():
                    call_back()

            if validation_loader is not None:
                model.eval()
                with torch.no_grad():
                    for batch_idx, (x, y) in enumerate(validation_loader):
                        data_x = x.to(device)
                        data_y = y.to(device)

                        val_loss, val_corr_term, val_corr, val_reg_term, val_P_score, val_P_score_alt,\
                            cov_metrics = \
                            get_loss(model, data_x, data_y, lamb, remove_mean=remove_mean,
                                     mode=mode,
                                     device=device, mode_inv=mode_inv)

                    val_corr_hist.append(val_corr.detach().cpu().numpy())
                    val_corr_term_hist.append(val_corr_term.detach().cpu().numpy())
                    val_P_score_hist.append(val_P_score.detach().cpu().numpy())
                    val_P_score_alt_hist.append(val_P_score.detach().cpu().numpy())
                    val_reg_hist.append(val_reg_term.detach().cpu().numpy())

                    print('\n')
                    print("val_loss: ", val_loss.item())
                    print("val_corr_term: ", val_corr_term.item())
                    print("val_corr: ", val_corr.item())
                    print("val_reg: ", val_reg_term.item())
                    print("val_P_score: ", val_P_score.item())
                    print("val_P_score_alt: ", val_P_score_alt.item())

    res_dict = dict(corr_hist=corr_hist, corr_term_hist=corr_term_hist, P_score_hist=P_score_hist,
                    reg_hist=reg_hist, loss_hist=loss_hist, epoch_hist=epoch_hist, P_score_alt_hist=P_score_alt_hist,
                    val_corr_hist=val_corr_hist, val_corr_term_hist=val_corr_term_hist, val_P_score_hist=val_P_score_hist,
                    val_reg_hist=val_reg_hist, val_loss_hist=val_loss_hist, val_P_score_alt_hist=val_P_score_alt_hist,
                    grad_norm_hist=grad_norm_hist, **cov_metrics_hist)
    res_dict = {k: np.array(v) for k, v in res_dict.items()}

    model.predictor_init(*train_set)
    if folder is not None:
        torch.save(model.state_dict(), folder + '/final_model' + '.pkl')
        torch.save(best_model.state_dict(), folder + f'/best_model_epoch{best_epoch}' + '.pkl')

    return model, optimizer, res_dict, dict(best_model=best_model, best_epoch=best_epoch, best_P_alt_score=best_P_score)


def get_loss(model, data, data_lagged, lamb, remove_mean, mode, eps_P=1e-6, device=None,
             mode_inv='trunc'):

    out_x = model.lobe_x(data)
    out_y = model.lobe_y(data_lagged)

    c00, c0t, ctt = covariances(out_x, out_y, remove_mean=remove_mean)

    with torch.no_grad():
        cov_metrics = get_metrics_on_covariances(c00, ctt, c0t)
        # P_score_alt = torch.trace(ctt_inv @ c0t.T @ c00_inv @ c0t)
        # P_score_alt = torch.trace(torch.linalg.lstsq(ctt,  c0t.T,).solution @ torch.linalg.lstsq(c00, c0t).solution)
        P_score_alt = compute_reference_P_score(c00, c0t, ctt)

    c00_sqrt_inv = sym_inverse(c00, return_sqrt=True, epsilon=eps_P, mode=mode_inv)
    ctt_sqrt_inv = sym_inverse(ctt, return_sqrt=True, epsilon=eps_P, mode=mode_inv)

    P_score = torch.sum((c00_sqrt_inv @ c0t @ ctt_sqrt_inv)**2)
    # P_score = torch.pow(torch.norm(c00_sqrt_inv @ c0t @ ctt_sqrt_inv, 'fro'), 2)

    r1, r2 = c0t.shape
    reg_1 = torch.sum((c00 - torch.eye(r1).to(device))**2)
    reg_2 = torch.sum((ctt - torch.eye(r2).to(device))**2)
    reg_term = 0.5*(reg_1 + reg_2)

    # _, s_00, _ = torch.svd(c00)
    # _, s_tt, _ = torch.svd(ctt)
    correlation = torch.sum(c0t**2)
    max_eig_00 = torch.linalg.matrix_norm(c00, ord=2)
    max_eig_tt = torch.linalg.matrix_norm(ctt, ord=2)

    # correlation_term = correlation / (s_00[0] * s_tt[0])
    correlation_term = correlation / (max_eig_00 * max_eig_tt)

    if mode == 'S_reg':
        total_loss = - correlation_term + lamb * reg_term
    elif mode == 'P_reg':
        total_loss = - P_score + lamb * reg_term
    elif mode == 'S':
        total_loss = - correlation_term
    elif mode == 'P':
        total_loss = - P_score
    elif mode == 'P_alt':
        total_loss = - P_score_alt
    elif mode == 'P_alt_reg':
        total_loss = - P_score_alt + lamb * reg_term
    elif mode == 'alt_score':
        total_loss = - correlation + lamb * reg_term
    elif mode == 'onlyreg':
        total_loss = reg_term
    elif mode == 'onlyreg1':
        total_loss = reg_1
    else:
        raise NotImplementedError(f'mode={mode} not implemented')

    return total_loss, correlation_term, correlation, reg_term, P_score, P_score_alt, cov_metrics

def compute_reference_P_score(c00, c0t, ctt, eps=1e-6):
    c00_sqrt_inv = sym_inverse(c00, return_sqrt=True, epsilon=eps, mode='trunc')
    ctt_sqrt_inv = sym_inverse(ctt, return_sqrt=True, epsilon=eps, mode='trunc')
    return torch.sum((c00_sqrt_inv @ c0t @ ctt_sqrt_inv)**2)


# The following functions are taken from the deeptime library


def sym_inverse(mat, epsilon: float = 1e-6, return_sqrt=False, mode='regularize'):
    """ Utility function that returns the inverse of a matrix, with the
    option to return the square root of the inverse matrix.

    Parameters
    ----------
    mat: numpy array with shape [m,m]
        Matrix to be inverted.
    epsilon : float
        Cutoff for eigenvalues.
    return_sqrt: bool, optional, default = False
        if True, the square root of the inverse matrix is returned instead
    mode: str, default='trunc'
        Whether to truncate eigenvalues if they are too small or to regularize them by taking the absolute value
        and adding a small positive constant. :code:`trunc` leads to truncation, :code:`regularize` leads to epsilon
        being added to the eigenvalues after taking the absolute value

    Returns
    -------
    x_inv: numpy array with shape [m,m]
        inverse of the original matrix
    """
    eigval, eigvec = symeig_reg(mat, epsilon, mode)

    # Build the diagonal matrix with the filtered eigenvalues or square
    # root of the filtered eigenvalues according to the parameter
    if return_sqrt:
        diag = torch.diag(torch.sqrt(1. / eigval))
    else:
        diag = torch.diag(1. / eigval)

    return eigvec.t() @ diag @ eigvec


def symeig_reg(mat, epsilon: float = 1e-6, mode='regularize', eigenvectors=True):
    r""" Solves a eigenvector/eigenvalue decomposition for a hermetian matrix also if it is rank deficient.

    Parameters
    ----------
    mat : torch.Tensor
        the hermetian matrix
    epsilon : float, default=1e-6
        Cutoff for eigenvalues.
    mode : str, default='regularize'
        Whether to truncate eigenvalues if they are too small or to regularize them by taking the absolute value
        and adding a small positive constant. :code:`trunc` leads to truncation, :code:`regularize` leads to epsilon
        being added to the eigenvalues after taking the absolute value
    eigenvectors : bool, default=True
        Whether to compute eigenvectors.

    Returns
    -------
    (eigval, eigvec) : Tuple[torch.Tensor, Optional[torch.Tensor]]
        Eigenvalues and -vectors.
    """

    if mode == 'regularize':
        identity = torch.eye(mat.shape[0], dtype=mat.dtype, device=mat.device)
        mat = mat + epsilon * identity

    # Calculate eigvalues and potentially eigvectors
    eigval, eigvec = eigh(mat)

    if eigenvectors:
        eigvec = eigvec.transpose(0, 1)

    if mode == 'trunc':
        # Filter out Eigenvalues below threshold and corresponding Eigenvectors
        mask = eigval > epsilon
        eigval = eigval[mask]
        if eigenvectors:
            eigvec = eigvec[mask]
    elif mode == 'regularize':
        # Calculate eigvalues and eigvectors
        eigval = torch.abs(eigval)
    elif mode == 'clamp':
        eigval = torch.clamp_min(eigval, min=epsilon)

    return eigval, eigvec



