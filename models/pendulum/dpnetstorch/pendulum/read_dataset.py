# modified from https://github.com/erichson/koopmanAE/blob/master/read_dataset.py

import numpy as np
import torch
from scipy.special import ellipj, ellipk

from dpnetstorch.utils import MiniBatchGenerator


#******************************************************************************
# load data
#******************************************************************************
def load_data_from_name(dataset_name, steps, batch, device, **dataset_kwargs):
    Xtrain, Xtest, Xtrain_clean, Xtest_clean, m, n = data_from_name(dataset_name, **dataset_kwargs)

    # transfer to tensor
    Xtrain = torch.from_numpy(Xtrain).float().contiguous()
    Xtest = torch.from_numpy(Xtest).float().contiguous()

    Xtrain_clean = torch.from_numpy(Xtrain_clean).float().contiguous().to(device)
    Xtest_clean = torch.from_numpy(Xtest_clean).float().contiguous().to(device)

    trainDat = []
    start = 0
    for i in np.arange(steps,-1, -1):
        if i == 0:
            trainDat.append(Xtrain[start:])
        else:
            trainDat.append(Xtrain[start:-i])
        start += 1

    train_loader = MiniBatchGenerator(trainDat, batch_size=batch, shuffle=True)

    #******************************************************************************
    # Create Dataloader objects
    # #******************************************************************************

    #
    # train_data = torch.utils.data.TensorDataset(*trainDat)
    # del(trainDat)
    #
    # train_loader = DataLoader(dataset = train_data,
    #                               batch_size = batch,
    #                               shuffle = True)
    return train_loader, Xtrain, Xtest, Xtrain_clean, Xtest_clean, m, n

#******************************************************************************
# Read in data
#******************************************************************************
def data_from_name(name, noise = 0.0, theta=2.4, high_dim=False):
    if name == 'pendulum_lin':
        return pendulum_lin(noise, high_dim)
    if name == 'pendulum':
        return pendulum(noise, theta, high_dim)
    else:
        raise ValueError('dataset {} not recognized'.format(name))


def rescale(Xsmall, Xsmall_test):
    #******************************************************************************
    # Rescale data
    #******************************************************************************
    Xmin = Xsmall.min()
    Xmax = Xsmall.max()
    
    Xsmall = ((Xsmall - Xmin) / (Xmax - Xmin)) 
    Xsmall_test = ((Xsmall_test - Xmin) / (Xmax - Xmin)) 

    return Xsmall, Xsmall_test


def pendulum_lin(noise, rotate_to_high_dim=True):
    
    np.random.seed(0)

    def sol(t,theta0):
        S = np.sin(0.5*(theta0) )
        K_S = ellipk(S**2)
        omega_0 = np.sqrt(9.81)
        sn,cn,dn,ph = ellipj( K_S - omega_0*t, S**2 )
        theta = 2.0*np.arcsin( S*sn )
        d_sn_du = cn*dn
        d_sn_dt = -omega_0 * d_sn_du
        d_theta_dt = 2.0*S*d_sn_dt / np.sqrt(1.0-(S*sn)**2)
        return np.stack([theta, d_theta_dt],axis=1)
    
    
    anal_ts = np.arange(0, 2200*0.1, 0.1)
    
    X = sol(anal_ts, 0.8)
    
    X = X.T
    Xclean = X.copy()
    X += np.random.standard_normal(X.shape) * noise
    

    if rotate_to_high_dim:
        # Rotate to high-dimensional space
        Q = np.random.standard_normal((64,2))
        Q,_ = np.linalg.qr(Q)

        X = X.T.dot(Q.T) # rotate
        Xclean = Xclean.T.dot(Q.T)
        d= 64
    else:
        X = X.T
        Xclean = Xclean.T
        d=2
    
    # scale 
    X = 2 * (X - np.min(X)) / np.ptp(X) - 1
    Xclean = 2 * (Xclean - np.min(Xclean)) / np.ptp(Xclean) - 1

    
    # split into train and test set 
    X_train = X[0:600]   
    X_test = X[600:]

    X_train_clean = Xclean[0:600]   
    X_test_clean = Xclean[600:]    
    
    #******************************************************************************
    # Return train and test set
    #******************************************************************************
    return X_train, X_test, X_train_clean, X_test_clean, d, 1






def pendulum(noise, theta=2.4, rotate_to_high_dim=True):
    
    np.random.seed(1)

    def sol(t,theta0):
        S = np.sin(0.5*(theta0) )
        K_S = ellipk(S**2)
        omega_0 = np.sqrt(9.81)
        sn,cn,dn,ph = ellipj( K_S - omega_0*t, S**2 )
        theta = 2.0*np.arcsin( S*sn )
        d_sn_du = cn*dn
        d_sn_dt = -omega_0 * d_sn_du
        d_theta_dt = 2.0*S*d_sn_dt / np.sqrt(1.0-(S*sn)**2)
        return np.stack([theta, d_theta_dt],axis=1)
    
    
    anal_ts = np.arange(0, 2200*0.1, 0.1)
    X = sol(anal_ts, theta)
    
    X = X.T
    Xclean = X.copy()
    X += np.random.standard_normal(X.shape) * noise
    
    
    # Rotate to high-dimensional space
    if rotate_to_high_dim:
        Q = np.random.standard_normal((64,2))
        Q,_ = np.linalg.qr(Q)
    
        X = X.T.dot(Q.T) # rotate
        Xclean = Xclean.T.dot(Q.T)
        d = 64
    else:
        X = X.T
        Xclean = Xclean.T
        d = 2

    # scale
    X = 2 * (X - np.min(X)) / np.ptp(X) - 1
    Xclean = 2 * (Xclean - np.min(Xclean)) / np.ptp(Xclean) - 1

    
    # split into train and test set 
    X_train = X[0:600]   
    X_test = X[600:]

    X_train_clean = Xclean[0:600]   
    X_test_clean = Xclean[600:]     
    
    #******************************************************************************
    # Return train and test set
    #******************************************************************************
    return X_train, X_test, X_train_clean, X_test_clean, d, 1
