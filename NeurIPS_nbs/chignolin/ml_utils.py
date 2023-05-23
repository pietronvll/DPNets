from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegressionCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import logging


def density_cluster(collective_vars:np.ndarray, **dbscan_args) -> np.ndarray:
    if collective_vars.ndim == 1:
        collective_vars = collective_vars.reshape(-1, 1)
    dbscan = DBSCAN(**dbscan_args)
    dbscan.fit(collective_vars)
    labels = dbscan.labels_

    # Number of clusters in labels, ignoring noise if present.
    n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise_ = list(labels).count(-1)

    logging.info("Estimated number of clusters: %d" % n_clusters_)
    logging.info("Estimated number of noise points: %d" % n_noise_)
    return labels

def gmm_bic_score(estimator, X):
    """Callable to pass to GridSearchCV that will use the BIC score."""
    # Make it negative since GridSearchCV expects a score to maximize
    return -estimator.bic(X)

def gmm_cluster(collective_vars:np.ndarray) -> np.ndarray:
    if collective_vars.ndim == 1:
        collective_vars = collective_vars.reshape(-1, 1)
    param_grid = {
        "n_components": range(1, 7),
        "covariance_type": ["spherical", "tied", "diag", "full"],
    }
    grid_search = GridSearchCV(
        GaussianMixture(), param_grid=param_grid, scoring=gmm_bic_score
    )
    grid_search.fit(collective_vars)
    return grid_search.best_estimator_.predict(collective_vars)

def prepare_classification_dataset(descriptors:pd.DataFrame, labels:np.ndarray, samples_per_class:int, regex_filter:str=None, states_subset:list = None):
    selected_labels = []
    configurations = []
    if states_subset is None:
        unique_labels = set(labels)
    else:
        unique_labels = set(states_subset)

    if regex_filter is not None:
        feature_names = descriptors.filter(regex=regex_filter).columns.to_list()
    else:
        feature_names = descriptors.columns.to_list()

    for label in unique_labels:
        if label != -1: #Skip noisy points
            #select label
            df = descriptors.loc[labels == label]
            #select descriptors and sample
            replace = False
            if samples_per_class > len(df):
                logging.warn("The asked number of samples is higher than the possible unique values. Sampling with replacement")
                replace = True
            if regex_filter is not None:
                config_i = df.filter(regex=regex_filter).sample(n=samples_per_class, replace=replace).values   
            else:
                config_i = df.sample(n=samples_per_class, replace=replace).values 
            configurations.append(config_i)
            selected_labels.extend([label]*samples_per_class)
    selected_labels = np.array(selected_labels)
    configurations = np.vstack(configurations)
    return configurations, selected_labels, feature_names

def scorer(estimator, X, y):
    num_not_null = np.mean(np.sum(estimator.coef_ != 0, axis=1))
    accuracy = accuracy_score(y, estimator.predict(X))
    cost_by_class =  (1 - accuracy)*100 + num_not_null
    return -cost_by_class

def classification_pipeline(**kwargs):
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(
            penalty='l1', 
            solver='liblinear', 
            multi_class='ovr', 
            fit_intercept=False, 
            scoring=scorer,
            **kwargs
        )
    )
    return pipeline