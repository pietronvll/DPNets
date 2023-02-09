import os
from typing import Optional
import pandas as pd
import numpy as np
from numpy.typing import NDArray
import scipy.sparse

def hash_to_idxs1d(arr:NDArray) -> dict:
    idxs = {}
    for idx, hash_value in enumerate(arr):
        idxs[hash_value] = idx
    return idxs

def load_ratings(data_path: str) -> pd.DataFrame:
    raw_data = pd.read_csv(os.path.join(data_path, 'ratings.csv'), header=0)
    raw_data['timestamp'] = pd.to_datetime(raw_data['timestamp'], unit='s')
    return raw_data

def get_yearly_data(df:pd.DataFrame, begin_of_year:int, end_of_year:int) -> pd.DataFrame:
    start_date = pd.Timestamp(year=begin_of_year, month=1, day=1, hour=0)
    end_date = pd.Timestamp(year=end_of_year, month=12, day=31, hour=23)

    mask = (df['timestamp'] > start_date) & (df['timestamp'] <= end_date)
    return df.loc[mask]

def make_dataset(in_df:pd.DataFrame, out_df:pd.DataFrame, min_reviews:Optional[int]) -> tuple:
    unique_users = np.intersect1d(in_df['userId'].unique(), out_df['userId'].unique())
    users_idxs = hash_to_idxs1d(unique_users)

    movies = np.union1d(in_df['movieId'].unique(), out_df['movieId'].unique())
    movies_idxs = hash_to_idxs1d(movies)

    def get_idxs(usr_movie_ids:NDArray) -> tuple:
        uid, mid = usr_movie_ids
        return (users_idxs[uid], movies_idxs[mid])

    input_idxs = np.asarray(
        list(
            map(
                    get_idxs, 
                    (in_df.loc[in_df['userId'].isin(unique_users)][['userId', 'movieId']]).to_numpy()
                )
            )
        )
    output_idxs = np.asarray(
        list(
            map(
                    get_idxs, 
                    (out_df.loc[out_df['userId'].isin(unique_users)][['userId', 'movieId']]).to_numpy()
                )
            )
    )
    one_in = np.ones((input_idxs.shape[0],))
    one_out = np.ones((output_idxs.shape[0],))
    shape = (unique_users.shape[0], movies.shape[0])

    X = (scipy.sparse.csc_array((one_in, (input_idxs[:, 0], input_idxs[:, 1])), shape = shape)).toarray()
    Y = (scipy.sparse.csc_array((one_out, (output_idxs[:, 0], output_idxs[:, 1])), shape = shape)).toarray()
    if min_reviews is None:
        return (X, Y), unique_users, movies
    else:
        min_review_mask = np.logical_and(np.sum(Y, axis = 0) > min_reviews, np.sum(Y, axis = 0) > min_reviews)
        return (X[:, min_review_mask], Y[:, min_review_mask]), unique_users, movies[min_review_mask] 