import math
from tqdm import tqdm
from mpi4py import MPI

from data_analyze.once_data import OnceData

import SekitobaLibrary as lib
import SekitobaDataManage as dm
import SekitobaDataCreate as dc


def main(update=False):
    result = None
    comm = MPI.COMM_WORLD  # COMM_WORLDは全体
    size = comm.Get_size()  # サイズ（指定されたプロセス（全体）数）
    rank = comm.Get_rank()  # ランク（何番目のプロセスか。プロセスID）
    manage_once_data = lib.ManageOnceData(comm, rank, size, lib.name)

    if not update:
        result = manage_once_data.not_update()
        return result

    if rank == 0:
        manage_once_data.start_once_data_rank0()
    else:
        od = OnceData()
        manage_once_data.start_once_data_not_rank0(od)

    dm.dl.data_clear()
    return result
