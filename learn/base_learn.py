import os
import json
import math
import random
import numpy as np
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool

from learn import data_adjustment
import SekitobaLibrary as lib
import SekitobaDataManage as dm
# from learn import simulation


def lg_main(data, answer_key, category_index_list, index=None):
    params = {}
    file_name = "{}_best_params.json".format(answer_key)

    if os.path.isfile(file_name) and not index is None:
        f = open(file_name, "r")
        params = json.load(f)[index]
        f.close()
    else:
        params["learning_rate"] = 0.01
        params["num_iteration"] = 10000
        params["max_depth"] = 200
        params["num_leaves"] = 175
        params["min_data_in_leaf"] = 25
        params["lambda_l1"] = 0
        params["lambda_l2"] = 0

    p = list(zip(data["teacher"], data["answer"]))
    test_p = list(zip(data["test_teacher"], data["test_answer"]))
    random.shuffle(p)
    random.shuffle(test_p)
    data["teacher"], data["answer"] = zip(*p)
    data["test_teacher"], data["test_answer"] = zip(*test_p)
    data["teacher"] = list(data["teacher"])
    data["answer"] = list(data["answer"])
    data["test_teacher"] = list(data["test_teacher"])
    data["test_answer"] = list(data["test_answer"])

    lgbm_params = {
        "boosting_type": "gbdt",
        "objective": "regression_l2",
        "metric": "l2",
        "early_stopping_rounds": 30,
        "learning_rate": params["learning_rate"],
        "num_iteration": params["num_iteration"],
        "min_data_in_bin": 1,
        "max_depth": params["max_depth"],
        "num_leaves": params["num_leaves"],
        "min_data_in_leaf": params["min_data_in_leaf"],
        "lambda_l1": params["lambda_l1"],
        "lambda_l2": params["lambda_l2"],
        "device_type": "cuda",
    }

    index_list = list(range(0, len(data["answer"])))
    random.shuffle(index_list)

    lgb_train = lgb.Dataset(
        np.array(data["teacher"]), np.array(data["answer"]), categorical_feature=category_index_list
    )
    lgb_vaild = lgb.Dataset(
        np.array(data["test_teacher"]), np.array(data["test_answer"]), categorical_feature=category_index_list
    )

    bst = lgb.train(params=lgbm_params, train_set=lgb_train, valid_sets=[lgb_train, lgb_vaild], num_boost_round=5000)

    return bst


def cat_main(data, category_index_list, index=None):
    params = {}

    train_pool = Pool(
        data=np.array(data["teacher"]),
        label=np.array(data["answer"]),
        # cat_features=category_index_list,
    )
    val_pool = Pool(
        data=np.array(data["test_teacher"]),
        label=np.array(data["test_answer"]),
        # cat_features=category_index_list,
    )

    params = {}
    # if os.path.isfile(CAT_BEST_PARAMS_FILE) and not index == None:
    #    f = open(CAT_BEST_PARAMS_FILE, "r")
    #    params = json.load(f)[index]
    #    f.close()
    # else:
    #    params["learning_rate"] = 0.01
    #    params["depth"] = 6
    #    params["l2_leaf_reg"] = 175
    #    params["random_strength"] = 25

    params["learning_rate"] = 0.01
    params["depth"] = 6
    params["l2_leaf_reg"] = 175
    params["random_strength"] = 25

    cat_params = {
        "task_type": "GPU",
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        # "eval_metric": "NDCG:top=2",  # 評価したい順位に合わせて調整
        "iterations": 20000,  # 大きめに設定してearly_stoppingで止める
        "learning_rate": params["learning_rate"],
        "depth": params["depth"],  # 4, 6, 8 で調整
        "l2_leaf_reg": params["l2_leaf_reg"],  # 1.0 〜 10.0 で調整
        "random_strength": params["random_strength"],
        "bootstrap_type": "Bernoulli",
        "subsample": 0.8,
        "random_seed": 42,
        "verbose": 200,
    }
    model = CatBoostRegressor(**cat_params)
    model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50, verbose=300)
    return model


def importance_check(model, file_name):
    result = []
    importance_data = model.feature_importance()
    f = open("common/rank_score_data.txt")
    all_data = f.readlines()
    f.close()
    c = 0

    for i in range(0, len(all_data)):
        str_data = all_data[i].replace("\n", "")

        if "False" in str_data:
            continue

        result.append({"key": str_data, "score": importance_data[c]})
        c += 1

    result = sorted(result, key=lambda x: x["score"], reverse=True)

    wf = open(file_name, "w")

    for i in range(0, len(result)):
        wf.write("{}: {}\n".format(result[i]["key"], result[i]["score"]))


def main(data, state="test"):
    model_result = {}
    result = {}
    l = 1
    category_index_list = lib.create_category_index(data["category"])

    for answer_key in lib.predict_pace_key_list:
        learn_data = data_adjustment.data_check(data, answer_key, state=state)
        lib.dic_append(model_result, answer_key, [])

        for i in range(0, l):
            # model = lg_main(learn_data, answer_key, category_index_list, index=i)
            model = cat_main(learn_data, category_index_list, index=i)
            model_result[answer_key].append(model)

    for answer_key in lib.predict_pace_key_list:
        data_adjustment.score_check(data, model_result[answer_key], answer_key, result, score_years=lib.simu_years)
        # importance_check(model_result[answer_key][0], "{}_importance.txt".format(answer_key))

    dm.pickle_upload("predict_pace_data.pickle", result)
    dm.pickle_upload(lib.name.model_name(), model_result)
