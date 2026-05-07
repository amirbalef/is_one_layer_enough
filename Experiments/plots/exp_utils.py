import pickle
import pandas as pd
import io
import torch

def get_multiclass_tabarena():
    multiclass_tasks = {
    363704: {'repeats': 3, 'folds': 3, 'samples': 4424, 'num_features': 37},
    363702: {'repeats': 3, 'folds': 3, 'samples': 3190, 'num_features': 61},
    363711: {'repeats': 10, 'folds': 3, 'samples': 1699, 'num_features': 112},
    363707: {'repeats': 10, 'folds': 3, 'samples': 1353, 'num_features': 10},
    363614: {'repeats': 10, 'folds': 3, 'samples': 898,  'num_features': 7},
    363685: {'repeats': 10, 'folds': 3, 'samples': 1014, 'num_features': 39},}
    return multiclass_tasks

def get_binary_tabarena():
    binary_tasks = {
        363619: {'repeats': 3, 'folds': 3, 'samples': 10000, 'num_features': 11},
        363624: {'repeats': 3, 'folds': 3, 'samples': 9822,  'num_features': 86},
        363623: {'repeats': 3, 'folds': 3, 'samples': 5000,  'num_features': 87},
        363706: {'repeats': 3, 'folds': 3, 'samples': 6819,  'num_features': 95},
        363689: {'repeats': 3, 'folds': 3, 'samples': 7491,  'num_features': 65},
        363694: {'repeats': 3, 'folds': 3, 'samples': 5910,  'num_features': 20},
        363700: {'repeats': 3, 'folds': 3, 'samples': 2584,  'num_features': 16},
        363674: {'repeats': 10, 'folds': 3, 'samples': 2400, 'num_features': 31},
        363682: {'repeats': 10, 'folds': 3, 'samples': 1723, 'num_features': 26},
        363629: {'repeats': 10, 'folds': 3, 'samples': 1500, 'num_features': 14},
        363671: {'repeats': 10, 'folds': 3, 'samples': 768,  'num_features': 9},
        363626: {'repeats': 10, 'folds': 3, 'samples': 1000, 'num_features': 42},
        363684: {'repeats': 10, 'folds': 3, 'samples': 2240, 'num_features': 21},
        363621: {'repeats': 10, 'folds': 3, 'samples': 748,  'num_features': 7},
        363696: {'repeats': 10, 'folds': 3, 'samples': 1054, 'num_features': 5},
    }
    return binary_tasks

def get_reg_tabarena():
    reg_tasks = {
        363612: {'repeats': 10, 'folds': 3, 'samples': 1503, 'num_features': 6},
        363615: {'repeats': 10, 'folds': 3, 'samples': 1538, 'num_features': 8},
        363625: {'repeats': 10, 'folds': 3, 'samples': 1030, 'num_features': 9},
        363675: {'repeats': 10, 'folds': 3, 'samples': 1338, 'num_features': 7},
        363698: {'repeats': 10, 'folds': 3, 'samples': 907,  'num_features': 7},
        363708: {'repeats': 3,  'folds': 3, 'samples': 6497, 'num_features': 13},
    }
    return reg_tasks

def get_binary_pmlbmini():
    return {
        13: {'repeats': 1, 'folds': 10, 'samples': 286, 'num_features': 10},
        27: {'repeats': 1, 'folds': 10, 'samples': 368, 'num_features': 23},
        39: {'repeats': 1, 'folds': 10, 'samples': 208, 'num_features': 61},
        42: {'repeats': 1, 'folds': 10, 'samples': 306, 'num_features': 4},
        52: {'repeats': 1, 'folds': 10, 'samples': 270, 'num_features': 14},
        54: {'repeats': 1, 'folds': 10, 'samples': 155, 'num_features': 20},
        55: {'repeats': 1, 'folds': 10, 'samples': 435, 'num_features': 17},
        57: {'repeats': 1, 'folds': 10, 'samples': 351, 'num_features': 35},
        3495: {'repeats': 1, 'folds': 10, 'samples': 267, 'num_features': 23},
        3496: {'repeats': 1, 'folds': 10, 'samples': 349, 'num_features': 45},
        3503: {'repeats': 1, 'folds': 10, 'samples': 50, 'num_features': 5},
        3538: {'repeats': 1, 'folds': 10, 'samples': 132, 'num_features': 4},
        3539: {'repeats': 1, 'folds': 10, 'samples': 200, 'num_features': 8},
        3540: {'repeats': 1, 'folds': 10, 'samples': 120, 'num_features': 4},
        3542: {'repeats': 1, 'folds': 10, 'samples': 264, 'num_features': 5},
        3543: {'repeats': 1, 'folds': 10, 'samples': 500, 'num_features': 6},
        3550: {'repeats': 1, 'folds': 10, 'samples': 83, 'num_features': 4},
        3552: {'repeats': 1, 'folds': 10, 'samples': 100, 'num_features': 7},
        3554: {'repeats': 1, 'folds': 10, 'samples': 180, 'num_features': 32},
        3555: {'repeats': 1, 'folds': 10, 'samples': 250, 'num_features': 3},
        3556: {'repeats': 1, 'folds': 10, 'samples': 97, 'num_features': 11},
        3558: {'repeats': 1, 'folds': 10, 'samples': 52, 'num_features': 9},
        3562: {'repeats': 1, 'folds': 10, 'samples': 87, 'num_features': 4},
        3565: {'repeats': 1, 'folds': 10, 'samples': 50, 'num_features': 6},
        3568: {'repeats': 1, 'folds': 10, 'samples': 92, 'num_features': 10},
        3570: {'repeats': 1, 'folds': 10, 'samples': 209, 'num_features': 9},
        3819: {'repeats': 1, 'folds': 10, 'samples': 106, 'num_features': 58},
        146188: {'repeats': 1, 'folds': 10, 'samples': 42, 'num_features': 12},
        146196: {'repeats': 1, 'folds': 10, 'samples': 160, 'num_features': 7},
        146208: {'repeats': 1, 'folds': 10, 'samples': 128, 'num_features': 7},
        146210: {'repeats': 1, 'folds': 10, 'samples': 88, 'num_features': 9},
        146236: {'repeats': 1, 'folds': 10, 'samples': 303, 'num_features': 14},
        146240: {'repeats': 1, 'folds': 10, 'samples': 32, 'num_features': 6},
        3722: {'repeats': 1, 'folds': 10, 'samples': 294, 'num_features': 14},
    }


def get_multiclass_cc18():
    multiclass_tasks = {
        11: {'repeats': 1,  'folds': 10, 'samples': 625,   'num_features': 5},
        14: {'repeats': 1, 'folds': 10, 'samples': 2000,  'num_features': 77},
        16: {'repeats': 1, 'folds': 10, 'samples': 2000,  'num_features': 65},
        18: {'repeats': 1, 'folds': 10, 'samples': 2000,  'num_features': 7},
        22: {'repeats': 1, 'folds': 10, 'samples': 2000,  'num_features': 48},
        23: {'repeats': 1,  'folds': 10, 'samples': 1473,  'num_features': 10},
        28: {'repeats': 1, 'folds': 10, 'samples': 5620,  'num_features': 65},
        45: {'repeats': 1,  'folds': 10, 'samples': 3190,  'num_features': 61},
        53: {'repeats': 1,  'folds': 10, 'samples': 846,   'num_features': 19},
        2074: {'repeats': 1, 'folds': 10, 'samples': 736,   'num_features': 20},
        2079: {'repeats': 1, 'folds': 10, 'samples': 841,   'num_features': 71},
        3549: {'repeats': 1, 'folds': 10, 'samples': 797,   'num_features': 5},
        3560: {'repeats': 1, 'folds': 10, 'samples': 5456,  'num_features': 25},
        9960: {'repeats': 1, 'folds': 10, 'samples': 6118,  'num_features': 52},
        9985: {'repeats': 1, 'folds': 10, 'samples': 9873,  'num_features': 33},
        14969: {'repeats': 1, 'folds': 10, 'samples': 1080, 'num_features': 82},
        146817: {'repeats': 1, 'folds': 10, 'samples': 1080, 'num_features': 82},
        146800: {'repeats': 1, 'folds': 10, 'samples': 1941, 'num_features': 28},
        146821: {'repeats': 1, 'folds': 10, 'samples': 1728, 'num_features': 7},
        146822: {'repeats': 1, 'folds': 10, 'samples': 2310, 'num_features': 20},
    }
    return multiclass_tasks

def get_all_tasks(benchmark="TabArena", task_type = "binary"):
    if benchmark == "TabArena":
        all_tasks = get_binary_tabarena()
        if task_type=="multiclass":
            all_tasks = get_multiclass_tabarena()
        elif task_type=="regression":
            all_tasks = get_reg_tabarena()
        elif task_type=="all":
            all_tasks.update(get_multiclass_tabarena())
            all_tasks.update(get_reg_tabarena())
    if benchmark == "TabArena_reg":
        all_tasks = get_reg_tabarena()
    if benchmark == "PMLBmini":
        all_tasks = get_binary_pmlbmini()
    if benchmark == "OpenMLCC18":
        all_tasks = get_multiclass_cc18()
    
    return all_tasks



def tasks_properties(task_ids):
    import openml
    import sys 
    sys.path.append("..")
    from util import  determine_repeats_and_folds
    number_of_repeats, folds = [], []
    number_of_samples = []
    num_features = []
    for task_id in  task_ids:
        task = openml.tasks.get_task(task_id)
        dataset = task.get_dataset()
        number_of_repeat, fold = determine_repeats_and_folds(task, dataset, False)
        number_of_repeats.append(number_of_repeat)
        folds.append(fold)
        X = dataset.get_data()[0]
        number_of_samples.append(X.shape[0])
        num_features.append(X.shape[1])
    return number_of_repeats, folds, number_of_samples, num_features


def layer_mappings():
    order= {f"layer_0_encoder": f"Input encoder"}  
    layer_type={}  
    for i in range(3):
        order[f"layer_{i}_col"] = f"Col ({i+1})"
        layer_type[f"layer_{i}_col"] = f"Column embedder"
    for i in range(3):
        order[f"layer_{i}_row"]  = f"Row ({i+1})"
        layer_type[f"layer_{i}_row"]  = f"Row interactor"
    for i in range(24):
        order[f"layer_{i}"]  = f"ICL ({i+1})"
        layer_type[f"layer_{i}"]  = f"ICL predictor"
    for i in range(12):
        order[f"layer_{i}_predictor"]  = f"ICL ({i+1})"
        layer_type[f"layer_{i}_predictor"] = f"ICL predictor"
    layer_type[f"layer_0_encoder"]= f"Input encoder"
    return order, layer_type




def cpu_unpickler(file_obj):
    class CPU_Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            # Handle torch storage loading
            if module == 'torch.storage' and name == '_load_from_bytes':
                return lambda b: torch.load(
                    io.BytesIO(b),
                    map_location=torch.device('cpu')
                )
            return super().find_class(module, name)

    try:
        return CPU_Unpickler(file_obj).load()
    except EOFError:
        return  {}



def load_results(all_tasks, model_configs, results_dir='../results/', component_contributions = False, layerwise_probing = False, embedding_distances = False, raw_predictions =False):
    task_id_with_errors = []
    results = []
    for task_id, task_info in all_tasks.items():
        repeats = task_info["repeats"]
        folds = task_info["folds"]
        for repeat in range(repeats):
            for fold in range(folds):
                for model in model_configs.keys():
                    for config in model_configs[model]:
                        try:
                            with open(results_dir + f'{task_id}/{repeat}_{fold}/{model}_{config}.pkl', 'rb') as f:
                                res = cpu_unpickler(f)
                                if res == {}:
                                    print(f"Empty result for task {task_id}, model {model}, config {config}")
                                    continue

                                info = {"dataset": task_id, "repeat":repeat, "fold" : fold , "model": model , "base_config": config.split("_")[0],"config": config, "layer": "main", "probing": "decoder",'task_type': res["task_type"], "n_classes": res["n_classes"], "metrics":res['test_scores'].keys()}#, "desc": res["config"]['desc']}
                                for metric in res['test_scores'].keys():
                                    info[metric] =res['test_scores'][metric]
                                if raw_predictions == True:
                                    info["y_test"] = res['y_test']
                                    if res["task_type"] != "regression":
                                        info["y_pred_proba"] = res['y_pred_proba']
                                results.append(info)

                                for item in res.keys():
                                    if "layer" in item:
                                        info = {"dataset": task_id, "repeat":repeat, "fold" : fold , "model": model, "base_config": config.split("_")[0],"config": config, "layer": item, "probing": "decoder",'task_type': res["task_type"], "n_classes": res["n_classes"], "metrics":res['test_scores'].keys()}#, "desc": res["config"]['desc']}
                                        if "test_scores" not in res[item]:
                                            continue
                                        for metric in res[item]["test_scores"].keys():  
                                            info[metric] = res[item]["test_scores"][metric]
                                        if raw_predictions == True:
                                            info["y_test"] = res['y_test']
                                            if res["task_type"] != "regression":
                                                info["y_pred_proba"] = res[item]['y_pred_proba']
                                        results.append(info)
                                        info = {"dataset": task_id, "repeat":repeat, "fold" : fold , "model": model, "base_config": config.split("_")[0],"config": config, "layer": item, "probing": "finetuned_decoder",'task_type': res["task_type"], "n_classes": res["n_classes"], "metrics":res['test_scores'].keys()}#, "desc": res["config"]['desc']}
                                        if "finetuned_decoder" in res[item]:
                                            for metric in res[item]["finetuned_decoder"]["test_scores"].keys():
                                                info[metric] = res[item]["finetuned_decoder"]["test_scores"][metric]
                                            if raw_predictions == True:
                                                info["y_test"] = res['y_test']
                                                if res["task_type"] != "regression":
                                                    info["y_pred_proba"] = res[item]["finetuned_decoder"]['y_pred_proba']
                                            results.append(info)
                                        
                                        if embedding_distances:
                                            for distance in ["embedding_distances", "feature_distances", "label_distances",
                                                             "embedding_distances_eps", "feature_distances_eps", "label_distances_eps"]:
                                                if distance in res[item]:
                                                    print(distance)
                                                    for subset_name, subset  in res[item][distance].items():
                                                        for type_of_distance, item_distance in subset.items():
                                                            if not isinstance(item_distance, dict):
                                                                continue
                                                            info = {"dataset": task_id, "repeat":repeat, "fold" : fold , "model": model, "base_config": config.split("_")[0],"config": config, "layer": item, "embedding_distances_part": distance}
                                                            info["embedding_distances_on"] = subset_name
                                                            info["embedding_distances_type"] = type_of_distance

                                                            if res["task_type"] == "regression":
                                                                if distance.endswith("_eps"):
                                                                    info["d_similar"]           = item_distance.get("d_similar")
                                                                    info["d_dissimilar"]         = item_distance.get("d_dissimilar")
                                                                    info["separation_gap_eps"]   = item_distance.get("separation_gap_eps")
                                                                else:
                                                                    info["intra_bin"]       = item_distance["intra_bin"]
                                                                    info["inter_bin"]       = item_distance["inter_bin"]
                                                                    info["separation_gap"]  = item_distance["separation_gap"]
                                                            else:
                                                                info["between_class"] = item_distance["between_class"]
                                                                info["within_class"] = item_distance["within_class"]
                                                            results.append(info)
                                                    

                                if layerwise_probing:
                                    res_layerwise = res.get("layerwise_probing", {})
                                    for probing in res_layerwise.keys():
                                        for item_layer in res_layerwise[probing].keys():
                                            for layer_against in res_layerwise[probing][item_layer].keys():
                                                info = {"dataset": task_id, "repeat":repeat, "fold" : fold ,  "model": model , "base_config": config.split("_")[0],"config": config, "layer": item_layer, "layer_against":layer_against , "probing": probing ,'task_type': res["task_type"], "n_classes": res["n_classes"], "metrics":res['test_scores'].keys()}#, "desc": res["config"]['desc']}
                                                for metric in res_layerwise[probing][item_layer][layer_against]["test"].keys():
                                                    info[metric] = res_layerwise[probing][item_layer][layer_against]["test"][metric]
                                                for metric in res_layerwise[probing][item_layer][layer_against]["train"].keys():
                                                    info["train_" +metric] = res_layerwise[probing][item_layer][layer_against]["train"][metric]
                                                if "cosine_similarity" in res_layerwise[probing][item_layer][layer_against]:
                                                    info["cosine_similarity"] = res_layerwise[probing][item_layer][layer_against]["cosine_similarity"]
                                                if "linear_cka" in res_layerwise[probing][item_layer][layer_against]:
                                                    info["linear_cka"] = res_layerwise[probing][item_layer][layer_against]["linear_cka"]
                                                results.append(info)
                                                
                                    # for probing in res[item]['probing_scores'].keys():
                                    #         info = {"dataset": task_id, "repeat":repeat, "fold" : fold , "model": model, "base_config": config.split("_")[0],"config": config, "layer": item , "probing": probing ,'task_type': res["task_type"], "n_classes": res["n_classes"], "metrics":res['test_scores'].keys()}#, "desc": res["config"]['desc']}
                                    #         for metric in res[item]['probing_scores'][probing].keys():
                                    #             info[metric] = res[item]['probing_scores'][probing][metric]
                                    #         results.append(info)

                                if component_contributions:
                                    res_layerwise_contribution_scores = res.get("contribution_scores", {})
                                    for item_layer, item_layer_v in res_layerwise_contribution_scores.items():
                                        for component in item_layer_v.keys():
                                            scores = res_layerwise_contribution_scores.get(item_layer, {}).get(component, {})
                                            for metric, score in scores.items():
                                                if metric in ["norm", "cosine", "cosine_residual"]:
                                                    for subset, subset_score in score.items():
                                                        info = {"dataset": task_id, "repeat":repeat, "fold" : fold ,  "model": model , "base_config": config.split("_")[0],"config": config, "layer": item_layer, "component": component , "subset": subset, "contribution_metric": metric, 'contribution_score': subset_score ,'task_type': res["task_type"], "n_classes": res["n_classes"]}
                                                        results.append(info)
                                                else:#if "feature_" in metric or "label" in metric:
                                                    subsection, subsection_name = score, metric
                                                    for metric_, score_ in subsection.items():
                                                        for subset, subset_score in score_.items():
                                                            info = {"dataset": task_id, "repeat":repeat, "fold" : fold ,  "model": model , "base_config": config.split("_")[0],"config": config, "layer": item_layer, "component": component , "subset": subset, "contribution_metric": metric_, 'contribution_score': subset_score , 'contribution_part': subsection_name ,'task_type': res["task_type"], "n_classes": res["n_classes"]}
                                                            results.append(info)
                                                # else:
                                                #     print(metric)

                        except FileNotFoundError:
                            print(f"File not found for task {task_id}, model {model}, config {config}", results_dir + f'{task_id}/{repeat}_{fold}/{model}_{config}.pkl')
                            task_id_with_errors.append(task_id)

    df = pd.DataFrame(results)
    task_id_with_errors = list(set(task_id_with_errors))
    return df, task_id_with_errors




def get_computation_cost(all_tasks, model_configs, results_dir='../results/', component_contributions = False, layerwise_probing = False, embedding_distances = False):
    task_id_with_errors = []
    results = []
    for task_id, task_info in all_tasks.items():
        repeats = task_info["repeats"]
        folds = task_info["folds"]
        for repeat in range(repeats):
            for fold in range(folds):
                for model in model_configs.keys():
                    for config in model_configs[model]:
                        try:
                            with open(results_dir + f'{task_id}/{repeat}_{fold}/{model}_{config}.pkl', 'rb') as f:
                                res = cpu_unpickler(f)
                                if res == {}:
                                    print(f"Empty result for task {task_id}, model {model}, config {config}")
                                    continue
                                if 'profile' in res:
                                    info = {"dataset": task_id, "repeat":repeat, "fold" : fold , "model": model , "base_config": config.split("_")[0],"config": config}
                                    info['cpu_s']= res['profile']['cpu_s']
                                    info['cpu_mem']= res['profile']['cpu_mem']
                                    if "gpu_s" in res['profile']:
                                        info["gpu_s"]= res['profile']['gpu_s']
                                        info["gpu_mem"]= res['profile']['gpu_mem']
                                    results.append(info)

                        except FileNotFoundError:
                            print(f"File not found for task {task_id}, model {model}, config {config}", results_dir + f'{task_id}/{repeat}_{fold}/{model}_{config}.pkl')
                            task_id_with_errors.append(task_id)

    df = pd.DataFrame(results)
    task_id_with_errors = list(set(task_id_with_errors))
    return df, task_id_with_errors


def get_display_model_names():
    display_model_names = {"tabpfn_v1": "TabPFN(v1)"}
    display_model_names["tabicl"] = "TabICL"
    display_model_names["tabpfn_v2"] = "TabPFN(v2)"
    display_model_names["tabpfn_v2_5"] = "TabPFN(2.5)"
    display_model_names["real_tabpfn_v2"] = "RealTabPFN(v2)"
    display_model_names["real_tabpfn_v2_5"] = "RealTabPFN(v2.5)"
    display_model_names["limix_2m"] = "LIMIX-2M"
    display_model_names["limix_16m"] = "LIMIX-16M"
    display_model_names["mitra"] = "Mitra"
    display_model_names["tabforest"] = "TabForest"
    display_model_names["tabforestpfn"] = "TabForestPFN"
    display_model_names["tabpfn_mix"] = "TabPFN-Mix"
    display_model_names["tabpfn_v1_retrained"] = "TabPFN(v1)-Retrained"
    display_model_names["tabpfn_wide_1k5"] = "TabPFN-Wide-1k5"
    display_model_names["tabpfn_wide_5k"] = "TabPFN-Wide-5k"
    display_model_names["tabpfn_wide_8k"] = "TabPFN-Wide-8k"
    display_model_names["nanotabpfn"] = "NanoTabPFN"
    display_model_names["looped_nanotabpfn"] = "Looped NanoTabPFN"
    display_model_names["nanotabpfn_retrained"] = "NanoTabPFN-Retrained"
    display_model_names["onelayer_nanotabpfn"] = "One Layer NanoTabPFN"

    return display_model_names