import os


def make_result_dict(search_type, seed, scoring, features, samples_percent, em, gslr):
    result_dict = {"search_type": search_type, "CV": 5, "scoring": scoring, "seed": seed, "best_score": gslr.best_score,
                   "features": features, "samples_percent": samples_percent, "accuracy": em.metrics["accuracy"],
                   "micro_f1": em.metrics["micro_f1"], "macro_f1": em.metrics["macro_f1"],
                   "weighted_f1": em.metrics["weighted_f1"], "micro_precision": em.metrics["micro_precision"],
                   "macro_precision": em.metrics["macro_precision"],
                   "weighted_precision": em.metrics["weighted_precision"], "micro_recall": em.metrics["micro_recall"],
                   "macro_recall": em.metrics["macro_recall"], "weighted_recall": em.metrics["weighted_recall"]}

    # print(result_dict)

    return result_dict


def make_file_name(search_type, class_name, seed, features, samples_percent, number):
    return f"{search_type}_{class_name}_{seed}_{features}_{samples_percent}_{number}.txt"


def make_img_name(search_type, class_name, seed, features, samples_percent, number):
    return f"{search_type}_{class_name}_{seed}_{features}_{samples_percent}_{number}.png"


def make_model_name(search_type, class_name, seed, features, samples_percent, number):
    return f"{search_type}_{class_name}_{seed}_{features}_{samples_percent}_{number}.plk"


def make_file_path(path, file_name):
    return os.path.join(path, file_name)
