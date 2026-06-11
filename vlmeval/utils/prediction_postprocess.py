import os.path as osp

import pandas as pd

from vlmeval.smp import dump, load
from vlmeval.utils.answer_extraction import extract_special_prompt_answer


SPECIAL_FINAL_ANSWER_MODELS = {
    'Qwen2.5-VL-3B-Instruct_sft_vgr',
    "Qwen2.5-VL-3B-Instruct_sft_vgr_withimage"
}


def should_extract_final_answer(model_name) -> bool:
    return str(model_name) in SPECIAL_FINAL_ANSWER_MODELS


def extract_prediction_for_model(prediction, model_name):
    if should_extract_final_answer(model_name):
        return extract_special_prompt_answer(prediction)
    return prediction


def postprocess_prediction_frame(data, model_name):
    if not should_extract_final_answer(model_name) or 'prediction' not in data:
        return data, False

    raw_predictions = [str(x) for x in data['prediction']]
    predictions = [extract_special_prompt_answer(x) for x in raw_predictions]
    changed = predictions != raw_predictions

    if changed:
        data = data.copy()
        if 'raw_prediction' not in data:
            data['raw_prediction'] = raw_predictions
        data['prediction'] = predictions

    return data, changed


def postprocess_prediction_file(result_file, model_name, logger=None):
    if not should_extract_final_answer(model_name) or not osp.exists(result_file):
        return False

    data = load(result_file)
    if not isinstance(data, pd.DataFrame):
        return False

    data, changed = postprocess_prediction_frame(data, model_name)
    if changed:
        dump(data, result_file)
        if logger is not None:
            logger.info(f'Postprocessed Final answer predictions for {model_name}: {result_file}')

    return changed
