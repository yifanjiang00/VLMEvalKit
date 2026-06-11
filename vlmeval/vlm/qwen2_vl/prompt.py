from __future__ import annotations


class Qwen2VLPromptMixin:
    """
    Mixin class for Qwen2VLChat to build custom prompt for different datasets.

    Requires the following methods to be implemented in the subclass:
        - dump_image(line, dataset: str) -> str | list[str]

    Implements the following methods:
        - use_custom_prompt(dataset: str) -> bool
        - build_prompt(line, dataset: str) -> list[dict[str, str]]
    """

    def __init__(self, *args, use_custom_prompt: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._use_custom_prompt = use_custom_prompt

    def set_dump_image(self, dump_image_func):
        self.dump_image_func = dump_image_func

    def dump_image(self, line, dataset):
        return self.dump_image_func(line)

    def use_custom_prompt(self, dataset: str) -> bool:
        from vlmeval.dataset import DATASET_TYPE
        dataset_type = DATASET_TYPE(dataset, default=None)

        if self._use_raw_prompt(dataset):
            return True
        if not self._use_custom_prompt:
            return False
        if dataset in {'MMMU_DEV_VAL', 'MMMU_TEST'}:
            return True
        if dataset_type == 'MCQ':
            if dataset is not None and 'LEGO' in dataset:
                return False
            return True
        if dataset_type == 'Y/N' and dataset in {'HallusionBench', 'POPE'}:  # MME has it's own prompt
            return True
        if dataset_type == 'VQA' and dataset not in {'MMVet', 'ChartQAPro', 'ChartQAPro_CoT', 'ChartQAPro_PoT', 'ChartMuseum'}:  # noqa: E501
            return True
        return False

    def build_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        from vlmeval.dataset import DATASET_TYPE

        if dataset in {'MMMU_DEV_VAL', 'MMMU_TEST'}:
            return self._build_mmmu_prompt(line, dataset)
        dataset_type = DATASET_TYPE(dataset, default=None)
        if self._use_raw_prompt(dataset):
            if dataset_type == 'MCQ':
                return self._build_raw_mcq_prompt(line, dataset)
            if dataset_type == 'VQA':
                if self._is_chartqapro_dataset(dataset):
                    return self._build_chartqapro_sot_prompt(line, dataset)
                return self._build_raw_vqa_prompt(line, dataset)
        if dataset_type == 'MCQ':
            return self._build_mcq_prompt(line, dataset)
        if dataset_type == 'Y/N':
            return self._build_yorn_prompt(line, dataset)
        if dataset_type == 'VQA':
            return self._build_vqa_prompt(line, dataset)
        raise ValueError(f'Unsupported dataset: {dataset}')

    def _use_raw_prompt(self, dataset: str) -> bool:
        return (
            dataset in getattr(self, 'raw_prompt_datasets', set())
            or self._use_docvqa_raw_prompt(dataset)
            or self._use_chartqapro_raw_prompt(dataset)
        )

    def _use_docvqa_raw_prompt(self, dataset: str) -> bool:
        return (
            dataset in {'DocVQA_VAL', 'DocVQA_TEST'}
            and (getattr(self, 'docvqa_raw_prompt', False) or getattr(self, 'sot_crop_tool', False))
        )

    def _use_chartqapro_raw_prompt(self, dataset: str) -> bool:
        return (
            self._is_chartqapro_dataset(dataset)
            and (getattr(self, 'chartqapro_raw_prompt', False) or getattr(self, 'sot_crop_tool', False))
        )

    def _is_chartqapro_dataset(self, dataset: str) -> bool:
        return dataset in {'ChartQAPro', 'ChartQAPro_CoT', 'ChartQAPro_PoT'}

    def _build_mmmu_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """change the prompt for MMMU dataset: keep all images at beginning."""

        import string

        import pandas as pd

        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        options = {cand: line[cand] for cand in string.ascii_uppercase if cand in line and not pd.isna(line[cand])}
        options_prompt = 'Options:\n'
        for key, item in options.items():
            options_prompt += f'{key}. {item}\n'
        hint = line['hint'] if ('hint' in line and not pd.isna(line['hint'])) else None
        prompt = ''
        if hint is not None:
            prompt += f'Hint: {hint}\n'
        prompt += f'Question: {question}\n'
        if len(options):
            prompt += options_prompt
            prompt += 'Please select the correct answer from the options above. \n'
        prompt = prompt.rstrip()
        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def _build_mcq_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """change the prompt for MCQ dataset: use chinese prompt if the question contains chinese characters."""
        MCQ_CN_PROMPT = '请直接回答选项字母。'
        MCQ_EN_PROMPT = 'Please select the correct answer from the options above.'

        msgs = self._build_raw_mcq_prompt(line, dataset)
        assert msgs[-1]['type'] == 'text'
        prompt = msgs[-1]['value']

        def cn_string(s):
            import re

            if re.search('[\u4e00-\u9fff]', s):
                return True
            return False

        if 'Options:\n' in prompt:
            msgs[-1]['value'] += MCQ_CN_PROMPT if cn_string(prompt) else MCQ_EN_PROMPT
        return msgs

    def _build_raw_mcq_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """Use only sample-provided MCQ content, preserving hint/options without answer-format instructions."""
        import string

        import pandas as pd

        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        options = {cand: line[cand] for cand in string.ascii_uppercase if cand in line and not pd.isna(line[cand])}
        options_prompt = 'Options:\n'
        for key, item in options.items():
            options_prompt += f'{key}. {item}\n'
        hint = line['hint'] if ('hint' in line and not pd.isna(line['hint'])) else None
        prompt = ''
        if hint is not None:
            prompt += f'Hint: {hint}\n'
        prompt += f'Question: {question}\n'
        if len(options):
            prompt += options_prompt
        prompt = prompt.rstrip()
        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def _build_yorn_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """change the prompt for YORN dataset:"""
        YORN_PROMPT = ' Please answer yes or no.'

        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=question))
        assert msgs[-1]['type'] == 'text'
        msgs[-1]['value'] += YORN_PROMPT
        return msgs

    def _build_vqa_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """change the prompt for VQA dataset:"""
        VQA_PROMPT = '\nPlease try to answer the question with short words or phrases if possible.'

        msgs = self._build_raw_vqa_prompt(line, dataset)
        assert msgs[-1]['type'] == 'text'
        msgs[-1]['value'] += VQA_PROMPT
        return msgs

    def _build_raw_vqa_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """Use the raw VQA question; the model's system prompt controls answer format."""
        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=question))
        return msgs

    def _build_chartqapro_sot_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """Use the raw ChartQAPro question; the model's system prompt controls answer format."""
        import ast

        tgt_path = self.dump_image(line, dataset)
        question = ast.literal_eval(line['question'])
        paragraph = line.get('paragraph', '')
        if paragraph != paragraph:
            paragraph = ''
        assert isinstance(question, list) and len(question) >= 1

        prompt = str(question[-1])

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        if paragraph:
            msgs.append(dict(type='text', value=paragraph))
        msgs.append(dict(type='text', value=prompt))
        return msgs
