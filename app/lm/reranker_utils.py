import types
import numpy as np
import torch
from tqdm import tqdm, trange
from FlagEmbedding import FlagReranker
from app.conf.reranker_config import reranker_config

_reranker_model = None


def _sigmoid(x):
    return float(1 / (1 + np.exp(-x)))


def _patched_compute_score_single_gpu(
        self,
        sentence_pairs,
        batch_size=None,
        query_max_length=None,
        max_length=None,
        normalize=None,
        device=None,
        **kwargs
):
    """Monkey-patch: 替换已移除的 prepare_for_model 调用，手动构建 tokenizer 输入"""
    if batch_size is None:
        batch_size = self.batch_size
    if max_length is None:
        max_length = self.max_length
    if query_max_length is None:
        if self.query_max_length is not None:
            query_max_length = self.query_max_length
        else:
            query_max_length = max_length * 3 // 4
    if normalize is None:
        normalize = self.normalize
    if device is None:
        device = self.target_devices[0]
    if device == "cpu":
        self.use_fp16 = False
    if self.use_fp16:
        self.model.half()
    self.model.to(device)
    self.model.eval()

    assert isinstance(sentence_pairs, list)
    if isinstance(sentence_pairs[0], str):
        sentence_pairs = [sentence_pairs]

    # tokenize without padding to get the correct length
    all_inputs = []
    for start_index in trange(0, len(sentence_pairs), batch_size, desc="pre tokenize",
                              disable=len(sentence_pairs) < batch_size):
        sentences_batch = sentence_pairs[start_index:start_index + batch_size]
        queries = [s[0] for s in sentences_batch]
        passages = [s[1] for s in sentences_batch]
        queries_inputs_batch = self.tokenizer(
            queries,
            return_tensors=None,
            add_special_tokens=False,
            max_length=query_max_length,
            truncation=True,
            **kwargs
        )['input_ids']
        passages_inputs_batch = self.tokenizer(
            passages,
            return_tensors=None,
            add_special_tokens=False,
            max_length=max_length,
            truncation=True,
            **kwargs
        )['input_ids']

        cls_token_id = self.tokenizer.cls_token_id or self.tokenizer.bos_token_id or 0
        sep_token_id = self.tokenizer.sep_token_id or self.tokenizer.eos_token_id or 2

        for q_inp, d_inp in zip(queries_inputs_batch, passages_inputs_batch):
            # [修复] 手动构建输入： [CLS] + query_ids + [SEP] + passage_ids + [SEP]
            input_ids = [cls_token_id] + q_inp + [sep_token_id] + d_inp + [sep_token_id]

            # truncation='only_second' 策略：仅截断 passage 部分
            if len(input_ids) > max_length:
                head_len = len(q_inp) + 2  # CLS + q_ids + SEP
                if head_len < max_length:
                    tail_len = max_length - head_len - 1  # -1 给结尾 SEP
                    if tail_len > 0:
                        input_ids = [cls_token_id] + q_inp + [sep_token_id] + d_inp[:tail_len] + [sep_token_id]
                    else:
                        input_ids = [cls_token_id] + q_inp + [sep_token_id]
                else:
                    input_ids = input_ids[:max_length]

            attention_mask = [1] * len(input_ids)
            all_inputs.append({'input_ids': input_ids, 'attention_mask': attention_mask})

    # sort by length for less padding
    length_sorted_idx = np.argsort([-len(x['input_ids']) for x in all_inputs])
    all_inputs_sorted = [all_inputs[i] for i in length_sorted_idx]

    # adjust batch size
    flag = False
    while flag is False:
        try:
            test_inputs_batch = self.tokenizer.pad(
                all_inputs_sorted[:min(len(all_inputs_sorted), batch_size)],
                padding=True,
                return_tensors='pt',
                **kwargs
            ).to(device)
            scores = self.model(**test_inputs_batch, return_dict=True).logits.view(-1, ).float()
            flag = True
        except RuntimeError:
            batch_size = batch_size * 3 // 4
        except torch.cuda.OutOfMemoryError:
            batch_size = batch_size * 3 // 4

    all_scores = []
    for start_index in tqdm(range(0, len(all_inputs_sorted), batch_size), desc="Compute Scores",
                            disable=len(all_inputs_sorted) < batch_size):
        sentences_batch = all_inputs_sorted[start_index:start_index + batch_size]
        inputs = self.tokenizer.pad(
            sentences_batch,
            padding=True,
            return_tensors='pt',
            **kwargs
        ).to(device)
        scores = self.model(**inputs, return_dict=True).logits.view(-1, ).float()
        all_scores.extend(scores.detach().cpu().numpy().tolist())

    all_scores = [all_scores[idx] for idx in np.argsort(length_sorted_idx)]
    if normalize:
        all_scores = [_sigmoid(score) for score in all_scores]
    return all_scores


def get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = FlagReranker(
            model_name_or_path=reranker_config.bge_reranker_large,
            device=reranker_config.bge_reranker_device,
            use_fp16=reranker_config.bge_reranker_fp16
        )
        # Monkey-patch: 替换 compute_score_single_gpu 以兼容 transformers 5.x
        _reranker_model.compute_score_single_gpu = types.MethodType(
            _patched_compute_score_single_gpu, _reranker_model
        )
    return _reranker_model
