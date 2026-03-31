# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import itertools
import logging
import os
from typing import Tuple

import torch
from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_policy_loss_vanilla,
    kl_penalty,
)
from verl.utils.debug import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
    ):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get(
                "use_torch_compile", True
            )  #  use torch compile by default
            else verl_F.entropy_from_logits
        )

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0
                )

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(
                    0, 1
                )  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(
                            rearrange(position_ids, "c b s ... -> (b s) c ..."), indices
                        )
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."),
                        indices,
                    ).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(
                    input_ids_rmpad, shifts=-1, dims=1
                )  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    input_ids_rmpad, position_ids_rmpad, pad_size = (
                        ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        None,
                        self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(
                    0
                )  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                )  # prevent model thinks we are generating
                logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)

                logits_rmpad.div_(temperature)

                # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                inplace_backward = True
                if calculate_entropy:
                    inplace_backward = False
                log_probs = logprobs_from_logits(
                    logits=logits_rmpad,
                    labels=input_ids_rmpad_rolled,
                    inplace_backward=inplace_backward,
                )

                # compute entropy
                if calculate_entropy:
                    entropy_rmpad = self.compute_entropy_from_logits(
                        logits_rmpad
                    )  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[
                        :, -response_length - 1 : -1
                    ]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[
                    :, -response_length - 1 : -1
                ]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                )  # prevent model thinks we are generating
                logits = output.logits
                logits.div_(temperature)
                logits = logits[
                    :, -response_length - 1 : -1, :
                ]  # (bsz, response_length, vocab_size)
                log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                if calculate_entropy:
                    entropy = verl_F.entropy_from_logits(
                        logits
                    )  # (bsz, response_length)

            return entropy, log_probs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_probs_with_mask(self, data: DataProto) -> DataProto:
        """
        Single-pass logprob computation using a 4D custom attention mask.

        The input sequence packs the full conversation followed by N+1 GT branches.
        The 4D float attention_mask encodes which tokens each GT branch can attend to --
        each branch sees only its turn's conversation prefix plus causal attention within
        itself. This computes the same result as N+1 separate forward passes in one call.

        data.batch:
            input_ids:       (B, total_len)
            position_ids:    (B, total_len)

        data.meta_info:
            gt_branch_starts:    List[int]   absolute start positions of each GT branch
            gt_len:              int         length of each GT branch
            snap_steps:          List[int]   step index for each GT branch
            conv_lens:           (B,) CPU LongTensor  number of valid conv tokens per sample
            max_conv_len:        int          padded conv block length
            prefix_lens_by_step: dict[int -> (B,) CPU LongTensor]  conv prefix length per branch
            active_by_step:      dict[int -> (B,) CPU BoolTensor]  active samples per branch
            elicit_mask:         Tensor (B, gt_len)
            temperature:         float
            pad_id:              int
            micro_batch_size:    int

        Returns DataProto with batch key "branch_log_probs": (B, n_branches, gt_len)
        """
        import time
        self.actor_module.eval()

        temperature      = data.meta_info["temperature"]
        gt_branch_starts = data.meta_info["gt_branch_starts"]
        gt_len           = data.meta_info["gt_len"]
        pad_id           = data.meta_info.get("pad_id", 0)
        micro_batch_size = data.meta_info.get("micro_batch_size", 16)
        n_branches       = len(gt_branch_starts)

        select_keys = ["input_ids", "position_ids"]
        full_batch  = data.select(batch_keys=select_keys).batch
        elicit_mask = data.meta_info["elicit_mask"]   # (B, gt_len)

        B         = full_batch["input_ids"].shape[0]
        total_len = full_batch["input_ids"].shape[1]
        all_branch_lp = torch.zeros(B, n_branches, gt_len)

        conv_lens           = data.meta_info["conv_lens"]           # (B,) CPU LongTensor
        max_conv_len        = data.meta_info["max_conv_len"]        # int
        prefix_lens_by_step = data.meta_info["prefix_lens_by_step"] # dict[int -> (B,) CPU LongTensor]
        active_by_step      = data.meta_info["active_by_step"]      # dict[int -> (B,) CPU BoolTensor]
        snap_steps          = data.meta_info["snap_steps"]          # List[int], len == n_branches

        assert len(conv_lens) == B, \
            f"conv_lens length {len(conv_lens)} != batch size {B}"
        assert len(gt_branch_starts) == len(snap_steps), \
            f"gt_branch_starts and snap_steps must have equal length"

        t0 = time.time()
        n_fwd = 0

        for mb_start in range(0, B, micro_batch_size):
            mb_end  = min(mb_start + micro_batch_size, B)
            mb_ids  = full_batch["input_ids"][mb_start:mb_end].to(torch.cuda.current_device())
            mb_pos  = full_batch["position_ids"][mb_start:mb_end].to(torch.cuda.current_device())
            device = mb_ids.device
            NEG_INF = float('-inf')
            mb      = mb_end - mb_start
            mb_mask = torch.full((mb, 1, total_len, total_len), NEG_INF,
                                  dtype=torch.float32, device=device)

            mb_conv_lens = conv_lens[mb_start:mb_end].to(device)      # (mb,)

            # Conv x Conv: causal, restricted to valid conv tokens
            q_idx = torch.arange(max_conv_len, device=device)
            k_idx = torch.arange(max_conv_len, device=device)
            causal = k_idx.view(1, -1) <= q_idx.view(-1, 1)           # (mCL, mCL)
            vq = q_idx.unsqueeze(0) < mb_conv_lens.unsqueeze(1)       # (mb, mCL)
            vk = k_idx.unsqueeze(0) < mb_conv_lens.unsqueeze(1)       # (mb, mCL)
            conv_attend = causal.unsqueeze(0) & vq.unsqueeze(2) & vk.unsqueeze(1)
            mb_mask[:, 0, :max_conv_len, :max_conv_len] = torch.where(
                conv_attend,
                torch.zeros(1, device=device),
                torch.full((1,), NEG_INF, device=device))

            # GT branch blocks
            k_conv = torch.arange(max_conv_len, device=device)
            local_q = torch.arange(gt_len, device=device)
            local_k = torch.arange(gt_len, device=device)
            gt_self_causal = local_k.view(1, -1) <= local_q.view(-1, 1)   # (gt_len, gt_len)

            for t, (gt_start, step) in enumerate(zip(gt_branch_starts, snap_steps)):
                gt_end     = gt_start + gt_len
                mb_plens   = prefix_lens_by_step[step][mb_start:mb_end].to(device)  # (mb,)
                mb_active  = active_by_step[step][mb_start:mb_end].to(device)       # (mb,)

                # GT_t x Conv: attend to conv[0..prefix_len-1] for active samples
                k_in_prefix = k_conv.unsqueeze(0) < mb_plens.unsqueeze(1)           # (mb, mCL)
                gt_conv_ok  = k_in_prefix & mb_active.unsqueeze(1)                  # (mb, mCL)
                mb_mask[:, 0, gt_start:gt_end, :max_conv_len] = torch.where(
                    gt_conv_ok.unsqueeze(1).expand(-1, gt_len, -1),
                    torch.zeros(1, device=device),
                    torch.full((1,), NEG_INF, device=device))

                # GT_t x GT_t: causal within branch, gated by active
                gt_self_ok = gt_self_causal.unsqueeze(0) & mb_active.view(-1, 1, 1)
                mb_mask[:, 0, gt_start:gt_end, gt_start:gt_end] = torch.where(
                    gt_self_ok,
                    torch.zeros(1, device=device),
                    torch.full((1,), NEG_INF, device=device))

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = self.actor_module(
                    input_ids      = mb_ids,
                    attention_mask = mb_mask,
                    position_ids   = mb_pos,
                    use_cache      = False,
                )
            del mb_mask  # free mask memory before extracting logits
            logits_bf16 = output.logits       # (mb, total_len, vocab) in bf16
            del output
            n_fwd += 1

            for t, gt_start in enumerate(gt_branch_starts):
                gt_end = gt_start + gt_len
                # Extract only the needed slice before float32 conversion to avoid
                # materializing the full (mb, total_len, vocab) float32 tensor.
                branch_logits = logits_bf16[:, gt_start - 1 : gt_end - 1, :].float()  # (mb, gt_len, vocab)
                branch_logits.div_(temperature)
                branch_tokens = mb_ids[:, gt_start:gt_end]                # (mb, gt_len)
                branch_lp = torch.log_softmax(branch_logits, dim=-1)
                branch_lp = branch_lp.gather(
                    2, branch_tokens.unsqueeze(-1).long()).squeeze(-1)    # (mb, gt_len)
                all_branch_lp[mb_start:mb_end, t] = branch_lp.cpu()
            del logits_bf16

        t_total = time.time() - t0
        print(f"[CUSTOM_MASK_LOGPROB] B={B}, n_branches={n_branches}, "
              f"total_len={total_len}, n_fwd={n_fwd}, time={t_total:.2f}s")

        return DataProto.from_dict(
            tensors  = {"branch_log_probs": all_branch_lp},
            meta_info = {"gt_branch_starts": gt_branch_starts,
                         "gt_len":           gt_len,
                         "elicit_mask":      elicit_mask},
        )

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(
                max_norm=self.config.grad_clip
            )
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor_module.parameters(), max_norm=self.config.grad_clip
            )

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(
        self, data: DataProto, calculate_entropy=False
    ) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info[
            "temperature"
        ]  # temperature must be in the data.meta_info to avoid slient error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(
                num_micro_batches
            )
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = (
                data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            )
            micro_batches, indices = rearrange_micro_batches(
                batch=batch, max_token_len=max_token_len
            )
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    micro_batch,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), (
                f"{len(indices)} vs. {log_probs.size()}"
            )
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info[
            "temperature"
        ]  # temperature must be in the data.meta_info to avoid slient error

        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if self.config.state_masking:
            select_keys.append("response_mask")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = (
                data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            )
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(
                num_mini_batches
            )
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size
                        // self.config.ppo_micro_batch_size_per_gpu
                    )
                    num_micro_batches = (
                        mini_batch.batch.batch_size[0]
                        // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = data.select(
                        select_keys, non_tensor_select_keys
                    ).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = (
                        self.config.ppo_max_token_len_per_gpu
                        * self.ulysses_sequence_parallel_size
                    )
                    micro_batches, _ = rearrange_micro_batches(
                        batch=mini_batch, max_token_len=max_token_len
                    )
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size
                        // self.config.ppo_micro_batch_size_per_gpu
                    )
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(
                        self.config.ppo_micro_batch_size_per_gpu
                    )

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {
                            **data.batch.to(torch.cuda.current_device()),
                            **data.non_tensor_batch,
                        }
                    else:
                        data = data.to(
                            torch.cuda.current_device()
                        )  # actor device is cpu when using offload
                    response_mask = data["response_mask"]
                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(
                        micro_batch=data,
                        temperature=temperature,
                        calculate_entropy=calculate_entropy,
                    )

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = (
                        compute_policy_loss_vanilla(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            loss_agg_mode=loss_agg_mode,
                            config=self.config,
                        )
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(
                            loss_mat=entropy,
                            loss_mask=response_mask,
                            loss_agg_mode=loss_agg_mode,
                        )

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob,
                            ref_logprob=ref_log_prob,
                            kl_penalty=self.config.kl_loss_type,
                        )
                        kl_loss = agg_loss(
                            loss_mat=kld,
                            loss_mask=response_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                        )

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (
                            len(data) / self.config.ppo_mini_batch_size
                        )
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                data = {"actor/grad_norm": grad_norm.detach().item()}
            append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        return metrics
