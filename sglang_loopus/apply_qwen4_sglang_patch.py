"""Idempotent installer for SGLang native Qwen4-Exp LoopUS runtime (v1 shared & v3 decoupled), MTP fix & </think> parser fix.

Supports BOTH:
  - Official upstream SGLang (e.g. `4852556f65`+): applies `qwen4_exp_loopus.patch` cleanly to install
    virtual loop-layer config/scheduling (`configs/qwen4_exp.py`, `models/qwen4_exp.py`), decoupled
    `Qwen4LoopUSRuntime` hooks, native MTP NEXTN draft-model compatibility (`configs/model_config.py`),
    and Qwen4 `</think>` special-token preservation (`serving_chat.py`).
  - Pre-looped SGLang forks that already include `_forward_loop_schedule`: applies surgical in-place
    patches to `qwen4_exp.py`, `model_config.py` (MTP draft fix), and `serving_chat.py`.

All runtime hooks activate ONLY when `SGLANG_QWEN4_LOOPUS_CKPT` is set (zero overhead otherwise).
"""
import argparse
import os
import shutil
import subprocess
import sys


def patch_model_config_mtp(path: str) -> None:
    if not os.path.isfile(path):
        print(f"  -> Warning: {path} not found, skipping MTP draft loop_config fix.")
        return
    src = open(path, "r", encoding="utf-8").read()
    if "text_config.loop_config = None" in src:
        print("  -> model_config.py already has MTP draft loop_config reset. Skipping.")
        return

    anchor = (
        '            text_config.num_hidden_layers = 1\n'
        '            text_config.layer_types = ["full_attention"]\n'
        '            text_config.full_attention_interval = 1\n'
    )
    replacement = (
        anchor
        + "            text_config.loop_config = None\n"
        + "            text_config.loop_virtual_layer_sources = []\n"
        + "            text_config.loop_real_num_hidden_layers = 1\n"
    )
    if anchor in src:
        src = src.replace(anchor, replacement, 1)
        open(path, "w", encoding="utf-8").write(src)
        print("  -> Patched model_config.py cleanly for Qwen4-Exp MTP NEXTN draft compatibility!")
    else:
        print("  -> Warning: MTP draft anchor not found in model_config.py; skip if not using NEXTN MTP.")


def patch_qwen4_exp(path: str) -> None:
    src = open(path, "r", encoding="utf-8").read()
    already_base = "install_qwen4_loopus_from_env" in src
    already_v3 = "install_decoupled_loop_weights" in src
    if already_base and already_v3:
        print("  -> qwen4_exp.py already has v3 decoupled LoopUS patch. Skipping.")
        return

    if not already_base:
        # 1. Attribute + loader method on Qwen4ExpModel
        anchor_init = (
            "        self.hyper_connection_mixer = (\n"
            "            GatedResidual(hc_config, use_combine=False)\n"
            "            if self.pp_group.is_last_rank\n"
            "            else PPMissingLayer()\n"
            "        )\n"
        )
        add_init = anchor_init + '''        self._qwen4_loopus = None

    def install_qwen4_loopus_from_env(self) -> None:
        from sglang.srt.models.qwen4_exp_loopus import (
            Qwen4LoopUSRuntime,
            get_qwen4_loopus_ckpt,
        )

        ckpt_path = get_qwen4_loopus_ckpt()
        if ckpt_path is None:
            return
        device = next(self.parameters()).device
        rt = Qwen4LoopUSRuntime(
            ckpt_path=ckpt_path,
            hidden_size=self.hidden_size,
            hc_count=self.hc_count,
            device=device,
        )
        if rt.share_lora_k1:
            rt.merge_core_lora_into_bf16_layers(self.layers)
        self._qwen4_loopus = rt
'''
        assert anchor_init in src, "Anchor 1 (hyper_connection_mixer) not found in qwen4_exp.py"
        src = src.replace(anchor_init, add_init, 1)

        # 2. Decoupled virtual loop weights inside materialize_loop_layers()
        anchor_mat = '        logger.info("Qwen4-Exp loop: materialized virtual layers")\n'
        add_mat = anchor_mat + '''        if self._qwen4_loopus is not None and not self._qwen4_loopus.share_lora_k1:
            self._qwen4_loopus.install_decoupled_loop_weights(
                self.layers,
                self.config.loop_real_num_hidden_layers,
                self.config.loop_virtual_layer_sources,
            )
'''
        assert anchor_mat in src, "Anchor 2 (materialize_loop_layers) not found in qwen4_exp.py"
        src = src.replace(anchor_mat, add_mat, 1)

        # 3. Step-0 embedding injection in _forward_plain_real_layers (only when share_lora_k1=True)
        anchor_plain = (
            "        normalized_input = None\n"
            "        for i in range(self.start_layer, real_end):\n"
            "            layer = self.layers[i]\n"
        )
        add_plain = (
            "        normalized_input = None\n"
            "        loopus = self._qwen4_loopus\n"
            "        for i in range(self.start_layer, real_end):\n"
            "            layer = self.layers[i]\n"
            "            if loopus is not None and loopus.share_lora_k1 and i == loopus.loop_start:\n"
            "                h_cur = hidden_states\n"
            "                if h_cur.shape[-1] != self.hc_count * self.hidden_size:\n"
            "                    h_cur = layer._widen_streams(h_cur)\n"
            "                h_in = h_cur + loopus.step_embed.weight[0].to(h_cur.dtype)\n"
            "                hidden_states = residual_batch.set_written(h_in, forward_batch)\n"
            "                normalized_input = None\n"
        )
        assert anchor_plain in src, "Anchor 3 (_forward_plain_real_layers) not found in qwen4_exp.py"
        src = src.replace(anchor_plain, add_plain, 1)

        # 4. SelectiveGate recurrent passes in _forward_loop_schedule (for K>=2 serving)
        anchor_loop = (
            "            assert isinstance(hidden_states, torch.Tensor)\n"
            "            # Layer 0 widens [T, H] -> [T, 4*H] on its first pass; ensure x matches.\n"
            "            first_layer = self.layers[unit.passes[0][0]]\n"
        )
        add_loop = anchor_loop + '''            if self._qwen4_loopus is not None:
                rt = self._qwen4_loopus
                h0 = (
                    first_layer._widen_streams(hidden_states)
                    if hidden_states.shape[-1] != self.hc_count * self.hidden_size
                    else hidden_states
                )
                h_prev = None
                for p, ids in enumerate(unit.passes):
                    if p == 0:
                        h_in = (
                            h0 + rt.step_embed.weight[0].to(h0.dtype)
                            if rt.share_lora_k1
                            else h0
                        )
                    else:
                        g_in = rt.in_gate(h0, h_prev)
                        h_in = (
                            h0
                            + g_in * (h_prev - h0)
                            + rt.step_embed.weight[p].to(h0.dtype)
                        )
                    hidden_states = residual_batch.set_written(h_in, forward_batch)
                    normalized_input = None
                    for j, idx in enumerate(ids):
                        next_norm = (
                            self.layers[ids[j + 1]].attn_hyper_connection.hc_norm
                            if j + 1 < len(ids)
                            else None
                        )
                        hidden_states, normalized_input = self._loop_run_layer(
                            idx, hidden_states, normalized_input, next_norm, ctx
                        )
                    u_k = hidden_states
                    if p == 0:
                        h_prev = u_k
                    else:
                        g_out = rt.out_gate(h_prev, u_k)
                        h_prev = h_prev + g_out * (u_k - h_prev)
                hidden_states = residual_batch.set_written(h_prev, forward_batch)
                normalized_input = None
                continue
'''
        assert anchor_loop in src, "Anchor 4 (_forward_loop_schedule) not found in qwen4_exp.py"
        src = src.replace(anchor_loop, add_loop, 1)

        # 5. Call install_qwen4_loopus_from_env() right before finalize_fused_in_proj()
        anchor_load = (
            "        for module in self.modules():\n"
            "            if isinstance(module, Qwen3_5GatedDeltaNet):\n"
            "                module.finalize_fused_in_proj()\n"
        )
        add_load = "        self.model.install_qwen4_loopus_from_env()\n\n" + anchor_load
        assert anchor_load in src, "Anchor 5 (finalize_fused_in_proj) not found in qwen4_exp.py"
        src = src.replace(anchor_load, add_load, 1)
    else:
        # Upgrade existing v1 LoopUS patch in-place to v3 decoupled support
        src = src.replace(
            "        rt.merge_core_lora_into_bf16_layers(self.layers)\n",
            "        if rt.share_lora_k1:\n            rt.merge_core_lora_into_bf16_layers(self.layers)\n",
            1,
        )
        src = src.replace(
            '        logger.info("Qwen4-Exp loop: materialized virtual layers")\n',
            '        logger.info("Qwen4-Exp loop: materialized virtual layers")\n'
            "        if self._qwen4_loopus is not None and not self._qwen4_loopus.share_lora_k1:\n"
            "            self._qwen4_loopus.install_decoupled_loop_weights(\n"
            "                self.layers,\n"
            "                self.config.loop_real_num_hidden_layers,\n"
            "                self.config.loop_virtual_layer_sources,\n"
            "            )\n",
            1,
        )
        src = src.replace(
            "            if loopus is not None and i == loopus.loop_start:\n",
            "            if loopus is not None and loopus.share_lora_k1 and i == loopus.loop_start:\n",
            1,
        )
        src = src.replace(
            "                    if p == 0:\n                        h_in = h0 + rt.step_embed.weight[0].to(h0.dtype)\n",
            "                    if p == 0:\n"
            "                        h_in = (\n"
            "                            h0 + rt.step_embed.weight[0].to(h0.dtype)\n"
            "                            if rt.share_lora_k1\n"
            "                            else h0\n"
            "                        )\n",
            1,
        )

    open(path, "w", encoding="utf-8").write(src)
    print("  -> Patched qwen4_exp.py cleanly (v1 shared + v3 decoupled LoopUS supported)!")


def patch_serving_chat(path: str) -> None:
    if not os.path.isfile(path):
        print(f"  -> Warning: {path} not found, skipping reasoning special-token patch.")
        return
    src = open(path, "r", encoding="utf-8").read()
    if '"</think>" in getattr(self.tokenizer_manager.tokenizer' in src:
        print("  -> serving_chat.py already patched for Qwen4 </think> special token. Skipping.")
        return

    anchor = (
        '        elif self.reasoning_parser == "gigachat4" and request.separate_reasoning:\n'
        "            request.skip_special_tokens = False\n"
    )
    replacement = (
        anchor
        + "        elif (\n"
        + '            self.reasoning_parser in ("qwen3", "qwen3-thinking")\n'
        + '            and "</think>" in getattr(self.tokenizer_manager.tokenizer, "all_special_tokens", ())\n'
        + "        ):\n"
        + "            request.skip_special_tokens = False\n"
    )
    if anchor in src:
        src = src.replace(anchor, replacement, 1)
        open(path, "w", encoding="utf-8").write(src)
        print("  -> Patched serving_chat.py cleanly for Qwen4 </think> special token!")
    else:
        print("  -> Warning: anchor not found in serving_chat.py; pass skip_special_tokens=False manually if needed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang_dir", type=str, required=True)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(args.sglang_dir, "python", "sglang", "srt", "models")
    qwen4_py = os.path.join(models_dir, "qwen4_exp.py")
    model_cfg_py = os.path.join(args.sglang_dir, "python", "sglang", "srt", "configs", "model_config.py")
    serving_chat_py = os.path.join(args.sglang_dir, "python", "sglang", "srt", "entrypoints", "openai", "serving_chat.py")

    if not os.path.isfile(qwen4_py):
        print(f"  -> {qwen4_py} not found (this SGLang checkout may not include Qwen4-Exp yet). Skipping Qwen4 patch.")
        sys.exit(0)

    dst_rt = os.path.join(models_dir, "qwen4_exp_loopus.py")
    shutil.copy2(os.path.join(here, "qwen4_exp_loopus.py"), dst_rt)
    print(f"  -> Installed {dst_rt}")

    src_q4 = open(qwen4_py, "r", encoding="utf-8").read()
    full_patch = os.path.join(here, "qwen4_exp_loopus.patch")

    # Upstream official SGLang (no built-in `_forward_loop_schedule` yet): apply unified full patch cleanly!
    if "_forward_loop_schedule" not in src_q4 and os.path.isfile(full_patch):
        print("  -> Detected upstream SGLang without Qwen4 virtual loop scheduling; applying qwen4_exp_loopus.patch ...")
        chk = subprocess.run(
            ["git", "-C", args.sglang_dir, "apply", "--check", full_patch],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if chk.returncode != 0:
            raise RuntimeError(
                f"Failed to check {full_patch} against {args.sglang_dir}!\n"
                f"Check sglang_loopus/SGLANG_BASE_COMMIT.txt for the tested upstream commit.\n"
                f"git apply stderr:\n{chk.stderr}"
            )
        subprocess.run(["git", "-C", args.sglang_dir, "apply", full_patch], check=True)
        print("  -> Applied qwen4_exp_loopus.patch cleanly (loop_config + v1/v3 LoopUS + MTP NEXTN + </think>)!")
        return

    # Already has loop scheduling (either pre-patched or custom loop fork): ensure all 3 surgical hooks exist!
    patch_qwen4_exp(qwen4_py)
    patch_model_config_mtp(model_cfg_py)
    patch_serving_chat(serving_chat_py)


if __name__ == "__main__":
    main()
