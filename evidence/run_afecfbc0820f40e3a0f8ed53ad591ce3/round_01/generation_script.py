 
import os
# Fresh interpreter, so this lands before torch ever initialises CUDA.
# Kaggle T4 x2 exposes 2 devices; HF sets n_gpu from device_count(), and any
# n_gpu > 1 without torchrun makes parallel_mode == NOT_DISTRIBUTED, which
# Llamole's parser.py:173 rejects outright - even for pure inference.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
 
# ---- ADDED: command-line arguments ---------------------------------------
# run_loop.generate() passes -n and --seed on every round. Without this block
# they land in sys.argv and are silently ignored, so every round regenerates
# the SAME molecule while the trend table reports "no change" as if that were
# a finding rather than a bug.
import argparse
_ap = argparse.ArgumentParser(description="LlaMole generation, HIV-1 protease pipeline")
_ap.add_argument("-n", "--n-molecules", type=int, choices=[1], default=1)
_ap.add_argument("--seed", type=int, default=1234)
ARGS = _ap.parse_args()
 
import sys, json, math, gc, traceback
import yaml, torch
 
REPO = "/kaggle/working/Llamole"
os.chdir(REPO); sys.path.insert(0, REPO)
sys.path.insert(1, "/kaggle/working")
from release_checks import require_finite_tensor
 
print("torch:", torch.__version__, "| visible GPUs:", torch.cuda.device_count())
assert torch.cuda.device_count() == 1, "GPU pin failed"
cap = torch.cuda.get_device_capability(0)
print("GPU:", torch.cuda.get_device_name(0), "cap", cap,
      "| %.1f GiB" % (torch.cuda.get_device_properties(0).total_memory/1024**3))
 
import transformers
print("transformers:", transformers.__version__)
 
from src.webui.workflow import load_model_and_tokenizer, process_input, remove_extra_spaces
 
args = yaml.safe_load(open("config/generate/qwen_material.yaml"))
args["output_dir"] = os.path.join(os.environ["HIV_ROUND_DIR"], "llamole_out")
 
if cap[0] < 8:
    # No bf16 on sm_75, and fp16 does NOT work: measured on this T4, Qwen2's residual
    # stream passes 7.35e3 by layer 14 and overflows fp16's 65504 ceiling before layer
    # 28, so logits come back non-finite and greedy decoding emits token 0 ('!').
    # bf16 is the same 2 bytes as fp16 but has fp32's 8-bit exponent, so it has the
    # range fp16 lacks at no extra memory. fp32 does not fit: it OOMs at load.
    # Setting infer_dtype (not the bf16 flag) also bypasses TrainingArguments'
    # bf16-capability check, which would reject sm_75 outright.
    # infer_dtype is consulted ONLY when compute_dtype is None (patcher.py:58-62),
    # and parser.py:297-300 sets compute_dtype from bf16/fp16 - so both must stay off.
    args["bf16"] = False
    args["pure_bf16"] = False
    args["fp16"] = False
    args["infer_dtype"] = "bfloat16"
    args["quantization_bit"] = 4
    args["quantization_method"] = "bitsandbytes"
    args["double_quantization"] = True
    print("mode: bf16 compute + 4-bit NF4 weights")
else:
    print("mode: bf16")
 
model, tokenizer, generating_args = load_model_and_tokenizer(args)
print("loaded on", model.device)
print("VRAM %.2f GiB" % (torch.cuda.memory_allocated()/1024**3), flush=True)
 
# ---- keep the molecular-design path in fp32 -------------------------------
# Only the three connectors get cast to compute_dtype (modeling_llamole.py:224-243);
# the graph modules stay as loaded. In fp16 the connector output overflows to inf
# (5-bit exponent, max 65504) and the diffusion sampler then divides inf/inf -> nan,
# tripping multinomial's device-side assert. Promote ONLY the design path: casting
# graph_predictor too costs another 2.3 GiB and OOMs a 14.6 GiB T4.
def _cast_inputs_fp32(module, inputs):
    return tuple(x.float() if torch.is_tensor(x) and x.is_floating_point() else x
                 for x in inputs)
 
def _promote_value(owner, key, v, depth=0):
    '''Promote fp16 tensors that Module.float() cannot reach.
 
    The diffusion model keeps tensors in PLAIN attributes, not registered buffers:
        self.limit_dist      = PlaceHolder(X=x_marginals, E=e_marginals, y=None)
        self.transition_model = MarginalTransition(x_marginals=..., ...)
    Those are built with `.to(self.model_dtype)` (fp16 here). Module.float() only
    converts _parameters and _buffers, so they stay fp16 and
    sample_discrete_feature_noise() does `.type_as(x_limit)` -> fp16 X, which then
    hits the now-fp32 x_embedder:
        RuntimeError: expected mat1 and mat2 to have the same dtype, Half != float
    '''
    if torch.is_tensor(v):
        if v.is_floating_point() and v.dtype != torch.float32:
            setattr(owner, key, v.float())
        return
    if depth > 3 or isinstance(v, (str, bytes, int, float, bool, type(None))):
        return
    d = getattr(v, "__dict__", None)
    if isinstance(d, dict):
        for k2, v2 in list(d.items()):
            if not k2.startswith("_"):
                _promote_value(v, k2, v2, depth + 1)
 
def promote_fp32(root):
    root.float()                                  # parameters + buffers
    for m in root.modules():                      # plain attributes on every submodule
        for k, v in list(vars(m).items()):
            if not k.startswith("_"):
                _promote_value(m, k, v)
 
# fp32 weights cost roughly 2x fp16, so make room: with DO_RETRO off, graph_predictor
# (632M) and graph_encoder (44M) are never called by do_molecular_design. Park them on
# CPU rather than deleting, so the objects stay intact if retrosynthesis is re-enabled.
for _name in ("graph_predictor", "graph_encoder"):
    _m = getattr(model, _name, None)
    if _m is not None:
        try:
            _m.to("cpu")
            if any(p.device.type != "cpu" for p in _m.parameters()) or any(b.device.type != "cpu" for b in _m.buffers()):
                raise RuntimeError("Offload incomplete")
            print(f"offloaded {_name} to CPU")
        except Exception as _e:
            raise RuntimeError(f"Could not offload {_name} to CPU") from _e
gc.collect(); torch.cuda.empty_cache()
print("VRAM after offload: %.2f GiB | free %.2f GiB"
      % (torch.cuda.memory_allocated()/1024**3, torch.cuda.mem_get_info()[0]/1024**3), flush=True)
 
gc.collect(); torch.cuda.empty_cache()
if (next(model.lm_to_graph_decoder.parameters()).dtype != torch.float32
    or next(model.graph_decoder.parameters()).dtype != torch.float32
    or getattr(model.graph_decoder, "model_dtype", None) != torch.float32):
    promote_fp32(model.lm_to_graph_decoder)
    print("lm_to_graph_decoder -> fp32 (+hook)")
    promote_fp32(model.graph_decoder)
    print("graph_decoder -> fp32 (params, buffers and plain attrs)")
 
    # THE decisive line. diffusion_model._forward re-casts every input back to
    # self.model_dtype on each call:
    #     noisy_data["X_t"].to(self.model_dtype) ... text_embedding.to(self.model_dtype)
    # model_dtype is a plain torch.dtype attribute (fp16), not a tensor, so no amount
    # of tensor promotion survives a forward pass without also flipping it. Leaving it
    # fp16 means X arrives as Half at the now-fp32 x_embedder ->
    #     RuntimeError: expected mat1 and mat2 to have the same dtype, Half != float
    # It also governs the one-hot casts at lines 152/155 and 388/389.
    if getattr(model.graph_decoder, "model_dtype", None) != torch.float32:
        model.graph_decoder.model_dtype = torch.float32
        print("graph_decoder.model_dtype -> torch.float32")
 
model.lm_to_graph_decoder.register_forward_pre_hook(_cast_inputs_fp32)
for _module in (model.lm_to_graph_decoder, model.graph_decoder):
    if any(t.is_floating_point() and t.dtype != torch.float32
           for t in list(_module.parameters()) + list(_module.buffers())):
        raise RuntimeError("Design-path FP32 promotion incomplete")
gd = model.graph_decoder
if getattr(gd, "model_dtype", None) != torch.float32:
    raise RuntimeError("Graph decoder model_dtype is not FP32")
print("  model_dtype        :", getattr(gd, "model_dtype", None))
print("  limit_dist.X dtype :", getattr(getattr(gd, "limit_dist", None), "X", None) is not None
      and gd.limit_dist.X.dtype)
print("  denoiser param     :", next(gd.denoiser.parameters()).dtype)
for nm, t in (getattr(getattr(gd, "transition_model", None), "__dict__", {}) or {}).items():
    if torch.is_tensor(t) and t.is_floating_point():
        print(f"  transition_model.{nm}: {t.dtype}")
 
gc.collect(); torch.cuda.empty_cache()
print("VRAM after fp32 promote: %.2f GiB | free %.2f GiB"
      % (torch.cuda.memory_allocated()/1024**3, torch.cuda.mem_get_info()[0]/1024**3), flush=True)
 
# ---- discriminating diagnostic -------------------------------------------
# Molecules came out chemically valid, so design_hidden (the mean of the last
# hidden states) is sound and the transformer forward pass is fine. Only the
# decoded TEXT is garbage, which points at lm_head / the adapter rather than at
# fp16 overflow - overflow would have wrecked the molecules too. Ask the bare
# language model a trivial question and see which it is.
try:
    probe = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        tokenize=False, add_generation_prompt=True)
    enc = tokenizer(probe, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.language_model.generate(**enc, max_new_tokens=24, do_sample=False)
    new = gen[0][enc["input_ids"].shape[1]:]
    print("LM SANITY:", repr(tokenizer.decode(new, skip_special_tokens=True)), flush=True)
 
    # Interleaved '!' (token 0) under greedy decoding means argmax is hitting a
    # degenerate logit vector. Check directly whether fp16 has overflowed.
    with torch.no_grad():
        o = model.language_model(**enc, output_hidden_states=True)
    require_finite_tensor(o.logits, "LM preflight logits")
    for index, hidden in enumerate(o.hidden_states):
        require_finite_tensor(hidden, f"LM preflight hidden[{index}]")
    lg = o.logits.float()
    print("logits  finite=%s  absmax=%.3g" % (torch.isfinite(o.logits).all().item(),
                                              lg[torch.isfinite(lg)].abs().max().item()))
    for idx in (0, len(o.hidden_states)//2, len(o.hidden_states)-1):
        h = o.hidden_states[idx]
        hf = h.float()
        print("  hidden[%2d] finite=%s absmax=%.3g" %
              (idx, torch.isfinite(h).all().item(),
               hf[torch.isfinite(hf)].abs().max().item()))
    print("fp16 max representable = 65504", flush=True)
    del o, lg
    torch.cuda.empty_cache()
except Exception as exc:
    raise RuntimeError("LM preflight failed") from exc
 
import json as _json, os as _os
_acfg = "saves/Qwen2-7B-Instruct-Adapter/adapter_config.json"
if _os.path.exists(_acfg):
    _a = _json.load(open(_acfg))
    print("adapter target_modules :", _a.get("target_modules"))
    print("adapter modules_to_save:", _a.get("modules_to_save"))
    print("adapter r/alpha        :", _a.get("r"), _a.get("lora_alpha"))
print("lm_head dtype:", getattr(getattr(model.language_model, "lm_head", None), "weight", None) is not None
      and model.language_model.lm_head.weight.dtype)
print("embed dtype  :", model.language_model.get_input_embeddings().weight.dtype)
print("vocab size   :", model.language_model.get_input_embeddings().weight.shape, flush=True)
 
PROPERTY_NAMES = ["BBBP","HIV","BACE","CO2","N2","O2","FFV","TC","SC","SA"]
DO_RETRO = False        # graph_predictor stays fp16; routes come back empty anyway
 
# ---- ADDED: the two levers the feedback loop rewrites ---------------------
# Set to None, this file behaves exactly as it did before: the bundled molqa
# example supplies both. They are set deliberately now because that example
# asks for a dual HIV + Beta-Secretase 1 inhibitor of molecular weight ~335,
# and BACE1 is Alzheimer's beta-secretase - nothing to do with the HIV-1
# protease every docking run below is scored against. SC and SA are kept at
# the example's values: they constrain synthesis, not the target.
#
# run_loop.patch_generation_script() rewrites these two assignments. It
# matches them on the line start, so CONDITION stays on one line and
# INSTRUCTION keeps its closing bracket on a line of its own.
CONDITION = {'HIV': 1.0, 'SC': 3.1, 'SA': 2.46}
INSTRUCTION = (
    'Can you design and synthesize a molecule that inhibits Human Immunodeficiency Virus replication, and outline its synthesis?'
)
 
def run_generation(dataloader, gen_kwargs):
    for batch in dataloader:
        ids  = batch["input_ids"].to(model.device)
        mask = batch["attention_mask"].to(model.device)
        prop = batch["property"].to(model.device)
        model.eval()
        with torch.no_grad():
            info = model.generate(
                input_ids=ids, attention_mask=mask, molecule_properties=prop,
                do_molecular_design=True, do_retrosynthesis=DO_RETRO,
                expansion_topk=50, iterations=100, max_planning_time=30,
                rollback=True, **gen_kwargs)
        text = "".join(x for x in info["text_lists"][0] if x is not None)
        out = {"llm_smiles": info["smiles_list"][0], "property": {}, "llm_reactions": []}
        for j, nm in enumerate(PROPERTY_NAMES):
            v = prop[0][j].item()
            if not math.isnan(v):
                out["property"][nm] = v
        # ADDED guard: DO_RETRO is off, so retro_plan_dict is normally empty and
        # the plain subscript raised KeyError here, throwing away a finished
        # molecule after the expensive part was already done.
        plan = (info.get("retro_plan_dict") or {}).get(out["llm_smiles"]) or {}
        if plan.get("success"):
            for r, t, c in zip(plan["reaction_list"], plan["templates"], plan["cost"]):
                out["llm_reactions"].append({"reaction": r, "template": t, "cost": c})
        out["llm_response"] = remove_extra_spaces(text)
        return out
 
def clean(ex):
    ex = json.loads(json.dumps(ex))
    for p in ("CO2","N2","O2","FFV"):
        if ex.get("property", {}).get(p) == 0:
            ex["property"][p] = 1e-8
    return ex
 
# The polymer example is removed: molqa_material_examples.json[0] is a
# polymer conditioned on gas permeabilities, which has no role in a drug
# pipeline and only consumes GPU time.
drug     = json.load(open("data/molqa_drug_examples.json"))
examples = [("DRUG", clean(drug[0]))]
 
# ---- ADDED: apply the loop's overrides, if it has written any -------------
def apply_overrides(ex):
    """Apply the overrides set above, if any, to a copy of the example."""
    ex = json.loads(json.dumps(ex))
    if INSTRUCTION is not None:
        ex["instruction"] = INSTRUCTION
    if CONDITION is not None:
        # Replace, not merge. The bundled example asks for a dual
        # HIV + BACE1 compound at MW 335; merging would quietly keep BACE1,
        # which is Alzheimer's beta-secretase and has nothing to do with the
        # protease this pipeline docks against. Written out in full,
        # CONDITION says exactly what the model was handed.
        ex["property"] = dict(CONDITION)
    return ex
 
 
generated = []
for _i in range(ARGS.n_molecules):                      # ADDED: n molecules
    _seed = ARGS.seed + _i                              # ADDED: one seed each
    import random
    import numpy as np
    random.seed(_seed)
    np.random.seed(_seed % (2**32))
    torch.manual_seed(_seed)
    torch.cuda.manual_seed_all(_seed)
    for tag, _ex0 in examples:
        ex = apply_overrides(_ex0)
        print("\n" + "="*80, flush=True)
        print(f"[{tag}] {_i+1}/{ARGS.n_molecules}  seed {_seed}", flush=True)
        print(f"[{tag}] {ex['instruction']}", flush=True)
        print("targets:", ex["property"], flush=True)
        try:
            dl, gk = process_input(ex, model, tokenizer, generating_args)
            res = run_generation(dl, gk)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            sys.stdout.flush()
            raise RuntimeError("Generation failed")
        print("SMILES     :", res["llm_smiles"], flush=True)
        print("applied    :", res["property"], flush=True)   # ADDED: read back
        print("retro steps:", len(res["llm_reactions"]), flush=True)
        print("response   :", res["llm_response"][:400], flush=True)
        generated.append({"tag": tag, "seed": _seed,
                          "prompt": ex["instruction"],
                          "response": res["llm_response"], "smiles": res["llm_smiles"],
                          "targets": ex["property"],
                          "property_applied": res["property"],
                          "n_retro_steps": len(res["llm_reactions"])})
 
# Validate before publishing a successful output; retain diagnostics in generation.log.
from rdkit import Chem
if ARGS.n_molecules != 1 or len(generated) != 1:
    raise RuntimeError("Single-candidate pilot requires exactly one generated molecule")
for g in generated:
    smiles = g.get("smiles")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
    if mol is None or not mol.GetNumHeavyAtoms():
        raise RuntimeError("Generated SMILES failed RDKit validation")
    print(f"[{g['tag']}] RDKit valid=True {smiles}", flush=True)
from pathlib import Path
output = Path(os.environ["HIV_ROUND_DIR"]) / "llamole_outputs.json"
tmp = output.with_suffix(".json.tmp")
tmp.write_text(json.dumps({"condition": CONDITION, "instruction": INSTRUCTION,
    "seed": ARGS.seed, "n_requested": ARGS.n_molecules, "generated": generated},
    indent=2, allow_nan=False))
tmp.replace(output)
print("GENERATOR_OUTPUT_WRITTEN", flush=True)
