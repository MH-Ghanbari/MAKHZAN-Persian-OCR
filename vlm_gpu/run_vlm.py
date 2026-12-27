"""GPU-only Qwen2.5-VL transcription / QLoRA; keeps labels out of inference."""
from __future__ import annotations
import argparse, json, random, re, time
from pathlib import Path
from evaluate import manifest, read_rows, index, norm, sha, write_json, write_jsonl

MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
REVISION="66285546d2b821cf421d4f5eb2576359d3770cd3"
PROMPT="Transcribe the Persian handwritten text exactly as written. Output only the transcription, without explanation, translation or Markdown."
MAX_PIXELS=1024*28*28
MIN_PIXELS=128*28*28

def messages(image, answer=None):
    msg=[{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":PROMPT}]}]
    if answer is not None:
        msg.append({"role":"assistant","content":[{"type":"text","text":answer}]})
    return msg

def get_model(a, training=False):
    import torch, transformers, peft, bitsandbytes
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required; no training or inference was performed.")
    if not re.fullmatch(r"[a-f0-9]{40}",a.revision): raise ValueError("Provide immutable model revision SHA")
    torch.manual_seed(a.seed);random.seed(a.seed)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    processor=AutoProcessor.from_pretrained(a.model,revision=a.revision,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS)
    kwargs={"revision":a.revision,"torch_dtype":dtype,"device_map":{"":0},"attn_implementation":"sdpa"}
    if not a.full_precision:
        kwargs["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=True)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model,**kwargs)
    meta={"model":a.model,"revision":a.revision,"dtype":str(dtype),"quantization":"none" if a.full_precision else "NF4 double quant",
          "max_pixels":MAX_PIXELS,"min_pixels":MIN_PIXELS,"prompt":PROMPT,"seed":a.seed,
          "device":torch.cuda.get_device_name(0),"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"bitsandbytes":bitsandbytes.__version__}
    if training:
        if a.full_precision: raise ValueError("This training command is QLoRA only")
        from peft import prepare_model_for_kbit_training,LoraConfig,get_peft_model
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False})
        targets=[name for name,m in model.named_modules()
                 if isinstance(m,(torch.nn.Linear,bitsandbytes.nn.Linear4bit)) and
                 name.endswith((".q_proj",".k_proj",".v_proj",".o_proj")) and
                 "visual" not in name.split(".") and "vision" not in name.split(".")]
        if not targets: raise RuntimeError("No compatible language projections")
        model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets,task_type="CAUSAL_LM"))
        trained=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        if not trained or any("lora_" not in n or "visual" in n.split(".") for n,p in trained):
            raise RuntimeError("Unexpected trainable parameters")
        meta["trainable_parameters"]=sum(p.numel() for _,p in trained)
        meta["target_layers"]=targets
        model.config.use_cache=False
    elif a.adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,a.adapter)
    return torch,processor,model,dtype,meta

def encode(processor,image,answer=None):
    prompt=processor.apply_chat_template(messages(image,answer),tokenize=False,add_generation_prompt=answer is None)
    return processor(text=[prompt],images=[image],return_tensors="pt")

def gpu_batch(batch,dtype):
    return {k:v.to(device="cuda:0",dtype=dtype) if v.is_floating_point() else v.to("cuda:0") for k,v in batch.items()}

def train(a):
    from PIL import Image
    path=Path(a.manifest)
    if path.parent.name!="fit" or Path(a.references).name!="fit_references.jsonl":
        raise ValueError("Training restricted to fit manifest and fit references")
    rows=list(manifest(path).values()); refs=index(read_rows(a.references))
    if set(refs)!={r["id"] for r in rows}: raise ValueError("Fit reference coverage mismatch")
    if a.script!="all": rows=[r for r in rows if r["script"]==a.script]
    if not rows: raise ValueError("Empty training selection")
    rng=random.Random(a.seed)
    if a.limit_fit:
        rows=rng.sample(rows,min(a.limit_fit,len(rows)))
    output=Path(a.out);output.mkdir(parents=True,exist_ok=False)
    torch,proc,model,dtype,meta=get_model(a,True)
    meta.update({"status":"running","fit_manifest_sha256":sha(path),"fit_references_sha256":sha(a.references),
                 "script":a.script,"lines":len(rows),"epochs":a.epochs,"accum":a.accum,"lr":a.lr,"smoke_only":bool(a.limit_fit)})
    write_json(output/"run.json",meta)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr)
    scaler=torch.amp.GradScaler("cuda",enabled=dtype==torch.float16)
    model.train()
    results=[];torch.cuda.reset_peak_memory_stats()
    for epoch in range(a.epochs):
        order=rows.copy();rng.shuffle(order);losses=[];epoch_start=time.perf_counter();updates=0;skips=0
        # A flush-sized accumulation window avoids underweighting the last batch.
        for begin in range(0,len(order),a.accum):
            batch_rows=order[begin:begin+a.accum];opt.zero_grad(set_to_none=True)
            for row in batch_rows:
                with Image.open(path.parent/row["image"]) as f: image=f.convert("RGB")
                target=norm(refs[row["id"]]["reference"])
                if not target: raise ValueError("Empty reference")
                prefix=encode(proc,image);full=encode(proc,image,target)
                size=prefix["input_ids"].shape[1]
                if not torch.equal(prefix["input_ids"],full["input_ids"][:,:size]):
                    raise RuntimeError("Prompt/answer prefix mismatch; abort to prevent prompt leakage")
                labels=full["input_ids"].clone(); labels[:,:size]=-100
                if not (labels!=-100).any(): raise RuntimeError("No supervised answer tokens")
                inputs=gpu_batch(full,dtype)
                with torch.autocast("cuda",dtype=dtype):
                    loss=model(**inputs,labels=labels.to("cuda:0")).loss
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
                scaler.scale(loss/len(batch_rows)).backward();losses.append(float(loss.detach()))
                del inputs,labels,loss,prefix,full,image
            scaler.unscale_(opt); grad=torch.nn.utils.clip_grad_norm_(params,1.0)
            if not torch.isfinite(grad) and not scaler.is_enabled(): raise RuntimeError("Nonfinite gradients")
            scale0=scaler.get_scale();scaler.step(opt);scaler.update()
            skips += int(scaler.get_scale()<scale0);updates += 1
            if updates%10==0 or begin+len(batch_rows)==len(order):
                print(f"epoch={epoch+1} {begin+len(batch_rows)}/{len(order)} mean_loss={sum(losses)/len(losses):.4f}",flush=True)
        if skips==updates: raise RuntimeError("All optimizer updates skipped")
        ckpt=output/f"epoch_{epoch+1}";model.save_pretrained(ckpt)
        results.append({"epoch":epoch+1,"mean_loss":sum(losses)/len(losses),"attempted_updates":updates,"overflow_skips":skips,"seconds":time.perf_counter()-epoch_start})
        write_json(output/"losses.json",results)
        meta.update({"status":"running","completed_epochs":epoch+1,"peak_gpu_bytes":torch.cuda.max_memory_allocated()})
        write_json(output/"run.json",meta)
    meta["status"]="complete";write_json(output/"run.json",meta)

def infer(a):
    from PIL import Image
    path=Path(a.manifest); rows=list(manifest(path).values())
    if a.limit: rows=rows[:a.limit]
    out=Path(a.out)
    if out.exists() or Path(str(out)+".meta.json").exists(): raise FileExistsError(out)
    torch,proc,model,dtype,meta=get_model(a)
    model.eval();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();results=[]
    meta.update({"status":"running","manifest_sha256":sha(path),"adapter":a.adapter,
                 "expected_count":len(rows),"smoke_only":bool(a.limit),"max_new_tokens":a.max_new_tokens,"do_sample":False})
    write_json(str(out)+".meta.json",meta)
    for r in rows:
        t=time.perf_counter()
        with Image.open(path.parent/r["image"]) as f: image=f.convert("RGB")
        batch=gpu_batch(encode(proc,image),dtype)
        with torch.inference_mode():
            output=model.generate(**batch,max_new_tokens=a.max_new_tokens,do_sample=False)
        torch.cuda.synchronize()
        tokens=output[:,batch["input_ids"].shape[1]:]
        text=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        results.append({"id":r["id"],"prediction":text,"seconds":time.perf_counter()-t,
                        "generated_tokens":int(tokens.shape[1]),"possibly_truncated":tokens.shape[1]>=a.max_new_tokens})
        write_jsonl(out,results)
        if len(results)%10==0 or len(results)==len(rows): print(f"inferred {len(results)}/{len(rows)}",flush=True)
    meta.update({"status":"complete","output_sha256":sha(out),"n":len(results),"peak_gpu_bytes":torch.cuda.max_memory_allocated(),"seconds_excluding_model_load":time.perf_counter()-start})
    write_json(str(out)+".meta.json",meta)

def cli():
    p=argparse.ArgumentParser(); subs=p.add_subparsers(dest="cmd",required=True)
    for name in ("train","infer"):
        a=subs.add_parser(name);a.add_argument("--model",default=MODEL);a.add_argument("--revision",default=REVISION)
        a.add_argument("--manifest",required=True);a.add_argument("--out",required=True);a.add_argument("--seed",type=int,default=117)
        a.add_argument("--full-precision",action="store_true",help="Inference baseline only; use hardware-appropriate FP16/BF16")
        if name=="train":
            a.add_argument("--references",required=True);a.add_argument("--script",default="nastaliq",choices=["nastaliq","all"])
            a.add_argument("--epochs",type=int,default=2);a.add_argument("--accum",type=int,default=8)
            a.add_argument("--lr",type=float,default=1e-4);a.add_argument("--limit-fit",type=int)
        else:
            a.add_argument("--adapter");a.add_argument("--limit",type=int);a.add_argument("--max-new-tokens",type=int,default=512)
    a=p.parse_args()
    for k in ("epochs","accum","limit_fit","limit","max_new_tokens"):
        val=getattr(a,k,None)
        if val is not None and val<=0: p.error(f"{k} must be positive")
    (train if a.cmd=="train" else infer)(a)
if __name__=="__main__": cli()
