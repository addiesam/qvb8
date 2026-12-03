"""Record fla's tiles on this GPU: load a Gated DeltaNet model (fla autotunes, nothing recorded yet), run prompts of
several lengths, write what autotune chose into backends/cuda/fla_tiles/<GPU name>/."""
import argparse
import os

os.environ["QV_FLA_RECORD"] = "1"                        # record: the Backend leaves fla's autotune on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", help="a packed model with Gated DeltaNet layers (Qwen3.5 / 3.6)")
    ap.add_argument("--lengths", default="1,7,64,777,2048,4096")
    ap.add_argument("--dtype", default="fp16", choices=("fp16", "bf16"))
    a = ap.parse_args()
    import torch
    from qv_band.backends.cuda import fla_tiles
    out = fla_tiles.gpu_dir(torch.cuda.get_device_name(0))
    if os.path.isdir(out):                               # another model's shapes: added to the same files
        print(f"adding to {out}", flush=True)
    from qv_band.run.run_inference import load_qv_model
    model, tok = load_qv_model(a.pack, a.pack, device="cuda", dtype=a.dtype)
    with torch.inference_mode():
        for n in map(int, a.lengths.split(",")):
            ids = torch.randint(100, 30000, (1, n), device="cuda")
            model(input_ids=ids, use_cache=True)
            torch.cuda.synchronize()
            print(f"prefill {n} tokens", flush=True)
    print(f"{fla_tiles.dump(out)} kernels written to {out}", flush=True)


if __name__ == "__main__":
    main()
