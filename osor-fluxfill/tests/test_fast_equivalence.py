"""The fast runtime path must reproduce the reference fp8 path bit for bit (tiny FLUX).

Covers fast/build_pack.collect -> pack_format.write_pack -> stream_io.RingReader
(unbuffered parallel reads into a small recycled host ring) -> streamer.BlockStreamer
(pinned and pageable copies, GPU ring of 1/2/5 slots so slots wrap around) ->
flux_lean.LeanFlux, against
scripts/inference_enhance_lowvram (StreamedGenerator, already checked against PEFT).

Run from osor-fluxfill/:  ../.venv/Scripts/python.exe tests/test_fast_equivalence.py
"""
import os
import subprocess
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "fast"), os.path.join(ROOT, "scripts"), ROOT):
    sys.path.insert(0, p)
import build_pack  # noqa: E402
import inference_enhance_lowvram as low  # noqa: E402
from flux_lean import LeanFlux  # noqa: E402
from pack_format import read_header, unit_views, write_pack  # noqa: E402
from src.models.generator_enhance import FluxGeneratorEnhance  # noqa: E402
from stream_io import RingReader  # noqa: E402
from streamer import BlockStreamer  # noqa: E402

RANK = 4
LORA_MODULES = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2",
                "proj_mlp", "single_transformer_blocks.*.proj_out"]
tmp = tempfile.mkdtemp()
subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_fake_base.py"), tmp], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base, prompt = os.path.join(tmp, "base"), os.path.join(tmp, "prompt.pt")

# OSOR-style checkpoint with non-zero LoRA B and a random 68-channel head
torch.manual_seed(0)
g = FluxGeneratorEnhance(base, lora_rank=RANK, lora_modules=LORA_MODULES, weight_dtype=torch.bfloat16)
with torch.no_grad():
    for n, p in g.named_parameters():
        if "lora_B" in n or n == "transformer.base_model.model.proj_out.weight":
            p.normal_(0, 0.05)
sd = g.state_dict()
ckpt = os.path.join(tmp, "phase2.pth")
torch.save({k: sd[k].float() for k in sd if "lora_" in k or k.startswith("transformer.base_model.model.proj_out.")},
           ckpt)

meta, units = build_pack.collect(base, ckpt, prompt, None, RANK, RANK)
pack = os.path.join(tmp, "tiny.osorpack")
write_pack(pack, meta, units)
header, data_start = read_header(pack)
assert os.path.getsize(pack) % 4096 == 0

L, T = 64, 512
x = torch.randn(1, L, 384, device="cuda", dtype=torch.bfloat16)
ts = torch.full((1,), 0.4, device="cuda", dtype=torch.bfloat16)
img_ids = torch.randint(0, 8, (L, 3), device="cuda").to(torch.bfloat16)
txt_ids = torch.zeros(T, 3, device="cuda", dtype=torch.bfloat16)
guid = torch.full((1,), 30.0, device="cuda")

units = header["units"]
hu = units[0]


def make_reader():
    # ring of ~2.5 units forces the host space to be recycled several times
    ring = 2 * max(u["nbytes"] for u in units) + units[1]["nbytes"] // 2
    return RingReader(pack, data_start, units, ring, threads=3, chunk=64 << 10).start()


r0 = make_reader()
h0 = torch.frombuffer(r0.buf, dtype=torch.uint8)
o = r0.get(0)
head = unit_views(h0[o:o + hu["nbytes"]].to("cuda"), hu)
pe, ppe = head["prompt.embeds"], head["prompt.pooled"]

ref_tr = low.build_transformer(base, ckpt, "fp8", RANK, RANK, "cuda", None)
with torch.no_grad():
    ref = ref_tr(hidden_states=x, encoder_hidden_states=pe, pooled_projections=ppe, timestep=ts, img_ids=img_ids,
                 txt_ids=txt_ids, guidance=guid, return_dict=False)[0]

for K, pin in ((1, True), (2, False), (5, True)):
    reader = make_reader()
    host = torch.frombuffer(reader.buf, dtype=torch.uint8)
    reader.get(0)
    reader.release(0)
    st = BlockStreamer(host, reader, units[1:], range(1, len(units)), K, pin=pin).start()
    flux = LeanFlux({k[3:]: v for k, v in head.items() if k.startswith("tr.")}, meta, "cuda", meta["max_linear_numel"])
    out = flux.forward(x, ts, pe, ppe, txt_ids, img_ids, guid, st)
    st.close()
    print(f"ring slots={K} pinned={pin} host ring {reader.size >> 10} KiB (freed={reader.freed}): "
          f"bit-identical to reference = {torch.equal(out, ref)}, max abs diff {(out.float() - ref.float()).abs().max().item()}")
