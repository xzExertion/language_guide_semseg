import torch
from pointcept.models import PointTransformerV3

device = "cuda"

model = PointTransformerV3(
    in_channels=6,

    embed_channels=32,

    enc_channels=[32, 64, 128, 256],
    enc_depths=[1, 1, 1, 1],
    enc_num_heads=[2, 4, 8, 16],
    enc_patch_sizes=[4, 4, 4, 4],
    enc_window_sizes=[4, 4, 4, 4],
    enc_mlp_ratio=4.0,
    enc_qkv_bias=True,
    enc_drop_rate=0.0,
    enc_attn_drop_rate=0.0,
    enc_drop_path_rate=0.0,

    dec_channels=[256, 128, 64, 32],
    dec_depths=[1, 1, 1, 1],
    dec_num_heads=[16, 8, 4, 2],
    dec_patch_sizes=[4, 4, 4, 4],
    dec_window_sizes=[4, 4, 4, 4],
    dec_mlp_ratio=4.0,
    dec_qkv_bias=True,
    dec_drop_rate=0.0,
    dec_attn_drop_rate=0.0,
    dec_drop_path_rate=0.0,
).to(device)

# 构造假点云
N = 1024
data = {
    "coord": torch.rand(N, 3).cuda(),
    "feat": torch.rand(N, 6).cuda(),
    "batch": torch.zeros(N, dtype=torch.long).cuda()
}

model.eval()
with torch.no_grad():
    out = model(data)

print(type(out))
print(out.keys())
