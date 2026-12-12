"""Med3D (MedicalNet) features for the FID / MMD analysis, following HA-GAN's evaluation (evaluation/fid_score.py).

Feature extractor: MedicalNet 3D ResNet-50 (shortcut B) pretrained on 23 datasets (Chen et al., Med3D, 2019),
weights resnet_50_23dataset.pth from https://github.com/Tencent/MedicalNet (md5 dcc9a455f6fcda8175768875013468f0).
The segmentation head is replaced by global average pooling -> one 2048-d feature per volume; 1 input channel.
Input: each test volume on the task's own preprocessing grid and [-1, 1] scale (the real target and every
prediction), voxels outside the task mask set to -1 in both, float32, no resizing.

Usage (one GPU; --device cpu also works, slowly):
  python evaluation/med3d_features.py --root /path/to/data_ct --weights resnet_50_23dataset.pth \
      --pred Med-DDPM DIR1 --pred VolDiT DIR2 --pred JiR DIR3 --pred W4 DIR4 --out results/feat_sr23_brain.npz
The .npz holds `cases` and one (n_cases, 2048) array per name, plus `Real`.
"""
import argparse, os, sys
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "third_party", "HA-GAN"))
from common import cases, load_pred, parse_preds
from resnet3D import resnet50


def build(weights, device):
    net = resnet50(num_seg_classes=1, shortcut_type="B", no_cuda=device == "cpu")
    sd = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]
    miss, unexp = net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    assert all(k.startswith("conv_seg") for k in miss) and not unexp, (miss[:3], unexp[:3])
    net.conv_seg = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten())
    return net.to(device).eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--pred", nargs=2, action="append", metavar=("NAME", "DIR"), required=True)
    ap.add_argument("--split", default="test"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    preds = parse_preds(a.pred); net = build(a.weights, a.device)
    f = lambda v: net(torch.from_numpy(v)[None, None].to(a.device)).float().cpu().numpy()[0]
    cs = cases(a.root, a.split); F = {k: [] for k in ["Real", *preds]}
    with torch.no_grad():
        for c in cs:
            m = np.load(f"{a.root}/prep/{a.split}/mask/{c}.npy") > 0
            g = np.where(m, np.load(f"{a.root}/prep/{a.split}/tgt/{c}.npy").astype(np.float32), -1.0).astype(np.float32)
            F["Real"].append(f(g))
            for n, d in preds.items():
                p = load_pred(d, c, g.shape)
                F[n].append(f(np.where(m, np.clip(p, -1, 1), -1.0).astype(np.float32)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, cases=np.array(cs), **{k: np.stack(v) for k, v in F.items()})
    print(len(cs), "cases ->", a.out)
