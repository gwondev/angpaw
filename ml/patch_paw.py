"""Puts the cat-or-dog read-out that the notebook retrained on PetFinder.my photos into the model file the site ships.
   python3 patch_paw.py dog_readout.json            (needs out/pawcut.pt; writes app/public/pawcut.paw)
Two extra units carry it through the hard-swish exactly: hs(z) - hs(-z) = z for every z. Nothing else in the network changes."""
import os, sys, json, struct, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT+'/ml'); from pawcut_model import PawCut; from export_pawcut import export
def patched(head):
    net = PawCut(False); net.load_state_dict(torch.load(ROOT+'/ml/out/pawcut.pt')); net.eval(); a, b = net.cls[0], net.cls[3]; w = torch.tensor(head['w']); k = 2
    A, B = nn.Linear(272, 64+k), nn.Linear(64+k, 2)
    with torch.no_grad():
        A.weight[:64], A.bias[:64] = a.weight, a.bias; A.weight[64], A.bias[64] = w, head['b']; A.weight[65], A.bias[65] = -w, -head['b']
        B.weight[:] = 0; B.weight[0, :64] = b.weight[0]; B.bias[0] = b.bias[0]; B.weight[1, 64], B.weight[1, 65], B.bias[1] = 1, -1, 0
    net.cls = nn.Sequential(A, nn.Hardswish(), nn.Dropout(.2), B).eval(); return net
def write(head, out):
    r = export(patched(head), out); b = open(out, 'rb').read(); hl, fl, il = struct.unpack('<III', b[4:16]); H = json.loads(b[16:16+hl]); H['dogCut'] = round(head['cut'], 4); h = json.dumps(H, separators=(',', ':')).encode(); h += b' '*((4-len(h) % 4) % 4); open(out, 'wb').write(b'PAW1'+struct.pack('<III', len(h), fl, il)+h+b[16+hl:]); return r
if __name__ == '__main__': print(write(json.load(open(sys.argv[1])), sys.argv[2] if len(sys.argv) > 2 else ROOT+'/app/public/pawcut.paw'))
