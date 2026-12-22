import struct, json, numpy as np, torch, torch.nn.functional as F, cv2
class Paw:
    """Runs the very file the website ships (pawcut.paw), so the test is about the product and not about a cousin of it."""
    def __init__(s, path):
        b = open(path, 'rb').read(); hl, fl, il = struct.unpack('<III', b[4:16]); s.H = H = json.loads(b[16:16+hl]); f = np.frombuffer(b, np.float32, fl//4, 16+hl); q = np.frombuffer(b, np.int8, il, 16+hl+fl)
        s.w = {o: torch.tensor(q[k:k+r*c].reshape(r, c)*f[e:e+r, None]) for o, r, c, _, e, k in H['w']}; s.b = {o: torch.tensor(f[e:e+n].copy()) for o, n, e in H['b']}
    @torch.no_grad()
    def __call__(s, x):
        T = {s.H['input']: x}; emb = None
        for op, a, b, o, ci, co, h, w, k, st, W, B in s.H['prog']:
            t = T[a]
            if op in (1, 2, 3): g = ci if op == 3 else 1; k = 1 if op == 2 else k; r = F.conv2d(t, s.w[W].reshape(co, ci//g, k, k), s.b[B], st, k//2, 1, g)
            elif op == 4: r = F.relu(t) if k == 1 else F.hardswish(t)
            elif op == 5: m = F.relu(F.linear(t.mean((2, 3)), s.w[W], s.b[W+k*ci])); r = t*F.hardsigmoid(F.linear(m, s.w[W+k*ci+k], s.b[W+k*ci+k+ci*k]))[..., None, None]
            elif op == 6: r = t+T[b]
            elif op == 7: r = torch.cat([t, T[b]], 1)
            elif op == 8: r = F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False)
            elif op == 9: emb = t if emb is None else emb; r = F.linear(t, s.w[W], s.b[B])
            elif op == 10: r = t.mean((2, 3))
            T[o] = r
        c = T[s.H['cls']]; return T[s.H['mask']], torch.sigmoid(c), emb
MU, SD = np.array([.485, .456, .406], np.float32)*255, np.array([.229, .224, .225], np.float32)*255
def fit256(im):                                            # same framing as the site: longest side to 256, centred on black
    h, w = im.shape[:2]; k = 256/max(h, w); nh, nw = max(1, round(h*k)), max(1, round(w*k)); o = np.zeros((256, 256, 3), np.uint8); y, x = (256-nh)//2, (256-nw)//2; o[y:y+nh, x:x+nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR); return o, (y, x, nh, nw)
def batch(ims): return torch.from_numpy(((np.stack(ims).astype(np.float32)-MU)/SD).transpose(0, 3, 1, 2))
