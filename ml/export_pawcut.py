"""PyTorch -> one .paw file (int8 weights per output channel + a flat program) for the 12 KB WASM runtime."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys,os,json,struct,operator,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,torch.fx as fx,copy
from torch.fx.passes.shape_prop import ShapeProp
from torch.fx.experimental.optimization import fuse
from torchvision.ops.misc import SqueezeExcitation
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from pawcut_model import PawCut
class T(fx.Tracer):
    def is_leaf_module(self,m,q): return isinstance(m,SqueezeExcitation) or super().is_leaf_module(m,q)
def export(net,path,size=256,quant=True):
    net=copy.deepcopy(net).eval().float()
    for m in net.modules():
        for n,c in list(m.named_children()):
            pass
    g=T().trace(net); gm=fx.GraphModule(net,g)
    # fuse conv+bn by hand (keeps SE leaves intact)
    mods=dict(gm.named_modules())
    for n in list(gm.graph.nodes):
        if n.op=='call_module' and isinstance(mods[n.target],nn.BatchNorm2d):
            p=n.args[0]; c=mods[p.target]; assert isinstance(c,nn.Conv2d) and len(p.users)==1
            f=torch.nn.utils.fusion.fuse_conv_bn_eval(c,mods[n.target]); par,_,nm=p.target.rpartition('.'); setattr(gm.get_submodule(par),nm,f); n.replace_all_uses_with(p); gm.graph.erase_node(n)
    gm.recompile(); ShapeProp(gm).propagate(torch.zeros(1,3,size,size)); mods=dict(gm.named_modules())
    sh=lambda n:tuple(n.meta['tensor_meta'].shape)
    alias={}; root=lambda n:root(alias[n]) if n in alias else n
    ops=[];blobs=[];bias=[];buf={};wt=[]
    def W(t,kind):                                          # t: [rows, cols]
        a=t.detach().numpy().astype(np.float32); s=np.abs(a).max(1)/127; s[s==0]=1; q=np.clip(np.round(a/s[:,None]),-127,127).astype(np.int8); wt.append(dict(kind=kind,rows=a.shape[0],cols=a.shape[1],q=q,s=s.astype(np.float32),f=a)); return ('w',len(wt)-1)
    def Bv(b,n): bias.append((b.detach().numpy() if b is not None else np.zeros(n)).astype(np.float32)); return ('b',len(bias)-1)
    outs=None
    nodes=list(gm.graph.nodes)
    for n in nodes:
        if n.op=='placeholder': X=n; continue
        if n.op=='output': outs=n.args[0]; continue
        if n.op=='call_function' and n.target in (getattr,operator.getitem): continue
        i=root(n.args[0]) if len(n.args) and isinstance(n.args[0],fx.Node) else None
        if n.op=='call_module':
            m=mods[n.target]
            if isinstance(m,nn.Conv2d):
                _,ci,h,w=sh(i); co=m.out_channels; k,st=m.kernel_size[0],m.stride[0]; assert m.padding[0]==k//2 and m.dilation[0]==1
                if m.groups==1 and k==1: ops.append([2,i,None,n,ci,co,h,w,1,1,W(m.weight.reshape(co,ci),'pw'),Bv(m.bias,co)])
                elif m.groups==1: ops.append([1,i,None,n,ci,co,h,w,k,st,W(m.weight.reshape(co,-1),'plain'),Bv(m.bias,co)])
                else: assert m.groups==ci==co; ops.append([3,i,None,n,ci,co,h,w,k,st,W(m.weight.reshape(co,-1),'plain'),Bv(m.bias,co)])
            elif isinstance(m,(nn.Hardswish,nn.ReLU)):
                s=sh(i); s=s if len(s)==4 else (*s,1,1); alias[n]=i; ops.append([4,i,None,i,s[1],0,s[2],s[3],2 if isinstance(m,nn.Hardswish) else 1,0,0,0])
            elif isinstance(m,SqueezeExcitation):
                _,c,h,w=sh(i); sq=m.fc1.out_channels; alias[n]=i
                blk=[W(m.fc1.weight.reshape(sq,c),'plain'),Bv(m.fc1.bias,sq),W(m.fc2.weight.reshape(c,sq),'plain'),Bv(m.fc2.bias,c)]; ops.append([5,i,None,i,c,0,h,w,sq,0,('se',blk),0])
            elif isinstance(m,nn.Linear): ops.append([9,i,None,n,m.in_features,m.out_features,1,1,1,1,W(m.weight,'plain'),Bv(m.bias,m.out_features)])
            elif isinstance(m,(nn.Dropout,nn.Identity)): alias[n]=i
            else: raise Exception(m)
        elif n.target in (operator.add,torch.add,operator.iadd): j=root(n.args[1]); s=sh(i); ops.append([6,i,j,n,s[1],0,s[2],s[3],0,0,0,0])
        elif n.target is torch.cat:
            a,b=[root(q) for q in n.args[0]]; s=sh(a); s=s if len(s)==4 else (*s,1,1); ops.append([7,a,b,n,s[1],sh(b)[1],s[2],s[3],0,0,0,0])
        elif n.target is F.interpolate: s=sh(i); assert sh(n)[2]==2*s[2]; ops.append([8,i,None,n,s[1],0,s[2],s[3],0,0,0,0])
        elif n.op=='call_method' and n.target=='mean': s=sh(i); ops.append([10,i,None,n,s[1],0,s[2],s[3],0,0,0,0])
        else: raise Exception((n.op,n.target))
    outs=[root(o) for o in outs]
    # weights layout first, then activations with simple liveness reuse
    off=0; al=lambda n:(n+15)&~15; pos={}
    def place(ref):
        nonlocal off
        k,i=ref
        if ref in pos: return pos[ref]
        n=(wt[i]['rows']+3)//4*4*wt[i]['cols'] if k=='w' and wt[i]['kind']=='pw' else (wt[i]['rows']*wt[i]['cols'] if k=='w' else len(bias[i]))
        pos[ref]=off; off+=n if False else al(n); return pos[ref]
    prog=[]
    for o in ops:
        if isinstance(o[10],tuple) and o[10][0]=='se':     # must be contiguous
            st=off
            for ref in o[10][1]: k,i=ref; n=wt[i]['rows']*wt[i]['cols'] if k=='w' else len(bias[i]); pos[ref]=off; off+=n
            off=al(off); o[10]=st
        else:
            if isinstance(o[10],tuple): o[10]=place(o[10])
            if isinstance(o[11],tuple): o[11]=place(o[11])
    wend=off; last={}
    for t,o in enumerate(ops):
        for r in (o[1],o[2],o[3]):
            if r is not None: last[r]=t
    for r in outs: last[r]=10**9
    size_of=lambda n:int(np.prod(sh(n)[1:])); free=[]; top=wend; loc={}
    def get(n):
        nonlocal top
        need=al(size_of(n)); best=None
        for q in free:
            if q[1]>=need and (best is None or q[1]<best[1]): best=q
        if best: free.remove(best); loc[n]=best[0]; 
        if best and best[1]>need: free.append((best[0]+need,best[1]-need))
        if not best: loc[n]=top; top+=need
    get(X)
    for t,o in enumerate(ops):
        if o[3] not in loc: get(o[3])
        prog.append([o[0],loc[o[1]],loc[o[2]] if o[2] is not None else 0,loc[o[3]],*o[4:]])
        for r in {o[1],o[2],o[3]}-{None}:
            if last[r]==t:
                free.append((loc[r],al(size_of(r)))); free.sort(); m=[]
                for q in free:
                    if m and m[-1][0]+m[-1][1]==q[0]: m[-1]=(m[-1][0],m[-1][1]+q[1])
                    else: m.append(q)
                free[:]=m
    f32=b'';i8=b'';H=dict(v=1,size=size,floats=top,input=loc[X],mask=loc[outs[0]],cls=loc[outs[1]],prog=prog,w=[],b=[])
    for i,w in enumerate(wt): H['w'].append([pos[('w',i)],w['rows'],w['cols'],int(w['kind']=='pw'),len(f32)//4,len(i8)]); f32+=w['s'].tobytes(); i8+=w['q'].tobytes()
    for i,b in enumerate(bias): H['b'].append([pos[('b',i)],len(b),len(f32)//4]); f32+=b.tobytes()
    h=json.dumps(H,separators=(',',':')).encode(); h+=b' '*((4-len(h)%4)%4)
    open(path,'wb').write(b'PAW1'+struct.pack('<III',len(h),len(f32),len(i8))+h+f32+i8)
    return dict(bytes=os.path.getsize(path),ops=len(prog),work_mb=top*4/1e6)
if __name__=='__main__':
    ck=sys.argv[1] if len(sys.argv)>1 else None; out=sys.argv[2] if len(sys.argv)>2 else ROOT+'/app/public/pawcut.paw'
    os.makedirs(os.path.dirname(out),exist_ok=True); net=PawCut(ck is None).eval()
    if ck: net.load_state_dict(torch.load(ck))
    print(export(net,out))
    # parity vectors
    X=np.load(ROOT+'/data/x.npy',mmap_mode='r') if os.path.exists(ROOT+'/data/x.npy') else None
    import cv2; r=np.random.default_rng(3); ims=[]
    for k in range(6):
        im=np.asarray(X[int(r.integers(0,3000))]) if X is not None else r.integers(0,256,(320,320,3),np.uint8); ims.append(cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA))
    ims=np.stack(ims); x=(torch.from_numpy(ims.astype(np.float32).transpose(0,3,1,2))/255-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.no_grad(): m,g=net(x)
    d=ROOT+'/app/tests/fixtures'; os.makedirs(d,exist_ok=True); np.concatenate([ims,np.full((*ims.shape[:3],1),255,np.uint8)],3).tofile(d+'/in.u8'); m.numpy().astype(np.float32).tofile(d+'/mask.f32'); g.numpy().astype(np.float32).tofile(d+'/cls.f32')
