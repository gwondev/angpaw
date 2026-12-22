import torch, torch.nn as nn, torch.nn.functional as F, torchvision
def sep(i,o): return nn.Sequential(nn.Conv2d(i,i,3,padding=1,groups=i,bias=False),nn.BatchNorm2d(i),nn.Conv2d(i,o,1,bias=False),nn.BatchNorm2d(o),nn.Hardswish(inplace=True))
class PawCut(nn.Module):
    """One small network, four answers: cut-out mask, head region, is there a pet, is it a dog."""
    def __init__(self, pretrained=True):
        super().__init__()
        f=torchvision.models.mobilenet_v3_large(weights='IMAGENET1K_V2' if pretrained else None).features
        self.s2=f[:2]; self.s4=f[2:4]; self.s8=f[4:7]; self.s16=f[7:13]; self.s32=f[13:16]      # 16,24,40,112,160 channels
        self.l32=nn.Sequential(nn.Conv2d(160,96,1,bias=False),nn.BatchNorm2d(96),nn.Hardswish(inplace=True))
        self.d16=sep(96+112,96); self.d8=sep(96+40,64); self.d4=sep(64+24,48); self.d2=sep(48+16,32); self.out=nn.Conv2d(32,2,3,padding=1)
        self.cls=nn.Sequential(nn.Linear(160+112,64),nn.Hardswish(),nn.Dropout(.2),nn.Linear(64,2))
    def forward(self,x):
        a=self.s2(x); b=self.s4(a); c=self.s8(b); d=self.s16(c); e=self.s32(d)
        up=lambda t,r:F.interpolate(t,size=r.shape[-2:],mode='bilinear',align_corners=False)
        y=self.l32(e); y=self.d16(torch.cat([up(y,d),d],1)); y=self.d8(torch.cat([up(y,c),c],1)); y=self.d4(torch.cat([up(y,b),b],1)); y=self.d2(torch.cat([up(y,a),a],1))
        m=self.out(y); g=self.cls(torch.cat([e.mean((2,3)),d.mean((2,3))],1))
        return m,g                                                                               # logits: [mask, head] at half size; [pet, dog]
if __name__=='__main__':
    n=PawCut(True).eval(); print(sum(p.numel() for p in n.parameters())/1e6,'M params'); m,g=n(torch.zeros(1,3,256,256)); print(m.shape,g.shape)
