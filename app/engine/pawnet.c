/* PawNet: a tiny float32 SIMD interpreter for one small vision network. MIT licence.
   Tensors are planar (channel, row, column). Program words are int32; tensor and weight operands are float offsets from `base`. */
#include <wasm_simd128.h>
typedef float f32; typedef int i32; typedef signed char i8;
#define EXPORT(n) __attribute__((export_name(n)))
#define L wasm_v128_load
#define S wasm_v128_store
#define SP wasm_v128_load32_splat
#define MA(a,x,y) wasm_f32x4_add(a,wasm_f32x4_mul(x,y))
extern unsigned char __heap_base;
static unsigned long hp;
EXPORT("alloc") void *alloc(unsigned long n){
  if(!hp) hp=((unsigned long)&__heap_base+63)&~63ul;
  unsigned long p=hp; hp+=(n+63)&~63ul;
  unsigned long need=(hp+65535)>>16, cur=__builtin_wasm_memory_size(0);
  if(need>cur && __builtin_wasm_memory_grow(0,need-cur)==(unsigned long)-1) return 0;
  return (void*)p;
}
EXPORT("unpack") void unpack(const i8*q,const f32*scale,f32*out,i32 rows,i32 cols){ for(i32 r=0;r<rows;r++) for(i32 c=0;c<cols;c++) out[r*cols+c]=q[r*cols+c]*scale[r]; }
static void act(f32*x,i32 n,i32 k){
  v128_t z=wasm_f32x4_const_splat(0),six=wasm_f32x4_const_splat(6),th=wasm_f32x4_const_splat(3),s=wasm_f32x4_const_splat(1.f/6); i32 i=0;
  if(k==1){ for(;i+4<=n;i+=4) S(x+i,wasm_f32x4_pmax(z,L(x+i))); for(;i<n;i++) if(x[i]<0) x[i]=0; }
  else if(k==2){ for(;i+4<=n;i+=4){ v128_t v=L(x+i); S(x+i,wasm_f32x4_mul(v,wasm_f32x4_mul(s,wasm_f32x4_pmin(six,wasm_f32x4_pmax(z,wasm_f32x4_add(v,th)))))); } for(;i<n;i++){ f32 t=x[i]+3; t=t<0?0:t>6?6:t; x[i]*=t/6; } }
  else if(k==3){ for(;i<n;i++){ f32 t=x[i]+3; x[i]=(t<0?0:t>6?6:t)/6; } }
}
#define T 64
static f32 tile[1024*T] __attribute__((aligned(16)));
static f32 ob[4*T] __attribute__((aligned(16)));
/* pointwise conv. w: [co/4][ci][4] interleaved from plain [co][ci] at load time by `packpw` */
EXPORT("packpw") void packpw(const f32*w,f32*o,i32 co,i32 ci){ for(i32 g=0;g<co;g+=4) for(i32 i=0;i<ci;i++) for(i32 k=0;k<4;k++) *o++=(g+k<co)?w[(g+k)*ci+i]:0; }
static void pw(const f32*in,f32*out,i32 ci,i32 co,i32 hw,const f32*w,const f32*b){
  for(i32 t0=0;t0<hw;t0+=T){
    i32 n=hw-t0<T?hw-t0:T, m=(n+7)&~7;
    for(i32 c=0;c<ci;c++){ const f32*s=in+c*hw+t0; f32*d=tile+c*T; for(i32 i=0;i<n;i++) d[i]=s[i]; for(i32 i=n;i<m;i++) d[i]=0; }
    for(i32 g=0;g<co;g+=4){
      const f32*wg=w+(long)(g/4)*ci*4; f32 b4[4]; for(i32 k=0;k<4;k++) b4[k]=g+k<co?b[g+k]:0;
      for(i32 t=0;t<m;t+=8){
        v128_t a0=SP(b4),a1=a0,c0=SP(b4+1),c1=c0,d0=SP(b4+2),d1=d0,e0=SP(b4+3),e1=e0; const f32*x=tile+t,*p=wg;
        for(i32 c=0;c<ci;c++,x+=T,p+=4){ v128_t u=L(x),v=L(x+4),q=SP(p); a0=MA(a0,u,q);a1=MA(a1,v,q); q=SP(p+1); c0=MA(c0,u,q);c1=MA(c1,v,q); q=SP(p+2); d0=MA(d0,u,q);d1=MA(d1,v,q); q=SP(p+3); e0=MA(e0,u,q);e1=MA(e1,v,q); }
        S(ob+t,a0);S(ob+t+4,a1);S(ob+T+t,c0);S(ob+T+t+4,c1);S(ob+2*T+t,d0);S(ob+2*T+t+4,d1);S(ob+3*T+t,e0);S(ob+3*T+t+4,e1);
      }
      for(i32 k=0;k<4&&g+k<co;k++){ f32*d=out+(g+k)*hw+t0,*s=ob+k*T; for(i32 i=0;i<n;i++) d[i]=s[i]; }
    }
  }
}
/* one input plane * one k×k kernel, accumulated into out. pad = k/2 */
static void plane(const f32*in,f32*out,i32 h,i32 w,i32 k,i32 st,const f32*ker){
  i32 p=k/2, oh=(h+st-1)/st, ow=(w+st-1)/st;
  for(i32 y=0;y<oh;y++) for(i32 ky=0;ky<k;ky++){
    i32 sy=y*st+ky-p; if(sy<0||sy>=h) continue; const f32*r=in+sy*w,*kr=ker+ky*k; f32*o=out+y*ow; i32 x=0;
    #define EDGE(X) { f32 a=0; for(i32 kx=0;kx<k;kx++){ i32 sx=(X)*st+kx-p; if(sx>=0&&sx<w) a+=r[sx]*kr[kx]; } o[X]+=a; }
    for(;x<ow&&x*st-p<0;x++) EDGE(x)
    if(st==1) for(;x+4<=ow&&x+4+k-1-p<=w;x+=4){ v128_t a=L(o+x); for(i32 kx=0;kx<k;kx++) a=MA(a,L(r+x+kx-p),SP(kr+kx)); S(o+x,a); }
    else for(;x+4<=ow&&2*x+8+k-1-p<=w;x+=4){ v128_t a=L(o+x); for(i32 kx=0;kx<k;kx++){ const f32*q=r+2*x+kx-p; a=MA(a,wasm_i32x4_shuffle(L(q),L(q+4),0,2,4,6),SP(kr+kx)); } S(o+x,a); }
    for(;x<ow;x++) EDGE(x)
  }
}
static void fill(f32*x,i32 n,f32 v){ v128_t q=wasm_f32x4_splat(v); i32 i=0; for(;i+4<=n;i+=4) S(x+i,q); for(;i<n;i++) x[i]=v; }
static void up2(const f32*in,f32*out,i32 c,i32 h,i32 w){
  for(;c--;in+=h*w) for(i32 y=0;y<2*h;y++){
    i32 y0=(y-1)>>1,y1=y0+1; f32 fy=(y&1)?.25f:.75f; if(y0<0)y0=0; if(y1>=h)y1=h-1; const f32*a=in+y0*w,*b=in+y1*w; f32 pv=a[0]*(1-fy)+b[0]*fy; out[0]=pv;
    for(i32 x=1;x<w;x++){ f32 v=a[x]*(1-fy)+b[x]*fy; out[2*x-1]=.75f*pv+.25f*v; out[2*x]=.25f*pv+.75f*v; pv=v; }
    out[2*w-1]=pv; out+=2*w;
  }
}
/* ops: 1 conv(k>1,dense) 2 pointwise 3 depthwise 4 act 5 se 6 add 7 concat 8 up2 9 linear 10 meanpool */
EXPORT("run") void run(f32*base,const i32*p,i32 n){
  for(;n--;p+=12){ const f32*in=base+p[1]; f32*out=base+p[3]; i32 ci=p[4],co=p[5],h=p[6],w=p[7],k=p[8],st=p[9]; const f32*W=base+p[10],*B=base+p[11];
    switch(p[0]){
      case 1:{ i32 oh=(h+st-1)/st,ow=(w+st-1)/st; for(i32 o=0;o<co;o++){ fill(out+o*oh*ow,oh*ow,B[o]); for(i32 c=0;c<ci;c++) plane(in+c*h*w,out+o*oh*ow,h,w,k,st,W+(o*ci+c)*k*k); } } break;
      case 2: pw(in,out,ci,co,h*w,W,B); break;
      case 3:{ i32 oh=(h+st-1)/st,ow=(w+st-1)/st; for(i32 o=0;o<co;o++){ fill(out+o*oh*ow,oh*ow,B[o]); plane(in+o*h*w,out+o*oh*ow,h,w,k,st,W+o*k*k); } } break;
      case 4: act(out,ci*h*w,k); break;
      case 5:{ /* squeeze-excite in place; k = squeeze width; W: fc1[k][ci], fc1 bias[k], fc2[ci][k], fc2 bias[ci] */
        f32 m[1024],q[512]; for(i32 c=0;c<ci;c++){ f32 s=0; const f32*x=out+c*h*w; v128_t a=wasm_f32x4_const_splat(0); i32 i=0; for(;i+4<=h*w;i+=4) a=wasm_f32x4_add(a,L(x+i)); s=wasm_f32x4_extract_lane(a,0)+wasm_f32x4_extract_lane(a,1)+wasm_f32x4_extract_lane(a,2)+wasm_f32x4_extract_lane(a,3); for(;i<h*w;i++) s+=x[i]; m[c]=s/(h*w); }
        const f32*w1=W,*b1=W+k*ci,*w2=b1+k,*b2=w2+ci*k;
        for(i32 r=0;r<k;r++){ f32 s=b1[r]; for(i32 c=0;c<ci;c++) s+=w1[r*ci+c]*m[c]; q[r]=s<0?0:s; }
        for(i32 c=0;c<ci;c++){ f32 s=b2[c]; for(i32 r=0;r<k;r++) s+=w2[c*k+r]*q[r]; s=(s+3)/6; s=s<0?0:s>1?1:s; f32*x=out+c*h*w; v128_t sv=wasm_f32x4_splat(s); i32 i=0; for(;i+4<=h*w;i+=4) S(x+i,wasm_f32x4_mul(sv,L(x+i))); for(;i<h*w;i++) x[i]*=s; } } break;
      case 6:{ const f32*b=base+p[2]; i32 N=ci*h*w,i=0; for(;i+4<=N;i+=4) S(out+i,wasm_f32x4_add(L(in+i),L(b+i))); for(;i<N;i++) out[i]=in[i]+b[i]; } break;
      case 7:{ const f32*b=base+p[2]; i32 A=ci*h*w,C=co*h*w; __builtin_memmove(out,in,A*4); __builtin_memmove(out+A,b,C*4); } break;
      case 8: up2(in,out,ci,h,w); break;
      case 9: for(i32 o=0;o<co;o++){ f32 s=B[o]; for(i32 c=0;c<ci;c++) s+=W[o*ci+c]*in[c]; out[o]=s; } break;
      case 10: for(i32 c=0;c<ci;c++){ f32 s=0; for(i32 i=0;i<h*w;i++) s+=in[c*h*w+i]; out[c]=s/(h*w); } break;
    } }
}
