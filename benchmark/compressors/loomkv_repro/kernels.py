"""Original Triton implementation of the two-level BF16 reproduction format."""
import triton
import triton.language as tl

@triton.jit
def _count(X,LUT,Counts,N:tl.constexpr):
    tile=tl.program_id(0);i=tile*256+tl.arange(0,256)
    high=tl.load(X+2*i+1,i<N,other=0).to(tl.int32)
    code=tl.load(LUT+high).to(tl.int32)
    first=(code>=8)&(i<N);rare=(code==15)&(i<N)
    e=tl.sum(first.to(tl.int32),0);r=tl.sum(rare.to(tl.int32),0)
    tl.store(Counts+tile*2,((e+7)//8)*3);tl.store(Counts+tile*2+1,r)

@triton.jit
def _compact(X,LUT,Prefix,Out,Words,N:tl.constexpr,T:tl.constexpr):
    tile=tl.program_id(0);lane=tl.arange(0,256);i=tile*256+lane
    high=tl.load(X+2*i+1,i<N,other=0).to(tl.int32);low=tl.load(X+2*i,i<N,other=0)
    code=tl.load(LUT+high).to(tl.int32);p=tl.where((code<7)&(i<N),code,tl.where(i<N,7,0))
    first=(code>=8)&(i<N);rare=(code==15)&(i<N)
    s=tl.load(Prefix+tile*2);r=tl.load(Prefix+tile*2+1)
    st=tl.load(Prefix+T*2);rt=tl.load(Prefix+T*2+1)
    primary=(N+3)//4*4;secondary=primary+96*T;raw=(secondary+st+3)//4*4;index=(raw+rt+3)//4*4
    tl.store(Out+i,low,i<N)
    # Eight primary symbols form one 24-bit word; each lane group owns its bytes.
    codes=tl.reshape(p,(32,8));shift=tl.arange(0,8)*3
    packed=tl.sum(codes<<shift[None,:],1).to(tl.uint32);group=tl.arange(0,32)
    tl.store(Out+primary+96*tile+3*group,packed&255)
    tl.store(Out+primary+96*tile+3*group+1,(packed>>8)&255)
    tl.store(Out+primary+96*tile+3*group+2,(packed>>16)&255)
    rank=tl.cumsum(first.to(tl.int32),0)-1
    second=tl.where(code<15,code-8,7).to(tl.uint32)
    bit=s*8+rank*3;word=bit//32;offset=bit%32
    tl.atomic_or(Words+secondary//4+word,second<<offset,first,sem='relaxed')
    tl.atomic_or(Words+secondary//4+word+1,second>>(32-offset),first&(offset>29),sem='relaxed')
    rr=tl.cumsum(rare.to(tl.int32),0)-1
    tl.store(Out+raw+r+rr,high,rare)
    # Grouped tile index: two bases followed by seven packed relative offsets.
    g=tile//8;k=tile%8;gs=tl.load(Prefix+g*16);gr=tl.load(Prefix+g*16+1)
    if k==0:
        tl.store(Words+index//4+g*9,s.to(tl.uint32));tl.store(Words+index//4+g*9+1,r.to(tl.uint32))
    else:
        tl.store(Words+index//4+g*9+1+k,((s-gs)|((r-gr)<<16)).to(tl.uint32))

@triton.jit
def _decode(Data,Meta,Books,Frames,Tiles,Out):
    program=tl.program_id(0);f=tl.load(Frames+program);tile=tl.load(Tiles+program)
    n=tl.load(Meta+f*11);base=tl.load(Meta+f*11+1);primary=tl.load(Meta+f*11+2)
    secondary=tl.load(Meta+f*11+3);rare=tl.load(Meta+f*11+4);index=tl.load(Meta+f*11+5)
    raw_mode=tl.load(Meta+f*11+6);output=tl.load(Meta+f*11+7)
    sec_size=tl.load(Meta+f*11+8);rare_size=tl.load(Meta+f*11+9)
    lane=tl.arange(0,256);i=tile*256+lane;valid=i<n
    if raw_mode:
        lo=tl.load(Data+base+2*i,valid,other=0);hi=tl.load(Data+base+2*i+1,valid,other=0)
    else:
        lo=tl.load(Data+base+i,valid,other=0)
        pos=lane*3;shift=pos%8;offset=primary+96*tile+pos//8
        a=tl.load(Data+offset).to(tl.int32)
        b=tl.load(Data+offset+1,(pos//8+1)<96,other=0).to(tl.int32)
        p=((a|(b<<8))>>shift)&7;first=(p==7)&valid
        idx=(Data+index).to(tl.pointer_type(tl.uint32));g=tile//8;k=tile%8
        s=tl.load(idx+g*9).to(tl.int64);r=tl.load(idx+g*9+1).to(tl.int64)
        if k!=0:
            relative=tl.load(idx+g*9+1+k);s+=relative&65535;r+=relative>>16
        rank=tl.cumsum(first.to(tl.int32),0)-1;bit=rank*3
        so=s+bit//8;ss=bit%8
        a=tl.load(Data+secondary+so,first&(so>=0)&(so<sec_size),other=0).to(tl.int32)
        b=tl.load(Data+secondary+so+1,first&(so+1<sec_size),other=0).to(tl.int32)
        second=((a|(b<<8))>>ss)&7;escape=first&(second==7)
        rr=tl.cumsum(escape.to(tl.int32),0)-1;ro=r+rr
        raw=tl.load(Data+rare+ro,escape&(ro>=0)&(ro<rare_size),other=0)
        hp=tl.load(Books+f*16+p,valid,other=0)
        hs=tl.load(Books+f*16+8+second,first,other=0)
        hi=tl.where(first,tl.where(escape,raw,hs),hp)
    tl.store(Out+output+2*i,lo,valid);tl.store(Out+output+2*i+1,hi,valid)
