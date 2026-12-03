"""Exact relative ordered-support fields plus learned sorted-shape RVQ.

Decoder receives only integer fields, fixed pool size K, and frozen codebooks.
The positive count is INSIDE the token. No raw weights, IDs or residual sidecar.
"""
import math
import json
from pathlib import Path
import numpy as np
from shape_rvq import encode_shapes, decode_shapes

RADIX = 65536

def permutation_count(d, s):
    return math.factorial(d) // math.factorial(d-s)

def rank_order(order, d):
    available = list(range(d)); rank = 0
    for value in order:
        index = available.index(int(value))
        rank = rank*len(available)+index
        available.pop(index)
    return rank

def unrank_order(rank, d, s):
    if not isinstance(rank, int) or not 0 <= rank < permutation_count(d,s):
        raise ValueError('INVALID_ORDERED_SUPPORT_RANK')
    digits = [0]*s
    for j in reversed(range(s)):
        rank, digits[j] = divmod(rank, d-j)
    available=list(range(d))
    return [available.pop(index) for index in digits]

def metadata_fields(d, s):
    bits=(permutation_count(d,s)-1).bit_length()
    return (bits+15)//16

def split_rank(rank, d, s):
    result=[]
    for _ in range(metadata_fields(d,s)):
        rank, field=divmod(rank,RADIX);result.append(field)
    if rank:raise ValueError('RANK_OVERFLOW')
    return result

def pack(order,d,shape_codes):
    s=len(order)
    return [s]+split_rank(rank_order(order,d),d,s)+[int(x) for x in shape_codes]

class JointCodec:
    def __init__(self, selection, books):
        self.selection={int(s):v for s,v in selection.items()};self.books=books

    @classmethod
    def load(cls, folder):
        folder=Path(folder);selection=json.loads((folder/'selection.json').read_text())['by_s']
        books={}
        for s,v in selection.items():
            if int(s)>1:
                books[int(s)]=np.load(folder/v['codebook_file'],allow_pickle=False)[:v['stages']]
        return cls(selection,books)

    def encode(self, w):
        w=np.asarray(w,dtype=np.float64)
        if w.ndim!=1 or not 1<=len(w)<=20 or not np.isfinite(w).all() or (w<0).any() or abs(w.sum()-1)>1e-8:
            raise ValueError('INVALID_FULL_LOCAL_PORTFOLIO')
        positive=np.flatnonzero(w>0)
        order=positive[np.lexsort((positive,-w[positive]))];s=len(order)
        if s==1:codes=[]
        else:
            v=self.selection[s]
            codes=encode_shapes(w[order][None],self.books[s],transform=v['transform'])[0]
        return pack(order,len(w),codes)

    def parse(self, token, k):
        if not isinstance(k,(int,np.integer)) or not 0<=int(k)<=19:raise ValueError('INVALID_POOL_SIZE')
        if not isinstance(token,(list,tuple)) or any(not isinstance(x,(int,np.integer)) or isinstance(x,(bool,np.bool_)) for x in token):
            raise ValueError('INTEGER_TOKEN_REQUIRED')
        d=int(k)+1
        if not token or not 1<=int(token[0])<=d:raise ValueError('INVALID_COUNT_FIELD')
        s=int(token[0]);n=metadata_fields(d,s);v=self.selection[s];stages=v['stages']
        if len(token)!=1+n+stages:raise ValueError('TOKEN_LENGTH_MISMATCH')
        rank=0
        for j,field in enumerate(token[1:1+n]):
            if not 0<=field<RADIX:raise ValueError('METADATA_FIELD_RANGE')
            rank+=int(field)*(RADIX**j)
        order=unrank_order(rank,d,s)
        codes=np.asarray(token[1+n:],dtype=np.int64)
        if (codes<0).any() or (codes>=256).any():raise ValueError('SHAPE_CODE_RANGE')
        return order,codes

    def decode(self,token,k):
        order,codes=self.parse(token,k);s=len(order)
        if s==1:values=np.ones(1,dtype=np.float64)
        else:values=decode_shapes(codes[None],self.books[s],transform=self.selection[s]['transform'])[0]
        out=np.zeros(k+1,dtype=np.float64);out[order]=values
        return out

    def bits(self,k,s):
        # Fixed width for count in 1..D; rank last field uses only legal high bits.
        return (k).bit_length()+(permutation_count(k+1,s)-1).bit_length()+8*self.selection[s]['stages']

    def roundtrip_many(self,rows):
        tokens=[None]*len(rows);pred=[None]*len(rows);groups={}
        for i,r in enumerate(rows):
            w=np.asarray(r['weights'],dtype=np.float64)
            if len(w)!=r['pool_size']+1 or not np.isfinite(w).all() or (w<0).any() or abs(w.sum()-1)>1e-8:
                raise ValueError('INVALID_EVALUATION_ROW')
            positive=np.flatnonzero(w>0);order=positive[np.lexsort((positive,-w[positive]))]
            groups.setdefault(len(order),[]).append((i,order,w[order]))
        for s,items in groups.items():
            shapes=np.stack([item[2] for item in items]);v=self.selection[s]
            codes=np.zeros((len(items),0),dtype=np.int64) if s==1 else encode_shapes(shapes,self.books[s],transform=v['transform'])
            # Parse serialized tokens anew before decoding; do not reuse GT support.
            parsed=[];parsed_codes=[]
            for j,(i,order,_) in enumerate(items):
                k=rows[i]['pool_size'];tokens[i]=pack(order,k+1,codes[j])
                decoded_order,decoded_code=self.parse(tokens[i],k);parsed.append(decoded_order);parsed_codes.append(decoded_code)
            values=np.ones((len(items),1)) if s==1 else decode_shapes(np.stack(parsed_codes),self.books[s],transform=v['transform'])
            for j,(i,_,_) in enumerate(items):
                w=np.zeros(rows[i]['pool_size']+1);w[parsed[j]]=values[j];pred[i]=w
        return tokens,pred
