// This adapter reads the original payload. tools/fitq_index.py verifies the
// checkpoint and translates its JSON tensor names to the engine namespace.
struct FitReader {
    struct Rec {
        int n,k,bits,ri,ro;
        float unit,centre;
        int64_t data,sc,si,so;
    };
    std::ifstream file;
    std::unordered_map<std::string,Rec> index;
    float * scratch = nullptr;
    size_t uploaded = 0;

    bool open(const std::string &path, std::string &err) {
        file.open(path, std::ios::binary | std::ios::ate);
        std::ifstream idx(path+".g4idx");
        std::string tag, key;
        int64_t len;
        if (!(idx >> tag >> len) || tag!="G4FITQ1" || !file || file.tellg()!=len) {
            err="Invalid FITQ file or index. Run python tools/fitq_index.py <model.fitq>";
            return false;
        }
        Rec a;
        while (idx >> key >> a.n >> a.k >> a.bits >> a.ri >> a.ro >> a.unit >> a.centre
                   >> a.data >> a.sc >> a.si >> a.so) {
            if (a.n<=0 || a.n>262144 || a.k<=0 || a.k>21504 || a.ri<=0 || a.ri>8192 ||
                (a.ri & (a.ri-1)) || (a.ro!=128 && a.ro!=1) ||
                !index.emplace(key,a).second) {
                err="Bad FITQ index entry: "+key; return false;
            }
        }
        return true;
    }
    bool check_shapes(const GGUFFile &gguf,std::string &err) {
        if (index.size()!=833) {err="Unexpected FITQ tensor count";return false;}
        for (const auto &[name,a]:index) {
            auto ti=gguf.find_tensor(name);
            if (!ti && name=="output.weight") ti=gguf.find_tensor("token_embd.weight");
            bool shape=ti && (a.bits ? (ti->ne[0]==a.k && ti->ne[1]==a.n)
                                    : (ti->ne[0]==a.n && a.k==1));
            if (!shape || (a.bits && a.bits!=9 && a.ri!=256 && a.ri!=512 &&
                           a.ri!=4096 && a.ri!=8192)) {
                err="FITQ/GGUF layout mismatch: "+name; return false;
            }
        }
        for(int i=0;i<60;i++) {
            auto base="blk."+std::to_string(i)+".";
            auto shared=[&](std::string a,std::string b) {
                auto x=index.find(base+a+".weight"),y=index.find(base+b+".weight");
                return x!=index.end() && y!=index.end() && x->second.si==y->second.si &&
                    x->second.ri==y->second.ri && x->second.k==y->second.k;
            };
            if (!shared("attn_q","attn_k") || !shared("ffn_gate","ffn_up") ||
                (index.count(base+"attn_v.weight") && !shared("attn_q","attn_v"))) {
                err="Inconsistent FITQ input rotation at "+base;return false;
            }
        }
        return true;
    }
    bool read(int64_t off,void *dst,size_t size) {
        return bool(file.seekg(off).read((char*)dst,size));
    }
    bool vec(const std::string &name,float *&dst,std::string &err) {
        auto a=index[name];
        std::vector<uint16_t> raw(a.n);
        if (!a.n || a.bits || !read(a.data,raw.data(),2*a.n)) {
            err="Missing FITQ vector: "+name; return false;
        }
        std::vector<float> v(a.n);
        for(int i=0;i<a.n;i++){
            uint32_t u=uint32_t(raw[i])<<16;
            std::memcpy(&v[i],&u,4);
        }
        G4_HIP_CHECK(hipMalloc((void**)&dst,4*a.n),err);
        G4_HIP_CHECK(hipMemcpy(dst,v.data(),4*a.n,hipMemcpyHostToDevice),err);
        uploaded+=4*a.n;
        return true;
    }
    bool matrix(const std::string &name,int start,int count,bool col,DevWeight &w,std::string &err) {
        auto a=index[name];
        int r=col?0:start, c=col?start:0;
        int N=col?a.n:count, K=col?count:a.k, b=a.bits;
        if(!a.n || !(b==4||b==5||b==6||b==8||b==9) ||
           r+N>a.n || c+K>a.k || (r|c|N|K)&31 || c%a.ri || K%a.ri ||
           r%a.ro || N%a.ro || K>16384 || (b<=6 && a.ro!=128)) {
            err="Incompatible FITQ shard: "+name; return false;
        }
        size_t bytes=size_t(N)*K*(b==9?8:b)/8;
        std::vector<uint8_t> buf(bytes+2*N+K/8+N/8);
        auto data=buf.data();
        auto scales=data+bytes;
        auto si=scales+2*N;
        auto so=si+K/8;
        bool ok=read(a.sc+2*r,scales,2*N);
        if (a.si) ok=ok && read(a.si+c/8,si,K/8);
        if (a.so) ok=ok && read(a.so+r/8,so,N/8);
        if(col) {
            size_t stride=2ull*a.k*b;
            std::vector<uint8_t> all(stride*(N/16));
            ok=ok && read(a.data,all.data(),all.size());
            for(int i=0;i<N/16;i++)
                std::memcpy(data+i*2*K*b,all.data()+i*stride+2*c*b,2*K*b);
        } else ok=ok && read(a.data+size_t(r)*(bytes/N),data,bytes);
        if(!ok){err="Short FITQ read: "+name;return false;}
        w.rows=N; w.cols=K;
        if(b==9) {
            // Lossless int8row -> Q8_0, repeat the same fp16 scale every 32 columns.
            std::vector<uint8_t> q(bytes/32*34);
            for(size_t i=0;i<bytes/32;i++) {
                auto dst=q.data()+34*i;
                std::memcpy(dst,scales+2*(i/(K/32)),2);
                for(int j=0;j<32;j++) dst[2+j]=data[i*32+j]^128;
            }
            buf.swap(q);
            w.type=GGMLType::Q8_0;
        }
        w.nbytes=buf.size();
        // Only the selected rows are read on each forward. Both target and
        // MTP can directly access the same pinned embedding on this rank.
        const char *host=std::getenv("G4_FITQ_HOST_EMBED");
        if(b==9 && (!host || std::atoi(host)!=0)) {
            if(hipHostMalloc(&w.fit_host,w.nbytes,hipHostMallocMapped)==hipSuccess) {
                if(hipHostGetDevicePointer(&w.ptr,w.fit_host,0)==hipSuccess) {
                    std::memcpy(w.fit_host,buf.data(),w.nbytes);
                    std::fprintf(stderr,"[g4] FITQ mapped embedding %.2f MiB\n",w.nbytes/1048576.0);
                    return true;
                }
                (void)hipHostFree(w.fit_host);
            }
            w.fit_host=nullptr;
            w.ptr=nullptr;
            (void)hipGetLastError();
        }
        G4_HIP_CHECK(hipMalloc(&w.ptr,w.nbytes),err);
        G4_HIP_CHECK(hipMemcpy(w.ptr,buf.data(),w.nbytes,hipMemcpyHostToDevice),err);
        if(b!=9) {
            auto p=(uint8_t*)w.ptr+bytes;
            w.fit={b,a.ri,a.ro,a.unit,a.centre,(uint16_t*)p,p+2*N,p+2*N+K/8,scratch};
        }
        uploaded+=w.nbytes;
        return true;
    }
};

// Native FITQ 1.0 t4/t5/t6. Layout and constants from Morrowmake/fitq FORMAT.md
// sections 5-7 (Copyright 2026 Morrowmake, Apache-2.0 reference decoder).
// Each lane expands a row of a 16x16 tile. The coarse ring wraps at row 0.
using Fit4 = unsigned __attribute__((ext_vector_type(4)));
using Fit2 = int __attribute__((ext_vector_type(2)));
using Fit8 = int __attribute__((ext_vector_type(8)));

template<int B>
__device__ __forceinline__ Fit4 fit_decode(const unsigned *p,int row) {
    unsigned prev=p[(row+15)&15], cur=p[row];
    const unsigned *f=p+16;
    Fit4 fine;
    if constexpr(B==4) {
        unsigned u=f[row];
        fine=Fit4{u,u>>2,u>>4,u>>6}&0x03030303u;
    } else if constexpr(B==5) {
        auto g=f+3*(row>>1);
        unsigned a=g[0],b=g[1],c=g[2];
        if(row&1) fine=Fit4{c,c>>3,((a>>6)&0x03030303u)|((b>>4)&0x04040404u),
                                  ((b>>7)&0x01010101u)|((c>>5)&0x06060606u)};
        else fine=Fit4{a,a>>3,b,b>>3};
        fine &= 0x07070707u;
    } else {
        unsigned u=f[2*row],v=f[2*row+1];
        fine=Fit4{u,u>>4,v,v>>4}&0x0f0f0f0fu;
    }
    Fit4 x={(prev<<8)|(cur>>24),(prev<<16)|(cur>>16),(prev<<24)|(cur>>8),cur};
    Fit4 a=x*Fit4{0xA4B0A0D3u,0x56A38BFBu,0x67BC822Du,0xED744423u};
    Fit4 b=x*Fit4{0xCA260199u,0xE0A3BAE7u,0x30541CA5u,0x6764AA37u};
    Fit4 coarse=(a&0x0f0f0f0fu)+((a>>4)&0x0f0f0f0fu)+(b&0x0f0f0f0fu);
    return coarse*(B==4?1u:4u)+fine*(B==4?4u:B==5?7u:3u);
}

__device__ inline float fit_sign(const unsigned char *s,int i) {
    return (s[i>>3]>>(i&7))&1 ? -1.f:1.f;
}

// Five low butterfly stages stay within wave32. The next stages exchange
// values across waves through LDS. The highest bits index local registers.
template<bool OUT,int BS,int T>
__global__ void fit_had(const float *x,float *y,const unsigned char *s,int width) {
    constexpr int R=BS/T;
    __shared__ float v[BS];
    float reg[R];
    int t=threadIdx.x,start=blockIdx.x*BS,off=start%width;
    #pragma unroll
    for(int j=0;j<R;j++) {
        int l=j*T+t;
        float a=x[start+l]*(OUT?1.f:fit_sign(s,off+l));
        #pragma unroll
        for(int d=1;d<32;d*=2) {
            float b=__shfl_xor(a,d,32);
            a=(t&d)?b-a:a+b;
        }
        reg[j]=a;
    }
    if constexpr(T>32) {
        #pragma unroll
        for(int j=0;j<R;j++) v[j*T+t]=reg[j];
        __syncthreads();
        #pragma unroll
        for(int gap=32;gap<T;gap*=2) {
            for(int j=t;j<BS/2;j+=T) {
                int k=j+(j&~(gap-1));
                float a=v[k],b=v[k+gap];
                v[k]=a+b; v[k+gap]=a-b;
            }
            __syncthreads();
        }
        #pragma unroll
        for(int j=0;j<R;j++) reg[j]=v[j*T+t];
    }
    #pragma unroll
    for(int gap=1;gap<R;gap*=2) {
        #pragma unroll
        for(int j=0;j<R;j++) if(!(j&gap)) {
            float a=reg[j],b=reg[j+gap];
            reg[j]=a+b; reg[j+gap]=a-b;
        }
    }
    #pragma unroll
    for(int j=0;j<R;j++) {
        int l=j*T+t;
        y[start+l]=reg[j]*rsqrtf(float(BS))*(OUT?fit_sign(s,off+l):1.f);
    }
}

// One scale per local token. Store the signed input sum for centre correction.
// Register-local reductions within each wave, LDS only between waves.
__global__ void fit_quant(const float *x,signed char *q,float2 *meta,int K) {
    __shared__ float peaks[8];
    __shared__ int sums[8];
    int m=blockIdx.x,t=threadIdx.x,lane=t&31;
    float peak=1.e-8f;
    x+=m*K; q+=m*K;
    auto v=(const float4*)x;
    for(int i=t;i<K/4;i+=256) {
        float4 z=v[i];
        peak=fmaxf(peak,fmaxf(fmaxf(fabsf(z.x),fabsf(z.y)),fmaxf(fabsf(z.z),fabsf(z.w))));
    }
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    if(!lane) peaks[t/32]=peak;
    __syncthreads();
    peak=peaks[lane&7];
    for(int d=4;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    float inv=127.f/peak;
    int sum=0;
    for(int i=t;i<K/4;i+=256) {
        float4 z=v[i];
        int a=__float2int_rn(z.x*inv),b=__float2int_rn(z.y*inv);
        int c=__float2int_rn(z.z*inv),d=__float2int_rn(z.w*inv);
        ((char4*)q)[i]=make_char4(a,b,c,d);
        sum+=a+b+c+d;
    }
    for(int d=16;d;d/=2) sum+=__shfl_down(sum,d,32);
    if(!lane) sums[t/32]=sum;
    __syncthreads();
    if(!t) {
        int total=0;
        for(int j=0;j<8;j++) total+=sums[j];
        meta[m]=make_float2(peak/127.f,float(total));
    }
}

__device__ inline float fit_result(int dot,float2 meta,FitMeta w,int n) {
    return (float(dot)-meta.y*w.centre)*(meta.x*w.unit*fp16_to_fp32(w.scales[n]));
}

template<int B,int M>
__global__ void fit_mv(const unsigned *p,const Fit4 *x,const float2 *meta,float *y,FitMeta w,int K,int N) {
    int tid=threadIdx.x,row=tid%16,lane=tid/16,n=blockIdx.x*16+row;
    int acc[M]={};
    __shared__ int partial[M][256];
    #pragma unroll 2
    for(int k=lane;k<K/16;k+=16) {
        Fit4 vals=fit_decode<B>(p+(blockIdx.x*(K/16)+k)*(8*B),row);
        #pragma unroll
        for(int m=0;m<M;m++) {
            Fit4 act=x[m*(K/16)+k];
            #pragma unroll
            for(int i=0;i<4;i++) {
#ifdef __HIP_DEVICE_COMPILE__
                acc[m]=__builtin_amdgcn_sudot4(false,vals[i],true,act[i],acc[m],false);
#endif
            }
        }
    }
    #pragma unroll
    for(int m=0;m<M;m++) partial[m][tid]=acc[m];
    __syncthreads();
    if(tid<16) {
        for(int m=0;m<M;m++) {
            int sum=0;
            #pragma unroll
            for(int j=0;j<16;j++) sum+=partial[m][j*16+tid];
            y[m*N+n]=fit_result(sum,meta[m],w,n);
        }
    }
}

// Stage rotated int8 in [K/16, M, 16] so both WMMA half-waves read adjacent
// lanes. Reuse the float rotation buffer once quantization has finished.
__global__ void fit_pack(const Fit4 *src,Fit4 *dst,int tiles,int M) {
    __shared__ Fit4 sm[16][17];
    int a=threadIdx.x%16,b=threadIdx.x/16;
    int k=blockIdx.x*16,m=blockIdx.y*16;
    if(m+b<M) sm[b][a]=src[(m+b)*tiles+k+a];
    __syncthreads();
    if(m+a<M) dst[(k+b)*M+m+a]=sm[a][b];
}

template<int B,int TM,int TN>
__global__ void fit_mm(const unsigned *p,const Fit2 *x,const float2 *meta,float *y,FitMeta w,int K,int N,int M) {
    int i=threadIdx.x&15,h=threadIdx.x>>4,n=blockIdx.x*TN*16+i,m0=blockIdx.y*TM*16;
    Fit8 acc[TM][TN]={};
    #pragma unroll 2
    for(int k=0;k<K/16;k++) {
        Fit2 weight[TN],act[TM];
        #pragma unroll
        for(int j=0;j<TM;j++) {
            int m=m0+16*j+i;
            act[j]=x[(k*M+(m<M?m:0))*2+h];
        }
        #pragma unroll
        for(int c=0;c<TN;c++) {
            if constexpr(B==8) weight[c]=((const Fit2*)p)[(n+c*16)*(K/8)+k*2+h];
            else {
                Fit4 a=fit_decode<B>(p+((blockIdx.x*TN+c)*(K/16)+k)*(8*B),i);
                weight[c]=Fit2{(int)a[2*h],(int)a[2*h+1]};
            }
        }
        #pragma unroll
        for(int j=0;j<TM;j++) {
            #pragma unroll
            for(int c=0;c<TN;c++) {
#ifdef __HIP_DEVICE_COMPILE__
                acc[j][c]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true,act[j],false,weight[c],acc[j][c],false);
#endif
            }
        }
    }
    #pragma unroll
    for(int j=0;j<TM;j++) {
        #pragma unroll
        for(int l=0;l<8;l++) {
            int m=m0+j*16+h*8+l;
            if(m<M) {
                #pragma unroll
                for(int c=0;c<TN;c++) y[m*N+n+c*16]=fit_result(acc[j][c][l],meta[m],w,n+c*16);
            }
        }
    }
}

template<int M>
__global__ void fit_head(const Fit4 *p,const Fit4 *x,const float2 *meta,float *y,FitMeta w,int K,int N) {
    int n=blockIdx.x*4+threadIdx.x/32,t=threadIdx.x%32;
    int acc[M]={};
    for(int k=t;k<K/16;k+=32) {
        Fit4 vals=p[n*(K/16)+k];
        #pragma unroll
        for(int m=0;m<M;m++) {
            Fit4 act=x[m*(K/16)+k];
            #pragma unroll
            for(int i=0;i<4;i++) {
#ifdef __HIP_DEVICE_COMPILE__
                acc[m]=__builtin_amdgcn_sudot4(false,vals[i],true,act[i],acc[m],false);
#endif
            }
        }
    }
    for(int m=0;m<M;m++) {
        for(int i=16;i;i/=2) acc[m]+=__shfl_down(acc[m],i,32);
        if(!t) y[m*N+n]=fit_result(acc[m],meta[m],w,n);
    }
}

template<int B>
void fit_launch(hipStream_t st,const DevWeight &W,const Fit4 *q,const float2 *meta,float *y,int M) {
    int K=W.cols,N=W.rows;
    const auto p=(const unsigned*)W.ptr;
    auto mv=[&](auto size) {
        constexpr int m=decltype(size)::value;
        if constexpr(B==8) fit_head<m><<<N/4,128,0,st>>>((const Fit4*)p,q,meta,y,W.fit,K,N);
        else fit_mv<B,m><<<N/16,256,0,st>>>(p,q,meta,y,W.fit,K,N);
    };
    if(M==1) mv(std::integral_constant<int,1>{});
    else if(M==2) mv(std::integral_constant<int,2>{});
    else if(M==3) mv(std::integral_constant<int,3>{});
    else if(M==4) mv(std::integral_constant<int,4>{});
    else {
        // Avoid computing a full 128-row tile on short prompts and 64-row logits.
        auto mm=[&](auto rows) {
            constexpr int TM=decltype(rows)::value;
            fit_mm<B,TM,1><<<dim3(N/16,(M+TM*16-1)/(TM*16)),32,0,st>>>(
                p,(const Fit2*)W.fit.tmp,meta,y,W.fit,K,N,M);
        };
        if (M<=16) mm(std::integral_constant<int,1>{});
        else if (M<=32) mm(std::integral_constant<int,2>{});
        else if (M<=64) mm(std::integral_constant<int,4>{});
        else mm(std::integral_constant<int,8>{});
    }
}

void fit_linear(hipStream_t st,const DevWeight &W,const float *x,float *y,int M) {
    auto w=W.fit;
    int K=W.cols,N=W.rows;
    auto q=(signed char*)(w.tmp+M*K);
    auto meta=(float2*)(q+M*K);
    if (x) switch(w.ri) {
#define FIT_IN(S) case S: fit_had<false,S,(S<=512?64:512)><<<M*K/S,(S<=512?64:512),0,st>>>(x,w.tmp,w.si,K); break
        FIT_IN(256); FIT_IN(512); FIT_IN(4096); FIT_IN(8192);
#undef FIT_IN
    }
    if (x) fit_quant<<<M,256,0,st>>>(w.tmp,q,meta,K);
    if (x && M>4) fit_pack<<<dim3(K/256,(M+15)/16),256,0,st>>>(
        (const Fit4*)q,(Fit4*)w.tmp,K/16,M);
    switch(w.bits) {
#define FIT_BITS(B) case B: fit_launch<B>(st,W,(const Fit4*)q,meta,y,M); break
        FIT_BITS(4); FIT_BITS(5); FIT_BITS(6); FIT_BITS(8);
#undef FIT_BITS
    }
    if(w.ro==128) fit_had<true,128,32><<<M*N/128,32,0,st>>>(y,y,w.so,N);
}
