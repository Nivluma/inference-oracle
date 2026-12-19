#pragma once
// Offline quality experiment. The unchanged native E8M0 byte is separate.
// One selector and 32 sign/magnitude indices per block. Reconstruct the
// selected E2M1 nibbles before running the existing Metal kernel.
#include <array>
#include <cstdint>
#include <stdexcept>
#include <cstddef>
#include <string>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdlib>

namespace precision {
using Byte=uint8_t;
struct Counters {uint64_t blocks=0,bytes=0,eligible=0; double seconds=0;};
inline Counters count;
enum class Mode {None,Two,Three,Mixed};
inline Mode setting(const char *v){
    if(v && !std::strcmp(v,"2"))return Mode::Two;
    if(v && !std::strcmp(v,"3"))return Mode::Three;
    if(v && !std::strcmp(v,"mixed"))return Mode::Mixed;
    if(v && !std::strcmp(v,"native"))return Mode::None;
    throw std::runtime_error("unknown precision trial");
}
inline Mode active(){static const Mode mode=setting(std::getenv("TRIAL_BITS"));return mode;}
// Magnitudes in half units. Sign is stored independently, including -0.
constexpr int level[8]={0,1,2,3,4,6,8,12};
template<int Bits>
struct Palette {
    static_assert(Bits==2 || Bits==3);
    static constexpr unsigned M=1u<<(Bits-1);
    static constexpr unsigned width=4*Bits+1;
    using Table=std::array<std::array<Byte,M>,4>;
    static constexpr Table table(){
        if constexpr(Bits==2)return {{{1,4},{2,5},{2,6},{3,7}}};
        else return {{{0,2,4,6},{1,3,5,7},{1,3,4,6},{0,3,5,7}}};
    }
    static constexpr auto code=table();
    // Each 16-bit lane sums the 32 squared residuals for one palette.
    std::array<uint64_t,256> pair_loss{};
    std::array<std::array<Byte,256>,4> encode{};
    Palette(){
        for(unsigned q=0;q<4;++q){
            for(unsigned x=0;x<256;++x){
                int loss=0;
                for(unsigned j=0;j<2;++j){
                    unsigned v=(x>>(4*j))&15;
                    unsigned index=0;
                    int best=10000;
                    for(unsigned k=0;k<M;++k){
                        int diff=level[v&7]-level[code[q][k]];
                        if(diff*diff<best){best=diff*diff;index=k;}
                    }
                    loss+=best;
                    encode[q][x]|=Byte((index|((v>>3)*M))<<(Bits*j));
                }
                pair_loss[x]|=uint64_t(loss)<<(16*q);
            }
        }
    }
    void pack(const Byte *in,Byte *out)const{
        uint64_t scores=0;
        for(int i=0;i<16;++i) scores+=pair_loss[in[i]];
        unsigned q=0,loss=uint16_t(scores);
        for(unsigned k=1;k<4;++k){
            unsigned score=uint16_t(scores>>(16*k));
            if(score<loss){q=k;loss=score;}
        }
        out[0]=Byte(q);
        for(int i=0;i<4;++i){
            uint32_t block=0;
            for(int j=0;j<4;++j)block|=uint32_t(encode[q][in[4*i+j]])<<(2*Bits*j);
            for(int j=0;j<Bits;++j)out[1+i*Bits+j]=Byte(block>>(j*8));
        }
    }
    void unpack(const Byte *in,Byte *out)const{
        unsigned q=in[0];
        if(q>=4)throw std::runtime_error("palette selector");
        for(int i=0;i<4;++i){
            uint32_t word=0;
            for(int j=0;j<Bits;++j)word|=uint32_t(in[1+i*Bits+j])<<(j*8);
            for(int j=0;j<4;++j){
                auto decode=[&](){
                    unsigned v=word;
                    word>>=Bits;
                    return unsigned(code[q][v&(M-1)])|((v&M)?8u:0u);
                };
                unsigned low=decode(),high=decode();
                out[4*i+j]=Byte(low+(high<<4));
            }
        }
    }
    void roundtrip(std::vector<Byte>& bytes)const{
        if(bytes.empty() || bytes.size()%16 || bytes.size()>(6u<<20))
            throw std::runtime_error("packed slice shape");
        auto groups=bytes.size()/16;
        std::vector<Byte> packed(groups*width);
        for(size_t i=0;i<groups;i++)pack(bytes.data()+16*i,packed.data()+width*i);
        for(size_t i=0;i<groups;i++)unpack(packed.data()+width*i,bytes.data()+16*i);
        count.blocks+=groups;
        count.bytes+=groups+packed.size();
    }
};
inline void transform(const std::string &key,std::vector<Byte> &bytes,Mode mode){
    const auto pos=key.find(".ffn.experts.");
    if(mode==Mode::None || pos==std::string::npos || key.rfind("layers.",0)!=0)return;
    if(key.size()<10 || key.compare(key.size()-7,7,".weight")!=0)return;
    auto start=std::chrono::steady_clock::now();
    count.eligible+=bytes.size()/16;
    if(mode==Mode::Mixed){
        int layer=std::stoi(key.substr(7,pos-7));
        if(layer<4 || layer>=36 || key.find(".w2.weight")!=std::string::npos)return;
    }
    if(mode==Mode::Two){static const Palette<2> t;t.roundtrip(bytes);}
    else {static const Palette<3> t;t.roundtrip(bytes);}
    count.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}
}
