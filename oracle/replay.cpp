// Drives the production Model (warpgrid 98277090) against recordings of the executed official code.
//   replay free   MODEL TOKENS N_PREFILL OUT      Model::prefill (production layout) then Model::step
//   replay forced MODEL TOKENS N_PREFILL OUT IN LAYER...
// "forced" restarts every layer from the official hidden state, so nothing accumulates between layers.
// N_PREFILL 0 means token-by-token from an empty cache.
#include "model.hpp"
using namespace ds1214;
static vector<float> load(const string &p){
    std::ifstream f(p,std::ios::binary|std::ios::ate);
    require(bool(f),"missing "+p);
    vector<float> v(size_t(f.tellg())/4);
    f.seekg(0); f.read(reinterpret_cast<char*>(v.data()),v.size()*4);
    require(bool(f),"short read "+p);
    return v;
}
struct Out {
    std::ofstream f;
    explicit Out(const string &p):f(p,std::ios::binary){ require(bool(f),"cannot write "+p); }
    void operator()(const Vec &v){ f.write(reinterpret_cast<const char*>(v.data()),v.size()*4); }
};
int main(int argc,char **argv){
    try {
        require(argc>=6,"arguments");
        const string mode=argv[1],dir=argv[2],out=argv[5];
        vector<int> ids; { std::ifstream f(argv[3]); for(int t;f>>t;) ids.push_back(t); }
        const int n=int(ids.size()),np=std::stoi(argv[4]);
        Model m(dir,dir,"");
        std::cout.precision(9);
        if(mode=="free"){
            Out logits(out+".logits");
            int pos=0;
            if(np){ logits(m.prefill({ids.begin(),ids.begin()+np},true)); pos=np; }
            for(;pos<n;pos++) logits(m.step(ids[pos]));
            for(int l=0;l<40;l++){
                Out w(out+".kv"+std::to_string(l));
                for(auto &v:m.state[l].window) w(v.empty()?Vec(HD):v);
                for(size_t i=0;i<m.state[l].compressed.size();i++) w(m.state[l].compressed.at(i));
                for(size_t i=0;i<m.state[l].keys.size();i++) w(m.state[l].keys.at(i));
            }
            return 0;
        }
        require(mode=="forced" && argc>=8,"mode");
        std::unique_ptr<Prompt> layout;
        if(np) layout=std::make_unique<Prompt>(np,true,true,"1");
        vector<vector<int>> picks(n);
        vector<vector<bool>> blocks(n);
        for(int a=7;a<argc;a++){
            const int layer=std::stoi(argv[a]);
            const string p="layers."+std::to_string(layer)+".",tag=std::to_string(layer);
            const auto in=load(string(argv[6])+".h"+tag),pre=load(string(argv[6])+".p"+tag);
            require(in.size()==size_t(n)*H*D && pre.size()==size_t(n)*H,"recording shape");
            Out h_out(out+".h"+tag),p_out(out+".p"+tag),a_out(out+".a"+tag);
            std::ofstream sel(out+".s"+tag);
            m.history.clear();
            for(int pos=0;pos<n;pos++){
                m.history.push_back(ids[pos]);
                // Body of Model::step for one layer, with the official state as its input.
                Vec h(in.begin()+size_t(pos)*H*D,in.begin()+size_t(pos+1)*H*D);
                Mix carry; carry.pre.assign(pre.begin()+size_t(pos)*H,pre.begin()+size_t(pos+1)*H);
                m.prompt_width=pos<np?layout->padded_width(pos):0;
                m.selected.swap(picks[pos]); m.candidates.swap(blocks[pos]);
                if(layer==1 || layer==14) m.engram(p+"engram.",layer,h,pos);
                auto att=m.mixes(p+"hc_attn",h);
                auto x=norm(carry.collapse(h),m.values(p+"attn_norm.weight"));
                auto y=m.attention(p+"attn.",layer,pos,x);
                a_out(y);
                h=att.expand(h,y);
                carry=m.mixes(p+"hc_ffn",h);
                x=norm(att.collapse(h),m.values(p+"ffn_norm.weight"));
                h=carry.expand(h,m.moe(p+"ffn.",x,layer));
                h_out(h); p_out(carry.pre);
                for(int j:m.selected) sel<<j<<' ';
                sel<<'\n';
                m.selected.swap(picks[pos]); m.candidates.swap(blocks[pos]);
            }
        }
        return 0;
    } catch(const std::exception &e){ std::cerr<<"error: "<<e.what()<<std::endl; return 1; }
}
