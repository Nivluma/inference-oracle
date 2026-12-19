// deep MODEL DIR POS STEPS: attention of layers 20, 21, 24 and 25 at a far position, with the
// compressed KV, index keys and window rings already filled from files.
#include "model.hpp"
using namespace ds1214;
static vector<float> load(const string &p){
    std::ifstream f(p,std::ios::binary|std::ios::ate);
    require(bool(f),"missing "+p);
    vector<float> v(size_t(f.tellg())/4);
    f.seekg(0); f.read(reinterpret_cast<char*>(v.data()),v.size()*4);
    return v;
}
static Vec row(const vector<float> &v,size_t i,size_t w){ return Vec(v.begin()+i*w,v.begin()+(i+1)*w); }
int main(int argc,char **argv){
    try {
        require(argc==5,"arguments");
        const string dir=string(argv[2])+"/";
        const int pos=std::stoi(argv[3]),steps=std::stoi(argv[4]);
        Model m(argv[1],argv[1],"");
        auto keys=load(dir+"keys"),comp=load(dir+"comp");
        for(int i=0;i<pos;i++){
            m.state[20].keys.push_dense(row(keys,i,kIndexDim));
            m.state[20].compressed.push_dense(row(comp,i,HD));
        }
        const int layers[]={20,21,24,25};
        for(int l:layers){
            auto w=load(dir+"win"+std::to_string(l));
            m.state[l].window.resize(128);
            for(int i=0;i<128;i++) m.state[l].window[i]=row(w,i,HD);
        }
        for(int s=0;s<steps;s++) for(int l:layers){
            auto x=load(dir+"x"+std::to_string(l));
            auto y=m.attention("layers."+std::to_string(l)+".attn.",l,pos+s,row(x,s,D));
            std::ofstream a(dir+"nat.a"+std::to_string(l),std::ios::binary|(s?std::ios::app:std::ios::trunc));
            a.write(reinterpret_cast<const char*>(y.data()),y.size()*4);
            std::ofstream f(dir+"nat.s"+std::to_string(l),s?std::ios::app:std::ios::trunc);
            for(int j:m.selected) f<<j<<' ';
            f<<'\n';
            if(l==20){
                std::ofstream c(dir+"nat.c20",s?std::ios::app:std::ios::trunc);
                for(size_t j=0;j<m.candidates.size();j++) if(!m.candidates[j]) c<<j<<' ';
                c<<'\n';
            }
        }
        return 0;
    } catch(const std::exception &e){ std::cerr<<"error: "<<e.what()<<std::endl; return 1; }
}
