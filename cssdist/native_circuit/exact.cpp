// Direct detector/observable circuit-distance search; see README.txt.
#include "common.hpp"

struct Search {
    CircuitModel c;
    int W,budget_limit,root_begin=0,root_end,roots_completed=0,sw=0,ow=0,bad=0;
    double seconds;uint64_t cap,nodes=0;
    bool weighted=true,neutral=true,found=false,timedout=false,node_limit=false,interrupted=false;
    int repair_depth=8,even_repair_cap=4;
    uint64_t neutral_prunes=0,packing_prunes=0,weighted_calls=0,weighted_prunes=0,even_calls=0,even_attempts=0,even_successes=0,even_prunes=0,repair_calls=0,repair_changes=0;
    Vector<uint64_t> available,syndrome;
    Vector<int> available_count,overlap,index;
    Vector<unsigned char> forbidden,selected,observables;
    Vector<uint32_t> used_epoch,load_epoch;uint32_t packing_epoch=0,fractional_epoch=0;
    Vector<int> loads;
    struct Option {int v; int64_t score;};
    struct Workspace {
        Vector<int> ids,next,head,tail,changed_v,changed_delta,over;
        void initialize(int m,int maxrow){if(head.empty()){ids.resize(m);next.resize(m);head.resize(size_t(maxrow)+1);tail.resize(size_t(maxrow)+1);}}
    };
    Workspace scratch;
    struct Frame {
        Vector<Option> options;
        size_t next_option = 0, blocked = 0;
        int child = -1;
    };
    Vector<Frame> frames;
    std::chrono::steady_clock::time_point start;std::clock_t cpu_start;
    // Optional table finish (option table=1 or 2; the default 0 leaves the search unchanged). The search
    // stops `table` faults early: a node with one more fault of budget probes, for each branching option,
    // a hash table of the syndromes of every sum of at most `table` mechanisms (the root level probes
    // directly when the whole budget fits). Keys are a GF(2)-linear 64-bit hash of the syndrome, so equal
    // syndromes always share a key and a miss proves that no completion exists. Logical actions are stored
    // exactly. A hit is re-checked on the exact detectors and observables, with every added fault after the
    // root, before a witness is printed; a hash collision costs only time. Tables count against memory-bytes.
    int table=0,table_skip=1,root_now=-1;uint64_t hash_now=0,logical_now=0,table_probes=0,table_hits=0,table_spurious=0;double table_build_seconds=0;
    Vector<uint64_t> fault_hash,fault_logical;Vector<std::pair<uint64_t,int>> by_hash;
    struct HashTable {
        Vector<uint64_t> key,logical;Vector<unsigned char> state;uint64_t mask=0;
        static uint64_t mix(uint64_t x){x^=x>>31;x*=0x9e3779b97f4a7c15ULL;x^=x>>29;return x;}
        void init(size_t count){size_t s=16;while(s<2*count)s<<=1;key.assign(s,0);logical.assign(s,0);state.assign(s,0);mask=s-1;}
        // State 1: every stored sum with this key has logical action logical[i]. State 2: two actions differ.
        void add(uint64_t k,uint64_t l){size_t i=mix(k)&mask;while(state[i]&&key[i]!=k)i=(i+1)&mask;
            if(!state[i]){state[i]=1;key[i]=k;logical[i]=l;}else if(state[i]==1&&logical[i]!=l)state[i]=2;}
        // Is there a stored sum with key k whose logical action differs from l?
        bool hit(uint64_t k,uint64_t l)const{size_t i=mix(k)&mask;while(state[i]){if(key[i]==k)return state[i]==2||logical[i]!=l;i=(i+1)&mask;}return false;}
    };
    HashTable singles,pairs;
    void prepare_table(){
        if(!table)return;
        if(c.o>64)throw std::runtime_error("table finish supports at most 64 observables");
        auto t=std::chrono::steady_clock::now();
        Vector<uint64_t> detector_hash(c.m);uint64_t z=0x243f6a8885a308d3ULL;
        for(auto &x:detector_hash){z+=0x9e3779b97f4a7c15ULL;uint64_t y=z;y=(y^(y>>30))*0xbf58476d1ce4e5b9ULL;y=(y^(y>>27))*0x94d049bb133111ebULL;x=y^(y>>31);}
        fault_hash.assign(c.n,0);fault_logical.assign(c.n,0);by_hash.resize(c.n);
        for(int v=0;v<c.n;++v){for(int j:c.vd[v])fault_hash[v]^=detector_hash[j];for(int j:c.vo[v])fault_logical[v]|=uint64_t(1)<<j;by_hash[v]={fault_hash[v],v};}
        std::sort(by_hash.begin(),by_hash.end());
        singles.init(c.n);for(int v=0;v<c.n;++v)singles.add(fault_hash[v],fault_logical[v]);
        if(table>=2){pairs.init(size_t(c.n)*size_t(c.n-1)/2);
            for(int a=0;a<c.n;++a)for(int b=a+1;b<c.n;++b)pairs.add(fault_hash[a]^fault_hash[b],fault_logical[a]^fault_logical[b]);}
        table_build_seconds=elapsed(t);
    }
    bool table_hit(uint64_t k,uint64_t l,int r)const{return singles.hit(k,l)||(r>=2&&table>=2&&pairs.hit(k,l));}
    void toggle(int v){flip(v,selected[v]?-1:1);}
    void report_table_witness(){
        if(!c.witness(selected))throw std::runtime_error("internal witness mismatch");
        found=true;int weight=0;
        for(int v=0;v<c.n;++v)weight+=selected[v];
        std::cout<<"{\"event\":\"witness\",\"weight\":"<<weight<<",\"support\":[";bool comma=false;
        for(int v=0;v<c.n;++v)if(selected[v]){if(comma)std::cout<<',';std::cout<<v;comma=true;}
        std::cout<<"]}\n"<<std::flush;
    }
    // Exact search, after a hit, for at most r faults after the root that make the selection a logical fault set.
    bool table_complete(int r){
        auto attempt=[&](int a,int b){toggle(a);if(b>=0)toggle(b);bool ok=!sw&&ow;if(ok)report_table_witness();if(b>=0)toggle(b);toggle(a);return ok;};
        auto first=[&](uint64_t k){return std::lower_bound(by_hash.begin(),by_hash.end(),std::make_pair(k,-1));};
        for(auto it=first(hash_now);it!=by_hash.end()&&it->first==hash_now;++it)if(it->second>root_now&&attempt(it->second,-1))return true;
        if(r>=2)for(int a=root_now+1;a<c.n;++a){uint64_t k=hash_now^fault_hash[a];
            for(auto it=first(k);it!=by_hash.end()&&it->first==k;++it)if(it->second>a&&attempt(a,it->second))return true;}
        return false;
    }

    Search(const std::string &path,int cutoff,double sec,uint64_t nodecap):c(path),W(cutoff),budget_limit(std::min(cutoff,c.n)),root_end(c.n),seconds(sec),cap(nodecap){
        if(W<0||!std::isfinite(sec)||sec<0)throw std::runtime_error("invalid cutoff or seconds");
        available=c.initial_available;available_count.resize(c.m);syndrome.resize((size_t(c.m)+63)/64);overlap.resize(c.g);index.resize(c.m);
        forbidden.resize(c.n);selected.resize(c.n);observables.resize(c.o);used_epoch.resize(c.n);load_epoch.resize(c.n);loads.resize(c.n);
    }
    bool incomplete()const{return timedout||node_limit||interrupted;}
    bool odd(int j)const{return (syndrome[j/64]>>(j%64))&1;}
    template<class F> void each(int j,F action)const{
        size_t begin=c.offsets[j],end=c.offsets[j+1];
        for(size_t k=begin;k<end;++k){uint64_t a=available[k];while(a){int b=__builtin_ctzll(a);a&=a-1;action(c.D[j][64*(k-begin)+b]);}}
    }
    void block(int v){forbidden[v]=1;for(auto edge:c.edges[v]){available[edge.word]^=edge.bit;--available_count[edge.row];}}
    void unblock(int v){forbidden[v]=0;for(auto edge:c.edges[v]){available[edge.word]^=edge.bit;++available_count[edge.row];}}
    void flip(int v,int delta){
        selected[v]^=1;if(table){hash_now^=fault_hash[v];logical_now^=fault_logical[v];}
        for(int j:c.vd[v]){sw+=odd(j)?-1:1;syndrome[j/64]^=uint64_t(1)<<(j%64);}
        for(int j:c.vo[v]){ow+=observables[j]?-1:1;observables[j]^=1;}
        if(neutral)for(int j:c.vk[v]){bad-=(2LL*overlap[j]>int(c.K[j].size()));overlap[j]+=delta;bad+=(2LL*overlap[j]>int(c.K[j].size()));}
    }
    static bool independent(uint64_t a,int need,const uint64_t*adj,int &steps){
        if(need<=0)return true;if(__builtin_popcountll(a)<need||++steps>120)return false;
        int v=-1,mind=100;uint64_t tmp=a;
        while(tmp){int j=__builtin_ctzll(tmp);tmp&=tmp-1;int d=__builtin_popcountll(adj[j]&a);if(d<mind){v=j;mind=d;if(d<=1)break;}}
        if(mind<=2)return independent(a&~adj[v],need-1,adj,steps);
        return independent(a&~adj[v],need-1,adj,steps)||independent(a&~(uint64_t(1)<<v),need,adj,steps);
    }
    int load(int v)const{return load_epoch[v]==fractional_epoch?loads[v]:0;}
    void add_load(int v,int delta){if(load_epoch[v]!=fractional_epoch){load_epoch[v]=fractional_epoch;loads[v]=0;}loads[v]+=delta;}
    bool even_bound(int budget,int count,Workspace &f,int minavail,int denominator,int64_t total){
        ++even_calls;int attempts=0;
        for(size_t degree=minavail;degree<=size_t(c.maxrow);++degree)for(int k=f.head[degree];k>=0;k=f.next[k]){
            if(attempts>=16)return false;
            if(total+std::min(16-attempts,count-attempts)<=int64_t(denominator)*budget)return false;
            ++attempts;++even_attempts;int row=f.ids[k];f.changed_v.clear();f.changed_delta.clear();f.over.clear();
            auto change=[&](int v,int delta){add_load(v,delta);f.changed_v.push_back(v);f.changed_delta.push_back(delta);};
            each(row,[&](int v){change(v,1);if(load(v)>denominator)f.over.push_back(v);});
            bool ok=int(f.over.size())<=even_repair_cap;
            for(int v:f.over){if(!ok)break;int repair=-1;
                for(int q:c.vd[v])if(!odd(q)){
                    bool fits=true;each(q,[&](int u){if(u!=v&&load(u)>=denominator)fits=false;});
                    if(fits){repair=q;break;}
                }
                if(repair<0){ok=false;break;}
                each(repair,[&](int u){change(u,u==v?-1:1);});
            }
            if(!ok){for(size_t a=f.changed_v.size();a;--a)add_load(f.changed_v[a-1],-f.changed_delta[a-1]);continue;}
            ++even_successes;++total;if(total>int64_t(denominator)*budget){++even_prunes;return true;}
        }
        return false;
    }
    int repair_check(int best,int wt,int degree,const Workspace &f){
        if(!repair_depth||wt>repair_depth||f.next[f.head[degree]]<0)return best;
        ++repair_calls;int winner=best;int64_t bestscore=-1;
        for(int k=f.head[degree];k>=0;k=f.next[k]){int j=f.ids[k];int64_t score=0;each(j,[&](int v){for(int row:c.vd[v])score+=odd(row);});if(score>bestscore){winner=j;bestscore=score;}}
        repair_changes+=winner!=best;return winner;
    }
    bool prepare_node(int wt){
        ++nodes;if(nodes>cap){node_limit=true;return false;}
        if(nodes==1||(nodes&4095)==0){if(stopped){interrupted=true;return false;}if(elapsed(start)>=seconds){timedout=true;return false;}}
        if(bad){++neutral_prunes;return false;}
        if(!sw){if(ow){if(!c.witness(selected))throw std::runtime_error("internal witness mismatch");found=true;
            std::cout<<"{\"event\":\"witness\",\"weight\":"<<wt<<",\"support\":[";bool comma=false;
            for(int v=0;v<c.n;++v)if(selected[v]){if(comma)std::cout<<',';std::cout<<v;comma=true;}std::cout<<"]}\n"<<std::flush;
        }return false;}
        int budget=budget_limit-wt;if(budget<=0||int64_t(sw)>int64_t(budget)*c.maxdegree)return false;
        if(table&&budget<=table){++table_probes;if(table_hit(hash_now,logical_now,budget)){++table_hits;if(!table_complete(budget))++table_spurious;}return false;}
        Workspace &f=scratch;f.initialize(c.m,c.maxrow);std::fill(f.head.begin(),f.head.end(),-1);std::fill(f.tail.begin(),f.tail.end(),-1);
        int count=0,best=-1,minavail=c.maxrow;
        for(size_t k=0;k<syndrome.size();++k){uint64_t a=syndrome[k];while(a){int j=int(64*k)+__builtin_ctzll(a);a&=a-1;int degree=available_count[j];if(!degree)return false;
            f.ids[count]=j;f.next[count]=-1;if(f.head[degree]<0)f.head[degree]=count;else f.next[f.tail[degree]]=count;f.tail[degree]=count++;
            if(best<0||degree<minavail){minavail=degree;best=j;}
        }}
        // With a table, the table-skip (default 1) levels above it skip the lower bounds. At the level just above,
        // a bound can only save that level's probes, which cost less than the bounds on circuits with high-degree
        // detectors. Skipping a bound never loses a witness; it only explores more.
        if(sw>budget&&!(table&&budget<=table+table_skip)){
            if(++packing_epoch==0){std::fill(used_epoch.begin(),used_epoch.end(),0);packing_epoch=1;}int packing=0;
            for(size_t degree=minavail;degree<=size_t(c.maxrow);++degree)for(int k=f.head[degree];k>=0;k=f.next[k]){
                int j=f.ids[k];bool intersects=false;each(j,[&](int v){if(used_epoch[v]==packing_epoch)intersects=true;});
                if(!intersects){if(++packing>budget){++packing_prunes;return false;}each(j,[&](int v){used_epoch[v]=packing_epoch;});}
            }
            if(weighted){
                ++weighted_calls;if(++fractional_epoch==0){std::fill(load_epoch.begin(),load_epoch.end(),0);fractional_epoch=1;}
                const int denominator=2;int64_t total=0;
                for(int pass=0;pass<denominator;++pass){bool changed=false;
                    for(size_t degree=minavail;degree<=size_t(c.maxrow);++degree)for(int k=f.head[degree];k>=0;k=f.next[k]){
                        int row=f.ids[k];bool fits=true;each(row,[&](int v){if(load(v)>=denominator)fits=false;});if(!fits)continue;
                        changed=true;if(++total>int64_t(denominator)*budget){++weighted_prunes;return false;}each(row,[&](int v){add_load(v,1);});
                    }
                    if(!changed)break;
                }
                if(even_repair_cap&&even_bound(budget,count,f,minavail,denominator,total))return false;
            }
            if(sw<=63&&int64_t(packing)+3>budget){
                uint64_t adj[63];for(int i=0;i<count;++i)index[f.ids[i]]=i;
                for(int i=0;i<count;++i){adj[i]=uint64_t(1)<<i;each(f.ids[i],[&](int v){for(int j:c.vd[v])if(odd(j))adj[i]|=uint64_t(1)<<index[j];});}
                int steps=0;if(independent((uint64_t(1)<<count)-1,budget+1,adj,steps)){++packing_prunes;return false;}
            }
        }
        best=repair_check(best,wt,minavail,f);
        if(table&&budget==table+1){bool stop=false;
            each(best,[&](int v){if(stop)return;++table_probes;uint64_t k=hash_now^fault_hash[v],l=logical_now^fault_logical[v];
                if((!k&&l)||table_hit(k,l,table)){++table_hits;toggle(v);bool ok=(!sw&&ow)?(report_table_witness(),true):table_complete(table);
                    toggle(v);if(ok)stop=true;else ++table_spurious;}});
            return false;}
        if(frames.size()<=size_t(wt))frames.resize(size_t(wt)+1);
        Frame &frame=frames[wt];
        frame.options.clear();frame.next_option=0;frame.blocked=0;frame.child=-1;
        each(best,[&](int v){int64_t score=0;for(int j:c.vd[v])score+=odd(j);frame.options.push_back({v,score});});
        std::sort(frame.options.begin(),frame.options.end(),[](Option a,Option b){return a.score!=b.score?a.score>b.score:a.v<b.v;});
        return true;
    }
    void dfs(int wt){
        if(!prepare_node(wt))return;
        int depth=wt;
        while(depth>=wt){
            Frame &frame=frames[depth];
            if(frame.child>=0){flip(frame.child,-1);frame.child=-1;}
            if(found||incomplete()||frame.next_option==frame.options.size()){
                for(size_t j=0;j<frame.blocked;++j)unblock(frame.options[j].v);
                --depth;
                continue;
            }
            int v=frame.options[frame.next_option++].v;
            block(v);++frame.blocked;flip(v,1);frame.child=v;
            // Preparing the child can grow frames, so reacquire its reference
            // on the next iteration. Parent options and undo state persist.
            if(prepare_node(depth+1))++depth;
        }
    }
    int run(){
        start=std::chrono::steady_clock::now();cpu_start=std::clock();
        if(root_begin<0||root_end<root_begin||root_end>c.n)throw std::runtime_error("invalid root range");
        // Blocking root prefixes partitions supports by their first mechanism.
        available=c.initial_available;for(int j=0;j<c.m;++j)available_count[j]=int(c.D[j].size());
        for(int v=0;v<root_begin;++v)block(v);
        prepare_table();
        if(budget_limit==0||c.o==0)roots_completed=root_end-root_begin;
        else for(int root=root_begin;root<root_end;++root){
            if(stopped){interrupted=true;break;}if(elapsed(start)>=seconds){timedout=true;break;}
            root_now=root;block(root);flip(root,1);dfs(1);flip(root,-1);if(found||incomplete())break;++roots_completed;
        }
        std::string status=found?"witness":timedout?"timeout":node_limit?"node_limit":interrupted?"interrupted":"excluded";
        bool complete=!found&&!incomplete()&&root_begin==0&&root_end==c.n&&roots_completed==c.n;
        std::cout<<"{\"event\":\"result\",\"status\":\""<<status<<"\",\"W\":"<<W<<",\"effective_W\":"<<budget_limit
            <<",\"complete\":"<<(complete?"true":"false")<<",\"timedout\":"<<(timedout?"true":"false")
            <<",\"mechanisms\":"<<c.n<<",\"detectors\":"<<c.m<<",\"observables\":"<<c.o<<",\"neutral_rows\":"<<c.g
            <<",\"max_detector_degree\":"<<c.maxrow<<",\"weighted\":"<<(weighted?"true":"false")<<",\"neutral_pruning\":"<<(neutral?"true":"false")
            <<",\"root_begin\":"<<root_begin<<",\"root_end\":"<<root_end<<",\"roots_total\":"<<c.n<<",\"roots_completed\":"<<roots_completed
            <<",\"nodes\":"<<nodes<<",\"neutral_prunes\":"<<neutral_prunes<<",\"packing_prunes\":"<<packing_prunes
            <<",\"weighted_calls\":"<<weighted_calls<<",\"weighted_prunes\":"<<weighted_prunes
            <<",\"even_calls\":"<<even_calls<<",\"even_attempts\":"<<even_attempts<<",\"even_successes\":"<<even_successes<<",\"even_prunes\":"<<even_prunes
            <<",\"repair_calls\":"<<repair_calls<<",\"repair_changes\":"<<repair_changes
            <<(table?",\"table\":"+std::to_string(table)+",\"table_probes\":"+std::to_string(table_probes)+",\"table_hits\":"+std::to_string(table_hits)
                 +",\"table_spurious\":"+std::to_string(table_spurious)+",\"table_build_seconds\":"+std::to_string(table_build_seconds):std::string())
            <<",\"search_seconds\":"<<elapsed(start)<<",\"cpu_seconds\":"<<double(std::clock()-cpu_start)/CLOCKS_PER_SEC<<"}\n"<<std::flush;
        return found?10:incomplete()?75:0;
    }
};

int main(int argc,char**argv){try{
    if(argc<5)throw std::runtime_error("usage: exact MODEL W SECONDS NODECAP [weighted=on|off] [neutral=on|off] [even-repairs=4] [repair-depth=8] [root-begin=0] [root-end=n]");
    std::signal(SIGTERM,stop_handler);std::signal(SIGINT,stop_handler);
    for(int i=5;i<argc;++i){
        std::string option=argv[i];
        if(option.rfind("memory-bytes=",0)==0)set_memory_budget(option.substr(13));
    }
    Search search(argv[1],integer_argument(argv[2]),real_argument(argv[3]),unsigned_argument(argv[4]));
    for(int i=5;i<argc;++i){std::string option=argv[i];
        if(option=="weighted=on")search.weighted=true;else if(option=="weighted=off")search.weighted=false;
        else if(option=="neutral=on")search.neutral=true;else if(option=="neutral=off")search.neutral=false;
        else if(option.rfind("even-repairs=",0)==0){search.even_repair_cap=integer_argument(option.substr(13));if(search.even_repair_cap<0||search.even_repair_cap>8)throw std::runtime_error("invalid even repair cap");}
        else if(option.rfind("repair-depth=",0)==0){search.repair_depth=integer_argument(option.substr(13));if(search.repair_depth<0)throw std::runtime_error("invalid repair depth");}
        else if(option.rfind("root-begin=",0)==0)search.root_begin=integer_argument(option.substr(11));
        else if(option.rfind("root-end=",0)==0)search.root_end=integer_argument(option.substr(9));
        else if(option.rfind("table-skip=",0)==0){search.table_skip=integer_argument(option.substr(11));if(search.table_skip<0||search.table_skip>512)throw std::runtime_error("invalid table skip");}
        else if(option.rfind("table=",0)==0){search.table=integer_argument(option.substr(6));if(search.table<0||search.table>2)throw std::runtime_error("invalid table depth");}
        else if(option.rfind("memory-bytes=",0)!=0)throw std::runtime_error("unknown option: "+option);
    }
    return search.run();
}catch(const std::bad_alloc &){report_allocation_failure();return 75;}
catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}}
