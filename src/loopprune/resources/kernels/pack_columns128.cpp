// Pack complete source columns into4-slot bins with at most2 nonzeros per row.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
using Support=unsigned __int128;
static inline int support_popcount(Support value){return __builtin_popcountll(static_cast<uint64_t>(value))+__builtin_popcountll(static_cast<uint64_t>(value>>64));}
extern "C" int pack_columns(const Support* source,int k,int width,int strategy,uint64_t seed,
    int32_t* mapping,Support* masks,int32_t* statistics){
    if(width<=0||width%32)return 1;
    int groups=width/4;std::vector<Support> one(groups),two(groups);
    std::vector<int> count(groups,0),columns,order(groups),pending;
    for(int i=0;i<width;i++){mapping[i]=0;masks[i]=0;}
    for(int i=0;i<k;i++)if(source[i])columns.push_back(i);
    for(int g=0;g<groups;g++)order[g]=g;
    std::mt19937_64 rng(seed);std::shuffle(order.begin(),order.end(),rng);std::shuffle(columns.begin(),columns.end(),rng);
    std::stable_sort(columns.begin(),columns.end(),[&](int a,int b){return support_popcount(source[a])>support_popcount(source[b]);});
    auto score=[&](int q,Support mask){int sat=support_popcount(two[q]),fresh=support_popcount(one[q]&mask);
        return strategy==0?-sat*1024-count[q]*64+fresh:strategy==1?fresh*1024-count[q]*64-sat:-count[q]*1024-sat*8+fresh;};
    auto place=[&](int q,int col,Support mask){int d=4*q+count[q]++;mapping[d]=col;masks[d]=mask;two[q]|=one[q]&mask;one[q]|=mask;};
    for(int col:columns){
        int chosen=-1,best=1<<30;Support mask=source[col];
        for(int q:order){if(count[q]>=4||(mask&two[q]))continue;int s=score(q,mask);if(s<best){best=s;chosen=q;}}
        if(chosen<0)pending.push_back(col);else place(chosen,col,mask);
    }
    int split=0;
    for(int col:pending){
        Support mask=source[col];int qa=-1,qb=-1,best=1<<30;Support part=0;
        for(int a:order){
            if(count[a]>=4)continue;Support first=mask&~two[a],last=mask&~first;if(!first||!last)continue;
            for(int b:order){
                if(a==b||count[b]>=4||(last&two[b]))continue;
                int s=score(a,first)+score(b,last);if(s<best){best=s;qa=a;qb=b;part=first;}
            }
        }
        if(qa<0)continue;place(qa,col,part);place(qb,col,mask&~part);split++;
    }
    statistics[0]=columns.size();statistics[1]=pending.size();statistics[2]=split;
    return 0;
}
