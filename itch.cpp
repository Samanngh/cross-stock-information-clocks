// Nasdaq TotalView ITCH 5.0. Usage: ./itch gzip_prefix YYYY-MM-DD minutes > file.csv
// Full depth for selected stocks is reconstructed from premarket before sampling.
#include <iostream>
#include <map>
#include <cstdint>
#include <unordered_map>
#include <array>
#include <string>
#include <stdexcept>
#include <zlib.h>
#include <iomanip>
using namespace std;
using U=uint64_t;
using B=unsigned char;
constexpr U SEC=1000000000, OPEN=34200*SEC;
U rd(const B *d,int n){U r=0;while(n--)r=(r<<8)|*d++;return r;}
struct Order{int p,q;bool buy;};
struct Book{
 string name; U latest=0,quote=0;
 map<int,int> b,a;
 unordered_map<U,Order> orders;
 int next=0, n=0, p=0, nb=0,na=0,bp=0,ap=0; long long ofi=0;
 bool trading=false;
 void add(U id,int price,int size,bool buy){
    if(!size||!price||!orders.emplace(id,Order{price,size,buy}).second) throw runtime_error("add");
    (buy?b:a)[price]+=size;
 }
 void sample(int stop){
   while(next<=stop){
    U t=OPEN+next*SEC;
    cout<<next<<','<<name<<','<<bp<<','<<ap<<','<<nb<<','<<na<<','<<ofi<<','<<n<<','<<p<<','<<(t-quote)*1e-9<<','<<trading<<'\n';
    ++next; n=p=0;ofi=0;
   }
 }
 void process(const B *d,U ts){
   char k=d[0];
   if(ts<latest && ts>=OPEN) throw runtime_error("time order "+name);
   latest=ts;
   if(ts>OPEN)sample((ts-OPEN-1)/SEC);
   if(k=='H'){trading=(d[19]=='T');return;}
   if(k=='P'){++n;++p;return;}
   if(k=='A'||k=='F')add(rd(d+11,8),rd(d+32,4),rd(d+20,4),d[19]=='B');
   else if(k=='E'||k=='C'||k=='D'||k=='X'||k=='U'){
    auto it=orders.find(rd(d+11,8));
    if(it==orders.end())throw runtime_error("unknown order "+name);
    auto o=it->second;
    int remove=(k=='D'||k=='U')?o.q:rd(d+19,4);
    if(remove<=0||remove>o.q)throw runtime_error("quantity");
    auto &m=o.buy?b:a;
    if((m.at(o.p)-=remove)==0)m.erase(o.p);
    if((it->second.q-=remove)==0)orders.erase(it);
    if(k=='U')add(rd(d+19,8),rd(d+31,4),rd(d+27,4),o.buy);
    if(k=='E'||(k=='C'&&d[31]=='Y')) ++n;
   } else return;
   int x=b.empty()?0:b.rbegin()->first, y=a.empty()?0:a.begin()->first;
   int qb=x?b.rbegin()->second:0,qa=y?a.begin()->second:0;
   if(x!=bp||y!=ap||nb!=qb||na!=qa)quote=ts;
   if(x&&y&&bp&&ap)ofi+=(x>=bp?qb:0)-(x<=bp?nb:0)-(y<=ap?qa:0)+(y>=ap?na:0);
   bp=x;ap=y;nb=qb;na=qa;
 }
};
int main(int argc,char**argv){
 if(argc!=4)return 2;
 ios::sync_with_stdio(false);cout<<setprecision(11);
 int end=60*stoi(argv[3]);
 gzFile f=gzopen(argv[1],"rb");if(!f)return 3;gzbuffer(f,1<<20);
 map<string,Book> books;
 for(string s:{"AAPL","AMZN","GOOG","INTC","MSFT","SPY"})books[s].name=s;
 array<Book*,65536> loc{};B h[2],d[4096];U ts=0;bool complete=false;
 cout<<"sec,sym,bid,ask,bsize,asize,ofi,trades,hidden,quoteage,trading\n";
 while(gzread(f,h,2)==2){
    int len=rd(h,2);if(len<11||len>4096)throw runtime_error("record");
    if(gzread(f,d,len)!=len)break;
    ts=rd(d+5,6);
    if(ts>OPEN+(end+1)*SEC && ts<OPEN+(end+60)*SEC){complete=true;break;}
    U code=rd(d+1,2);
    if(d[0]=='R'){
        string s((char*)d+11,8); s.erase(s.find_last_not_of(' ')+1);
        if(books.count(s))loc[code]=&books.at(s);
    }
    if(loc[code])loc[code]->process(d,ts);
 }
 cerr<<argv[2]<<" final sec "<<(ts*1e-9-34200)<<" bytes "<<gzoffset(f)<<" complete="<<complete<<endl;
 if(!complete)return 4;
 for(auto &[s,b]:books){if(!b.latest)return 5;b.sample(end);}
 gzclose(f);
}
