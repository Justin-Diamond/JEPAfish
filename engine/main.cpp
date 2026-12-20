#include "search.hpp"
#include <cstring>
#include <cstdio>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <thread>
using namespace jepa;
static Engine engine;

uint64_t perft(Board& b,int depth) {
    if(!depth) return 1;
    Movelist list;
    movegen::legalmoves(list,b);
    if(depth==1) return list.size();
    uint64_t n=0;
    for(auto m:list) {
        b.makeMove(m);
        n+=perft(b,depth-1);
        b.unmakeMove(m);
    }
    return n;
}
void position(istringstream& in) {
    string token,fen;
    in>>token;
    Board b;
    if(token=="fen") {
        while(in>>token && token!="moves") fen+=token+" ";
        if(!b.setFen(fen)) throw invalid_argument("bad FEN");
    } else in>>token;
    while(in>>token) {
        auto m=uci::uciToMove(b,token);
        if(!m.move()||!b.isLegal(m)) throw invalid_argument("bad move");
        b.makeMove(m);
    }
    engine.board=b;
}
void option(istringstream& in) {
    string token,k,v;
    in>>token>>k>>token;
    getline(in>>ws,v);
    if(k=="Hash") engine.resize(clamp(stoi(v),1,512));
}
Limits limits(istringstream& in) {
    int time=0,inc=0;
    int64_t n;
    bool black=int(engine.board.sideToMove());
    Limits l;
    for(string k;in>>k;) {
        if(k=="infinite" || !(in>>n)) break;
        if(k=="depth") l.depth=clamp<int>(n,1,64);
        if(k=="nodes") l.nodes=max<int64_t>(n,1);
        if(k=="movetime") l.ms=max<int>(1,n-2);
        if(k==(black?"btime":"wtime")) time=max<int>(1,n);
        if(k==(black?"binc":"winc")) inc=n;
    }
    if(!l.ms&&time) l.ms=max(1,min(time/3,time/30+inc/2));
    return l;
}
extern "C" const unsigned char evalData[], predictionData[];
asm(
#ifdef _WIN32
    ".section .rdata,\"dr\"\n"
#else
    ".section .rodata,\"a\",@progbits\n"
#endif
    ".balign 32\n.globl evalData\nevalData:\n.incbin \"live.nnue\"\n"
    ".balign 32\n.globl predictionData\npredictionData:\n.incbin \"live.nnue.pred\"\n.text\n");

int main() {
    static_assert(sizeof(Network)==604452 && sizeof(Predictor)==198400);
    net=make_unique<Network>();
    pred=make_unique<Predictor[]>(1);
    std::memcpy(net.get(),evalData,sizeof(Network));
    std::memcpy(pred.get(),predictionData,sizeof(Predictor));
    engine.mode=SUPER;
    engine.resize(16);
#ifdef _WIN32
    if (_isatty(_fileno(stdin))) {
#else
    if (isatty(fileno(stdin))) {
#endif
        cout << "JEPAfish is ready. Add this UCI engine to a chess GUI for a board.\n"
             << "To try it here, enter these commands one at a time.\n\n"
             << "  uci\n  isready\n  position startpos\n  go depth 6\n\n"
             << "Type quit to exit.\n" << endl;
    }
    thread worker;
    for(string line;getline(cin,line);) {
        try {
            istringstream in(line);
            string cmd;
            in>>cmd;
            if(cmd=="isready"){cout<<"readyok"<<endl;continue;}
            if(cmd=="stop"||cmd=="quit") engine.stop=true;
            if(worker.joinable())worker.join();
            if(cmd=="quit") break;
            if(cmd=="uci") {
                cout<<"id name JEPAfish\nid author JEPAfish contributors\n"
                      "option name Hash type spin default 16 min 1 max 512\n"
                      "option name Threads type spin default 1 min 1 max 1\n"
                      "uciok"<<endl;
            } else if(cmd=="ucinewgame") engine.clear();
            else if(cmd=="position") position(in);
            else if(cmd=="setoption") option(in);
            else if(cmd=="go"){
                engine.stop=false;
                worker=thread(&Engine::go,&engine,limits(in));
            } else if(cmd=="perft"){
                int depth=0;in>>depth;
                cout<<"perft "<<perft(engine.board,clamp(depth,0,7))<<endl;
            } else if(cmd=="eval"&&net) {
#ifndef JEPA_CONV
                if(engine.atFrontier()) {
                    if(!pred) throw invalid_argument("Predictor not loaded");
                    Movelist legal;
                    movegen::legalmoves(legal,engine.board);
                    engine.horizon=forecastHorizon(engine.board,legal);
                }
                engine.acc[0].reset(engine.board);
#endif
                cout<<"eval "<<engine.evaluate(0)<<endl;
            }
        } catch (const exception& e) {cout<<"info string ERROR "<<e.what()<<endl;}
    }
    engine.stop=true;
    if(worker.joinable()) worker.join();
}
