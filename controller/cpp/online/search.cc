#include "search.h"
#include "search_reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <time.h>

#ifdef CODEMIMIC_SEARCH_ORACLE
#include "search_oracle.h"
static codemimic::online::SearchOracle oracle;
extern "C" void search_oracle_attach(const mjModel* model,int workers) { oracle.attach(model,workers); }
#endif

namespace codemimic::online {
namespace {
using minisim::Observation;
using minisim::State;
inline float sq(float a) { return a*a; }
inline bool expired(double deadline) {
    if (deadline==0.) return false;
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9 >= deadline;
}

// Each block's seed depends only on the solve number, iteration and block.
// Rescheduling the workers cannot change which trajectories are evaluated.
inline float normal(unsigned& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    unsigned a = state & 0x00ff00ffu;
    unsigned b = (state >> 8) & 0x00ff00ffu;
    unsigned sum = a + b;
    return (int((sum & 65535u) + (sum >> 16))-510)*.006765875f;
}

float loss(const State& s, const Observation& now, const Observation& last,
           const Reference& ref, const Reference& old, const SearchSettings& cfg) {
    float root[3], cost = 0.f;
    for (int k=0; k<3; ++k) {
        root[k] = s.x[k] - ref.pos[0][k];
        cost += 200.f*sq(root[k]);
    }
    // Compare gravity in pelvis coordinates, independent of world heading.
    float tilt=0.f;
    for (int k=6;k<9;++k) tilt+=sq(now.rot[0][k]-ref.rotation[0][k]);
    cost+=20.f*tilt+250.f*sq(std::max(0.f,tilt-.09f))
          // Upright limit cos(1.05 rad), lowered to the reference where it bows further.
          +500.f*sq(std::max(0.f,std::min(.497571f,ref.rotation[0][8])-now.rot[0][8]));
    for (int i=0; i<tracked; ++i) {
        int body = shooting::bodies[i];
        float distance=0, relative=0, speed=0, rotation=0, angular=0;
        for (int k=0; k<3; ++k) {
            float e = now.pos[body][k]-ref.pos[i][k];
            distance += sq(e);
            relative += sq(e-root[k]);
            speed += sq(e-(last.pos[body][k]-old.pos[i][k]));
        }
        for (int k=0; k<9; ++k) {
            float e = now.rot[body][k]-ref.rotation[i][k];
            rotation += sq(e);
            angular += sq(e-(last.rot[body][k]-old.rotation[i][k]));
        }
        // Squared rotation matrix distance is eight times sin²(angle/2).
        cost += (8.f*(std::sqrt(1.f+100.f*distance)-1.f) + 400.f*relative + 6.25f*rotation
                 + 10000.f*speed + 312.5f*angular)/tracked;
        if (body==6 || body==12) cost += 125.f*relative;
    }
    float limits = 0.f;
    #pragma omp simd reduction(+:limits)
    for (int j=0; j<joints; ++j) {
        float q=s.x[j+7], v=s.v[j+6];
        limits += 1200.f*sq(q-std::clamp(q,cfg.lower[j]+.045f,cfg.upper[j]-.045f))
                 + 2.f*sq(std::max(0.f,std::abs(v)-.85f*cfg.speed[j]))
                 + (.25f/joints)*sq(v-ref.velocity[j]);
    }
    return cost+limits;
}
} // namespace

Search::Search(const SearchSettings& settings):cfg(settings) {
    for (int j=0;j<joints;++j) scale[j]=std::min(.095f,.18f*.88f*cfg.effort[j]/cfg.kp[j]);
    std::fill_n(friction,capacity,1.f);
    std::fill_n(mass,capacity,1.f);
    reset(0);
}

void Search::reset(unsigned value) {
    std::memset(center,0,sizeof(center));
    seed=value;
    cold=true;
}

void Search::evaluate8(int index, const State& start, const Reference* frames) {
    State world[8];
    minisim::Command motor[8]{};
#ifdef CODEMIMIC_SEARCH_ORACLE
    double warm[8][30]{};
#else
    minisim::Contact contact[8];
#endif
    Observation a[8], b[8];
    auto* last=a;
    auto* now=b;
    minisim::observe(start,last[0]);
    for (int lane=0; lane<8; ++lane) {
        int i=index+lane;
        costs[i]=0.f;
        world[lane]=start;
        if (lane) last[lane]=last[0];
        auto& command=motor[lane];
        for (int j=0;j<joints;++j) {
            command.q[j]=previous[j];
            command.kp[j]=cfg.kp[j];
            command.kd[j]=cfg.kd[j];
        }
    }
    for (int t=0; t<horizon; ++t) {
        int left=t/5;
        float alpha=.2f*(t%5);
        const Reference& goal=frames[t+1];
        for (int lane=0;lane<8;++lane) {
            int i=index+lane;
            auto& delta=proposals[i];
            auto& command=motor[lane];
            float change=0, demand=0;
            #pragma omp simd reduction(+:change,demand)
            for (int j=0;j<joints;++j) {
                float target=goal.target[j]+delta[left][j]+alpha*(delta[left+1][j]-delta[left][j]);
                change+=sq((target-command.q[j])/scale[j]);
                float torque=cfg.kp[j]*(target-world[lane].x[j+7])-cfg.kd[j]*world[lane].v[j+6];
                demand+=sq(std::max(0.f,std::abs(torque)/cfg.effort[j]-.85f));
                command.q[j]=target;
            }
            costs[i]+=(.025f/joints)*change+20.f*demand;
        }
#ifdef CODEMIMIC_SEARCH_ORACLE
        oracle.advance(world,motor,cfg,warm);
#else
        for (int j=0;j<5;++j) minisim::step8(world,motor,contact,.004f,cfg.cap);
#endif
        for (int lane=0;lane<8;++lane) {
            minisim::observe(world[lane],now[lane]);
            costs[index+lane]+=loss(world[lane],now[lane],last[lane],goal,frames[t],cfg);
        }
        std::swap(now,last);
    }
}

void Search::propose8(int index, int iteration) {
    unsigned rng = (seed+1u)*2654435761u ^ (index+1u)*2246822519u ^ (iteration+1u)*3266489917u;
    for (int lane=0;lane<8;++lane) {
        int i=index+lane;
        auto& proposal=proposals[i];
        if (i==0 || i==1 || i==2) {
            if (i==1) std::memset(proposal,0,sizeof(proposal));
            else std::memcpy(proposal,i==0?center:best,sizeof(proposal));
            continue;
        }
        for (int k=0; k<knots; ++k) {
            float direction[joints];
            for (float& x: direction) x=normal(rng);
            if (cfg.structured && i%4!=3) {
                // Correlate foot placement, knee clearance, ankle and waist
                // balance while retaining independent full-body exploration.
                for (int leg: {0,6}) {
                    float lift=direction[leg+3];
                    direction[leg]-=.5f*lift;
                    direction[leg+4]=.72f*direction[14]-.48f*direction[leg]-.5f*lift;
                    direction[leg+5]=.72f*direction[15]-.5f*direction[leg+1];
                    direction[leg+2]=.35f*direction[leg+2]-.5f*direction[12];
                    direction[leg+1]-=.4f*direction[13];
                }
                for (int j=14;j<joints;++j) direction[j]*=.25f;
            }
            #pragma omp simd
            for (int j=0; j<joints; ++j) {
                float width=i>=3*(cfg.budget/cfg.iterations)/4 ? (1.f+.1875f*k)*scale[j] : spread[k][j];
                proposal[k][j]=center[k][j]+width*direction[j];
            }
        }
    }
}

int Search::solve(const State& start, const Reference* frames, float* out, double deadline) {
    if (expired(deadline)) return 0;
    Spline before;
    if (deadline || evaluator) std::memcpy(before,center,sizeof(before));
    int n=cfg.budget/cfg.iterations;
    if (cold) std::memcpy(previous,frames[1].target,sizeof(previous));
    int completed=0;
    ++seed;
    for (int k=0;k<knots;++k) {
        #pragma omp simd
        for (int j=0;j<joints;++j) {
            center[k][j]+=.2f*(center[std::min(k+1,knots-1)][j]-center[k][j]);
            spread[k][j]=scale[j]*(1.f+.1875f*k);
        }
    }
    std::memcpy(best,center,sizeof(best));
    float best_cost=std::numeric_limits<float>::max();
    const int requested=std::clamp(n/8,4,32);
    for (int iter=0;iter<cfg.iterations;++iter) {
        int count=0;
        if (expired(deadline)) break;
        if (evaluator) {
            for (int i=0;i<n;i+=8) propose8(i,iter);
            count=evaluator(backend,cfg,start,frames,previous,proposals,n,costs,friction,mass,deadline);
            if (count<=0 || count>n || count%8) break;
            std::iota(order,order+count,0);
        } else {
            bool ready[capacity/8]{};
            #pragma omp parallel for num_threads(cfg.workers) schedule(dynamic,1)
            for (int i=0;i<n;i+=8) {
                if (expired(deadline)) continue;
                propose8(i,iter);
                evaluate8(i,start,frames);
                ready[i/8]=true;
            }
            for (int i=0;i<n;i+=8) if (ready[i/8]) {
                std::iota(order+count,order+count+8,i);
                count+=8;
            }
        }
        if (!count) break;
        completed+=count;
        int elite=std::min(requested,std::max(4,count/8));
        std::partial_sort(order,order+elite,order+count,[this](int i,int j){return costs[i]<costs[j];});
        float minimum=costs[order[0]];
        if (minimum<best_cost) {
            best_cost=minimum;
            std::memcpy(best,proposals[order[0]],sizeof(best));
        }
        float mean=0.f, variance=0.f;
        for (int i=0;i<elite;++i) mean+=costs[order[i]]/elite;
        for (int i=0;i<elite;++i) variance+=sq(costs[order[i]]-mean);
        float inv=1.f/std::max(1.f,std::sqrt(variance/(elite-1)));
        float weight[32],total=0.f;
        for (int i=0;i<elite;++i) total+=weight[i]=std::exp(-(costs[order[i]]-minimum)*inv);
        for (int k=0;k<knots;++k) {
            float sum[joints]{},sum2[joints]{},wsum[joints]{};
            for (int i=0;i<elite;++i) {
                const auto& row=proposals[order[i]][k];
                #pragma omp simd
                for (int j=0;j<joints;++j) {
                    sum[j]+=row[j]; sum2[j]+=sq(row[j]); wsum[j]+=weight[i]*row[j];
                }
            }
            #pragma omp simd
            for (int j=0;j<joints;++j) {
                center[k][j]=wsum[j]/total;
                float v=std::max(0.f,(sum2[j]-sq(sum[j])/elite)/(elite-1));
                spread[k][j]=std::max(std::sqrt(v),.2f*scale[j]*(1.f+.1875f*k));
            }
        }
    }
    if (!completed) {
        std::memcpy(center,before,sizeof(center));
        --seed;
        return 0;
    }
    cold=false;
    for (int j=0;j<joints;++j) out[j]=previous[j]=frames[1].target[j]+center[0][j];
    return completed;
}

// Commands for subsequent ticks when a new solve misses its deadline.
void Search::tail(const Reference* frames, float* out) const {
    for (int t=1;t<horizon;++t) {
        int k=t/5;
        float a=.2f*(t%5);
        for (int j=0;j<joints;++j)
            out[t*joints+j]=frames[t+1].target[j]+center[k][j]+a*(center[k+1][j]-center[k][j]);
    }
}

int Search::plan(const State& start, const double* poses, float* out, double deadline) {
    if (expired(deadline)) return 0;
    Reference frames[horizon+1];
    shooting::prepare(cfg,cold ? poses : history,poses,frames);
    int completed=solve(start,frames,out,deadline);
    if (completed) {
        std::copy_n(poses,31,history);
        tail(frames,out);
    }
    return completed;
}

} // namespace codemimic::online

using namespace codemimic::online;
extern "C" Search* search_create(const SearchSettings* cfg) {
    if (cfg->iterations<=0 || cfg->workers<1 || cfg->workers>6 || cfg->budget<=0 || cfg->budget%cfg->iterations ||
        cfg->budget/cfg->iterations>512 || (cfg->budget/cfg->iterations)%8) return nullptr;
    return new Search(*cfg);
}
extern "C" void search_delete(Search* s) { delete s; }
extern "C" void search_reset(Search* s,unsigned seed) { s->reset(seed); }
extern "C" void search_set_evaluator(Search* s,Evaluate f,void* context) {
    s->set_evaluator(f,context);
}
extern "C" int search_window(Search* s,const minisim::State* x,const double* poses,float* out,double deadline) {
    return s->plan(*x,poses,out,deadline);
}
