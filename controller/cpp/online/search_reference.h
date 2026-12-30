#pragma once

#include "search.h"

#include <algorithm>
#include <cmath>

namespace codemimic::online::shooting {

constexpr int bodies[tracked] = {0,14,3,4,6,16,18,19,9,10,12,21,23,24};

// Centered differences across two 20 ms frames. Angular velocity is in
// the pelvis frame: take the logarithm of conjugate(a) * b, shortest arc.
inline void differentiate(const double* a, const double* b, float* v) {
    using minisim::detail::vec;
    auto u=vec(a+4), w=vec(b+4);
    auto imag=w*a[3]-u*b[3]-u.cross(w);
    double real=a[3]*b[3]+u.dot(w), n=std::sqrt(imag.dot(imag));
    auto spin=imag*(n>1e-10 ? 50.*std::atan2(n,std::abs(real))/n : 50.);
    double omega[3];
    (spin*(real>=0. ? 1. : -1.)).store(omega);
    for (int j=0;j<3;++j) {
        v[j]=float(25.*(b[j]-a[j]));
        v[3+j]=float(omega[j]);
    }
    for (int j=0;j<joints;++j) v[6+j]=float(25.*(b[7+j]-a[7+j]));
}

// World-frame Newton-Euler recursion at the commanded kinematic motion.
// Assign the net base force to the two soles according to ankle height.
inline void feedforward(const minisim::State& s, const float* acc, const SearchSettings& cfg, Reference& ref) {
    namespace ms = minisim::detail;
    using Vec = ms::V<float>;
    constexpr int parent[25]={0,0,1,2,3,4,5,0,7,8,9,10,11,0,13,14,15,16,17,18,14,20,21,22,23};
    ms::Body<float> body[25];
    ms::forward(body,s.x,s.v);
    for (int i=0;i<tracked;++i) {
        const auto& b=body[bodies[i]];
        b.pos.store(ref.pos[i]);
        for (int j=0;j<3;++j) {
            auto c=b.rot.col[j];
            ref.rotation[i][j]=c.x;
            ref.rotation[i][3+j]=c.y;
            ref.rotation[i][6+j]=c.z;
        }
    }
    Vec linear[25],angular[25],force[25],moment[25];
    linear[0]=ms::vec(acc)+Vec{0.f,0.f,9.81f};
    angular[0]=body[0].rot.apply(ms::vec(acc+3));
    for (int i=0;i<25;++i) {
        const auto& b=body[i];
        const auto& l=ms::links[i];
        if (i) {
            int p=parent[i];
            linear[i]=linear[p]+angular[p].cross(b.r)+b.centripetal;
            angular[i]=angular[p]+b.gyro+b.axis*acc[5+i];
        }
        Vec com=b.rot.fixed(l.com);
        force[i]=(linear[i]+angular[i].cross(com)+b.w.cross(b.w.cross(com)))*l.mass;
        moment[i]=com.cross(force[i])+ms::rotate_inertia(l,b.rot,angular[i])
                +b.w.cross(ms::rotate_inertia(l,b.rot,b.w));
    }
    for (int i=24;i>0;--i) {
        int p=parent[i];
        force[p]=force[p]+force[i];
        moment[p]=moment[p]+moment[i]+body[i].r.cross(force[i]);
    }
    float left=1.f/(1.f+std::exp(80.f*(body[6].pos.z-body[12].pos.z)));
    for (int foot : {6,12}) {
        Vec load=force[0]*(foot==6 ? left : 1.f-left);
        Vec sole=body[foot].pos+body[foot].rot.apply({.025f,0.f,-.055f});
        for (int i=foot;i>0;i=parent[i]) moment[i]=moment[i]-(sole-body[i].pos).cross(load);
    }
    for (int j=0;j<joints;++j) {
        float tau=body[j+1].axis.dot(moment[j+1]);
        float cap=.6f*cfg.effort[j];
        ref.velocity[j]=s.v[6+j];
        ref.target[j]=s.x[7+j]+(std::clamp(tau,-cap,cap)+cfg.kd[j]*ref.velocity[j])/cfg.kp[j];
    }
}

// Read one past pose and 24 visible poses only. Smooth at sigma=one frame,
// holding both end poses outside the window. No history beyond one row.
inline void prepare(const SearchSettings& cfg, const double* history, const double* poses, Reference* frames) {
    constexpr double weights[]={.39894346935609776,.24197144565660073,.05399112742070441,
                                .004431861620031266,.000133830624614742};
    double smooth[horizon+3][31]{};
    for (int i=0;i<horizon+3;++i) {
        auto& row=smooth[i];
        for (int k=-4;k<=4;++k) {
            int index=std::min(i+k-1,horizon+3);
            const double* x=index<0 ? history : poses+31*index;
            for (int j=0;j<31;++j) row[j]+=weights[std::abs(k)]*x[j];
        }
        double norm=0.;
        for (int j=3;j<7;++j) norm+=row[j]*row[j];
        norm=1./std::sqrt(norm);
        for (int j=3;j<7;++j) row[j]*=norm;
    }
    minisim::State states[horizon+1];
    for (int i=0;i<=horizon;++i) {
        std::copy_n(smooth[i+1],31,states[i].x);
        differentiate(smooth[i],smooth[i+2],states[i].v);
    }
    for (int i=0;i<=horizon;++i) {
        int a=std::max(i-1,0), b=std::min(i+1,horizon);
        float acc[30];
        for (int j=0;j<30;++j) acc[j]=(states[b].v[j]-states[a].v[j])*(50.f/(b-a));
        feedforward(states[i],acc,cfg,frames[i]);
    }
}

} // namespace codemimic::online::shooting
