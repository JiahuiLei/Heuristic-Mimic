#pragma once

// Fixed 24-joint R1. SI units. Body frames and qpos/qvel follow MuJoCo.
#ifdef __CUDACC__
#define MS_FN __host__ __device__ inline
#define MS_DATA static __device__ __constant__
#define MS_INNER __host__ __device__ inline
#else
#include <cmath>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#define MS_FN inline
#define MS_DATA inline constexpr
#define MS_INNER inline
#endif

namespace minisim {
struct State { float x[31], v[30]; };
struct Command { float q[24], dq[24], tau[24], kp[24], kd[24]; };
struct Contact { float normal[2]; };
struct Observation { float pos[25][3], rot[25][9], foot_v[2][3]; };
struct FeetOut {
    float pos[2][3], rot[2][9]; // left/right foot sites, world coordinates, row-major
    float jacp[2][3][30], jacr[2][3][30]; // world velocity derivatives w.r.t. qvel
};

namespace detail {
struct Link {
    float r[3], com[3], inertia[6]; // upper triangle about the link COM
    float mass, cosine, sine, lower, upper, torque;
};
#include "links.inc"

MS_FN float root(float x) { return sqrtf(x); }
MS_FN float lo(float a, float b) { return fminf(a,b); }
MS_FN float hi(float a, float b) { return fmaxf(a,b); }
MS_FN float select(bool c, float a, float b) { return c ? a : b; }
#if defined(__AVX2__) && !defined(__CUDACC__)
using Pack8 = float __attribute__((vector_size(32)));
using Mask8 = int __attribute__((vector_size(32)));
inline Pack8 root(Pack8 v) { return __builtin_ia32_sqrtps256(v); }
inline Pack8 lo(Pack8 a, Pack8 b) { return __builtin_ia32_minps256(a,b); }
inline Pack8 hi(Pack8 a, Pack8 b) { return __builtin_ia32_maxps256(a,b); }
inline Pack8 select(Mask8 c, Pack8 a, Pack8 b) { return c ? a : b; }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__)
using Pack = float32x4_t;
using Mask = int32x4_t;
inline Pack root(Pack v) { return vsqrtq_f32(v); }
inline Pack lo(Pack a, Pack b) { return vminq_f32(a,b); }
inline Pack hi(Pack a, Pack b) { return vmaxq_f32(a,b); }
#elif defined(__SSE2__) && !defined(__CUDACC__)
using Pack = float __attribute__((vector_size(16)));
using Mask = int __attribute__((vector_size(16)));
inline Pack root(Pack v) { return __builtin_ia32_sqrtps(v); }
inline Pack lo(Pack a, Pack b) { return __builtin_ia32_minps(a,b); }
inline Pack hi(Pack a, Pack b) { return __builtin_ia32_maxps(a,b); }
#endif
#if !defined(__CUDACC__) && (defined(__SSE2__) || (defined(__aarch64__) && defined(__ARM_NEON)))
#define MS_PACK
inline Pack select(Mask c, Pack a, Pack b) { return c ? a : b; }
#endif

template<class T> MS_FN T scalar(float x) { return T{} + x; }
template<class T> MS_FN T clamp(T x, float a, float b) { return hi(scalar<T>(a),lo(scalar<T>(b),x)); }
// Half-angle polynomial, |joint angle| < 3.2 radians. Double angle reuses both powers.
template<class T> MS_FN void sincos_joint(T q, T& s, T& c) {
    T h=q*.5f, t=h*h;
    T sn=h*(1.f+t*(-1.f/6+t*(1.f/120+t*(-1.f/5040+t*(1.f/362880-t/39916800.f)))));
    T cs=1.f+t*(-.5f+t*(1.f/24+t*(-1.f/720+t*(1.f/40320+t*(-1.f/3628800+t/479001600.f)))));
    s=2.f*sn*cs; c=cs*cs-sn*sn;
}

template<class T> struct V {
    T x,y,z;
    MS_FN V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
    MS_FN V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
    MS_FN V operator*(T b) const { return {x*b,y*b,z*b}; }
    MS_FN T dot(V b) const { return x*b.x+y*b.y+z*b.z; }
    MS_FN V cross(V b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    MS_FN void store(T* p) const { p[0]=x; p[1]=y; p[2]=z; }
};
template<class T> MS_FN V<T> vec(const T* a) { return {a[0],a[1],a[2]}; }
template<class T> struct Rot {
    V<T> col[3];
    MS_FN V<T> apply(V<T> b) const { return col[0]*b.x+col[1]*b.y+col[2]*b.z; }
    MS_FN V<T> local(V<T> b) const { return {col[0].dot(b),col[1].dot(b),col[2].dot(b)}; }
    MS_FN V<T> fixed(const float* p) const { return apply({scalar<T>(p[0]),scalar<T>(p[1]),scalar<T>(p[2])}); }
    MS_FN void spin(int i, T c, T s) {
        int j=(i+1)%3, k=(i+2)%3;
        V<T> y=col[j]*c+col[k]*s;
        col[k]=col[k]*c-col[j]*s; col[j]=y;
    }
};
template<class T> MS_FN Rot<T> orientation(const T* q) {
    T w=q[0],x=q[1],y=q[2],z=q[3];
    return {{{1.f-2.f*(y*y+z*z),2.f*(x*y+w*z),2.f*(x*z-w*y)},
             {2.f*(x*y-w*z),1.f-2.f*(x*x+z*z),2.f*(y*z+w*x)},
             {2.f*(x*z+w*y),2.f*(y*z-w*x),1.f-2.f*(x*x+y*y)}}};
}

template<class T> struct Body {
    Rot<T> rot;
    V<T> pos,v,w,r,axis,centripetal,gyro;
};
template<class T> MS_FN void child(Body<T>& b,const Body<T>& p,const Link& l,int axis,T q,T dq) {
    b.r=p.rot.fixed(l.r); b.pos=p.pos+b.r;
    b.rot=p.rot;
    if (l.sine!=0.f) b.rot.spin(0,scalar<T>(l.cosine),scalar<T>(l.sine));
    b.axis=b.rot.col[axis];
    T s,c; sincos_joint(q,s,c); b.rot.spin(axis,c,s);
    V<T> dr=p.w.cross(b.r), dw=b.axis*dq;
    b.v=p.v+dr; b.w=p.w+dw;
    b.centripetal=p.w.cross(dr); b.gyro=p.w.cross(dw);
}
template<int last=24,class T> MS_FN void forward(Body<T>* b,const T* x,const T* v) {
    b[0].rot=orientation(x+3); b[0].pos=vec(x); b[0].v=vec(v); b[0].w=b[0].rot.apply(vec(v+3));
#define MS_CHILD(I,P,A) if constexpr (I<=last) child(b[I],b[P],links[I],A,x[6+I],v[5+I]);
    MS_TREE(MS_CHILD)
#undef MS_CHILD
}

// World-frame spatial acceleration ordering is [linear, angular]. Only the
// upper triangle of each articulated inertia is stored and updated.
template<class T> struct Inertia {
    T m[21], f[6];
    MS_FN T& at(int i,int j) { return m[i*6-i*(i+1)/2+j]; }
    MS_FN T get(int i,int j) { return i<=j ? at(i,j) : at(j,i); }
    MS_FN void mul(const T* v,T* y) {
        for (int i=0;i<6;i++) {
            y[i]=get(i,0)*v[0];
            for(int j=1;j<6;j++) y[i]+=get(i,j)*v[j];
        }
    }
};
template<class T> MS_FN V<T> rotate_inertia(const Link& l,const Rot<T>& r,V<T> v) {
    const float* h=l.inertia;
    V<T> a=r.local(v);
    return r.apply({h[0]*a.x+h[1]*a.y+h[2]*a.z,h[1]*a.x+h[3]*a.y+h[4]*a.z,
                    h[2]*a.x+h[4]*a.y+h[5]*a.z});
}
template<class T> MS_INNER void body_inertia(Inertia<T>& h,const Body<T>& b,const Link& l,T scale) {
    T mass=scale*l.mass,zero={};
    auto r=b.rot.fixed(l.com);
    auto a=r*mass;
    auto x=rotate_inertia(l,b.rot,{scale,zero,zero});
    auto y=rotate_inertia(l,b.rot,{zero,scale,zero});
    auto z=rotate_inertia(l,b.rot,{zero,zero,scale});
    h.at(0,0)=h.at(1,1)=h.at(2,2)=mass;
    h.at(0,1)=h.at(0,2)=h.at(1,2)=h.at(0,3)=h.at(1,4)=h.at(2,5)=zero;
    h.at(0,4)=a.z; h.at(0,5)=-a.y; h.at(1,3)=-a.z; h.at(1,5)=a.x;
    h.at(2,3)=a.y; h.at(2,4)=-a.x;
    h.at(3,3)=x.x+a.y*r.y+a.z*r.z; h.at(3,4)=x.y-a.x*r.y; h.at(3,5)=x.z-a.x*r.z;
    h.at(4,4)=y.y+a.x*r.x+a.z*r.z; h.at(4,5)=y.z-a.y*r.z; h.at(5,5)=z.z+a.x*r.x+a.y*r.y;
    auto force=b.w.cross(b.w.cross(a));
    force.store(h.f);
    (r.cross(force)+b.w.cross(x*b.w.x+y*b.w.y+z*b.w.z)).store(h.f+3);
}

// Six sole points. Implicit spring/damper and regularized Coulomb impedance
// enter the foot inertia before eliminating its joints. Gravity is separated
// from the solved root acceleration and reintroduced in world translation.
template<class T> struct Normal {
    T bias, z, roll, pitch;
    MS_FN T force(const T* a) const {
        return hi(T{},bias-z*a[2]-roll*a[3]-pitch*a[4]);
    }
};
template<class T> MS_INNER void contact(Inertia<T>& h,const Body<T>& b,Normal<T>& normal,float dt,T friction) {
    normal.bias=normal.z=normal.roll=normal.pitch=T{};
    // The judge's pyramidal cone bounds the sum of the two tangential
    // components. Project the sole's longitudinal axis onto the floor.
    auto axis=b.rot.col[0];
    T inv=1.f/root(axis.x*axis.x+axis.y*axis.y+1e-8f);
    T tx=axis.x*inv, ty=axis.y*inv;
    for(int i=0;i<6;i++) {
        V<T> r=b.rot.apply({scalar<T>(i<2?-.033f:i<4?.042f:.115f),scalar<T>(i%2?.022f:-.022f),scalar<T>(-.055f)});
        T z=b.pos.z+r.z;
        V<T> v=b.v+b.w.cross(r);
        constexpr float k=30000.f, damp=180.f;
        T force=select(z<0.f,hi(-k*z-(damp+dt*k)*(v.z-9.81f*dt),T{}),T{});
        T along=v.x*tx+v.y*ty, across=v.y*tx-v.x*ty;
        T slip=hi(along,-along)+hi(across,-across);
        T tangent=lo(scalar<T>(260.f),.6f*friction*force/root(slip*slip+.0001f));
        T vertical=select(force>0.f,scalar<T>(damp+dt*k),T{});
        auto a=b.w.cross(b.w.cross(r));
        V<T> load={-tangent*(v.x+dt*a.x),-tangent*(v.y+dt*a.y),force-vertical*dt*a.z};
        (vec(h.f)-load).store(h.f); (vec(h.f+3)-r.cross(load)).store(h.f+3);
        T u=tangent*dt, d=vertical*dt;
        normal.bias+=load.z; normal.z+=d; normal.roll+=d*r.y; normal.pitch-=d*r.x;
        h.at(0,0)+=u; h.at(1,1)+=u; h.at(2,2)+=d;
        h.at(0,4)+=u*r.z; h.at(0,5)-=u*r.y; h.at(1,3)-=u*r.z; h.at(1,5)+=u*r.x;
        h.at(2,3)+=d*r.y; h.at(2,4)-=d*r.x;
        h.at(3,3)+=u*r.z*r.z+d*r.y*r.y; h.at(3,4)-=d*r.x*r.y; h.at(3,5)-=u*r.z*r.x;
        h.at(4,4)+=u*r.z*r.z+d*r.x*r.x; h.at(4,5)-=u*r.z*r.y;
        h.at(5,5)+=u*(r.x*r.x+r.y*r.y);
    }
}

template<class T> struct Joint { T u[6], inv, bias; };
template<class T> MS_INNER void reduce(Inertia<T>& h, Inertia<T>& p, Joint<T>& j, const Body<T>& b,
                                         T torque,T damping) {
    auto s=b.axis;
    for(int i=0;i<6;i++) j.u[i]=h.get(i,3)*s.x+h.get(i,4)*s.y+h.get(i,5)*s.z;
    j.inv=1.f/(.01f+damping+s.dot(vec(j.u+3)));
    j.bias=torque-s.dot(vec(h.f+3));
    T c[6], y[6]; b.centripetal.store(c); b.gyro.store(c+3);
    for(int i=0;i<6;i++) for(int k=i;k<6;k++) h.at(i,k)-=j.u[i]*j.inv*j.u[k];
    h.mul(c,y);
    for(int i=0;i<6;i++) y[i]+=h.f[i]+j.u[i]*(j.inv*j.bias);
    (vec(p.f)+vec(y)).store(p.f);
    (vec(p.f+3)+vec(y+3)+b.r.cross(vec(y))).store(p.f+3);
    // Spatial shift: [I,-[r]x;0,I]' H [I,-[r]x;0,I].
    T x[6][3];
    for(int i=0;i<6;i++) {
        V<T> a={h.get(i,0),h.get(i,1),h.get(i,2)};
        b.r.cross(a).store(x[i]);
    }
    for(int i=0;i<3;i++) {
        for(int k=i;k<3;k++) p.at(i,k)+=h.at(i,k);
        for(int k=0;k<3;k++) p.at(i,k+3)+=h.at(i,k+3)+x[i][k];
        T cross[3]; b.r.cross({x[0][i],x[1][i],x[2][i]}).store(cross);
        for(int k=i;k<3;k++) p.at(i+3,k+3)+=h.at(i+3,k+3)+x[i+3][k]+x[k+3][i]+cross[k];
    }
}

template<class T> MS_INNER void solve(Inertia<T>& h,T* a) {
    for(int i=0;i<6;i++) {
        T inv=1.f/h.at(i,i);
        for(int k=i+1;k<6;k++) {
            T f=h.at(i,k)*inv;
            h.f[k]-=f*h.f[i];
            for(int n=k;n<6;n++) h.at(k,n)-=f*h.at(i,n);
        }
    }
    for(int i=5;i>=0;i--) {
        T s=-h.f[i];
        for(int k=i+1;k<6;k++) s-=h.at(i,k)*a[k];
        a[i]=s/h.at(i,i);
    }
}
template<class T> struct Cmd { T q[24],dq[24],tau[24],kp[24],kd[24]; };
template<bool smooth=false,class T,class C>
MS_FN void eliminate(Inertia<T>& h,Inertia<T>& parent,Joint<T>& joint,const Body<T>& b,
                     const T* x,const T* v,const C& cmd,int k,float dt,float effort) {
    const Link& l=links[k+1];
    T q=x[7+k], dq=v[6+k];
    float cap=effort*l.torque;
    T motor=clamp(cmd.tau[k]+cmd.kp[k]*(cmd.q[k]-q)+cmd.kd[k]*(cmd.dq[k]-dq),-cap,cap);
    T limit=clamp(q,l.lower,l.upper)-q;
    T kd=select(limit!=0.f,scalar<T>(10.f+1200.f*dt),T{});
    T drag=.05f+.2f/hi(hi(dq,-dq),scalar<T>(.1f));
    if constexpr (smooth) { limit=T{}; kd=T{}; drag=scalar<T>(.05f); }
    reduce(h,parent,joint,b,motor+1200.f*limit-(kd+drag)*dq,dt*(kd+drag));
}
template<class T> MS_FN T propagate(const Joint<T>& j,const Body<T>& b,const T* parent,T* a) {
    auto alpha=vec(parent+3);
    auto linear=vec(parent)+alpha.cross(b.r)+b.centripetal;
    auto angular=alpha+b.gyro;
    T ddq=j.inv*(j.bias-vec(j.u).dot(linear)-vec(j.u+3).dot(angular));
    linear.store(a); (angular+b.axis*ddq).store(a+3);
    return ddq;
}
template<class T> MS_FN void integrate_root(T* x,T* v,const Rot<T>& rot,const T* acc,float dt) {
    for(int i=0;i<3;i++){ v[i]+=dt*acc[i]; x[i]+=dt*v[i]; }
    auto omega=vec(v+3)+rot.local(vec(acc+3))*scalar<T>(dt);
    omega.store(v+3);
    auto half=omega*scalar<T>(.5f*dt), imag=vec(x+4);
    T real=x[3]-imag.dot(half);
    imag=imag+half*x[3]+imag.cross(half);
    T inv=1.f/root(real*real+imag.dot(imag));
    x[3]=real*inv; (imag*inv).store(x+4);
}
template<bool ground=true,bool smooth=false,class T,class C>
MS_INNER void advance(T* x,T* v,const C& cmd,T* load,float dt,float effort=1.f,
                      T friction=scalar<T>(1.f),T mass=scalar<T>(1.f),T* acceleration=nullptr) {
    Body<T> b[25]; Inertia<T> h[25]; Joint<T> joint[24];
    forward(b,x,v);
    for(int i=0;i<25;i++) body_inertia(h[i],b[i],links[i],mass);
    Normal<T> soles[2];
    if constexpr (ground) {
        contact(h[6],b[6],soles[0],dt,friction); contact(h[12],b[12],soles[1],dt,friction);
    } else load[0]=load[1]=T{};
#define MS_ELIM(I,P,A) eliminate<smooth>(h[I],h[P],joint[I-1],b[I],x,v,cmd,I-1,dt,effort);
    MS_REVERSE(MS_ELIM)
#undef MS_ELIM
    T acc[25][6]; solve(h[0],acc[0]);
#define MS_ACCEL(I,P,A) { \
        constexpr int k=I-1; T ddq=propagate(joint[k],b[I],acc[P],acc[I]); \
        if constexpr (smooth) acceleration[6+k]=ddq; \
        v[6+k]+=dt*ddq; x[7+k]+=dt*v[6+k]; }
    MS_TREE(MS_ACCEL)
#undef MS_ACCEL
    if constexpr (ground) {
        load[0]=soles[0].force(acc[6]); load[1]=soles[1].force(acc[12]);
    }
    acc[0][2]-=9.81f;
    if constexpr (smooth) {
        vec(acc[0]).store(acceleration);
        b[0].rot.local(vec(acc[0]+3)).store(acceleration+3);
        return;
    }
    integrate_root(x,v,b[0].rot,acc[0],dt);
}
} // namespace detail

MS_FN void step(State& s,const Command& cmd,Contact& contact,float dt=.004f,float effort=1.f,
                float friction=1.f,float mass=1.f) {
    detail::advance(s.x,s.v,cmd,contact.normal,dt,effort,friction,mass);
}
MS_FN void observe(const State& s,Observation& out) {
    detail::Body<float> b[25]; detail::forward(b,s.x,s.v);
    for(int i=0;i<25;i++) {
        b[i].pos.store(out.pos[i]);
        for(int j=0;j<3;j++) {
            auto c=b[i].rot.col[j]; out.rot[i][j]=c.x; out.rot[i][3+j]=c.y; out.rot[i][6+j]=c.z;
        }
    }
    for(int i=0;i<2;i++) {
        auto& f=b[6+6*i];
        (f.v+f.w.cross(f.rot.apply({.042f,0.f,-.055f}))).store(out.foot_v[i]);
    }
}

// Only the pelvis and legs contribute. Free-base translation is in world
// coordinates; the three angular columns are in the pelvis frame.
MS_FN void feet(const State& s,FeetOut& out) {
    detail::Body<float> b[13];
    detail::forward<12>(b,s.x,s.v);
    for(int side=0;side<2;side++) {
        int end=6+6*side;
        const auto& foot=b[end];
        auto p=foot.pos+foot.rot.apply({.040f,0.f,-.055f});
        p.store(out.pos[side]);
        auto& jp=out.jacp[side]; auto& jr=out.jacr[side];
        for(int a=0;a<3;a++) {
            for(int i=0;i<30;i++) jp[a][i]=jr[a][i]=0.f;
            jp[a][a]=1.f;
            auto c=foot.rot.col[a];
            out.rot[side][a]=c.x; out.rot[side][3+a]=c.y; out.rot[side][6+a]=c.z;
        }
        for(int i=0;i<9;i++) {
            int link=i<3?0:end-8+i;
            int column=i<3?3+i:5+link;
            auto axis=i<3?b[0].rot.col[i]:b[link].axis;
            auto v=axis.cross(p-b[link].pos);
            jp[0][column]=v.x; jp[1][column]=v.y; jp[2][column]=v.z;
            jr[0][column]=axis.x; jr[1][column]=axis.y; jr[2][column]=axis.z;
        }
    }
}

#ifndef __CUDACC__
#ifdef MS_PACK
template<bool ground,class Pack>
inline void step_pack(State* s,const Command* cmd,Contact* out,float dt,float effort,
                      const float* friction,const float* mass) {
    constexpr int width=sizeof(Pack)/sizeof(float);
    Pack x[31],v[30],load[2]; detail::Cmd<Pack> c;
    Pack mu,m;
    for(int lane=0;lane<width;lane++) {
        mu[lane]=friction?friction[lane]:1.f; m[lane]=mass?mass[lane]:1.f;
        for(int i=0;i<31;i++) x[i][lane]=s[lane].x[i];
        for(int i=0;i<30;i++) v[i][lane]=s[lane].v[i];
        for(int i=0;i<24;i++) {
            c.q[i][lane]=cmd[lane].q[i]; c.dq[i][lane]=cmd[lane].dq[i]; c.tau[i][lane]=cmd[lane].tau[i];
            c.kp[i][lane]=cmd[lane].kp[i]; c.kd[i][lane]=cmd[lane].kd[i];
        }
    }
    detail::advance<ground>(x,v,c,load,dt,effort,mu,m);
    for(int lane=0;lane<width;lane++) {
        for(int i=0;i<31;i++) s[lane].x[i]=x[i][lane];
        for(int i=0;i<30;i++) s[lane].v[i]=v[i][lane];
        for(int i=0;i<2;i++) out[lane].normal[i]=load[i][lane];
    }
}
#endif
template<bool ground=true>
inline void step4(State* s,const Command* cmd,Contact* out,float dt=.004f,float effort=1.f,
                  const float* friction=nullptr,const float* mass=nullptr) {
#ifdef MS_PACK
    step_pack<ground,detail::Pack>(s,cmd,out,dt,effort,friction,mass);
#else
    for(int i=0;i<4;i++) detail::advance<ground>(s[i].x,s[i].v,cmd[i],out[i].normal,dt,effort,
                                                 friction?friction[i]:1.f,mass?mass[i]:1.f);
#endif
}
template<bool ground=true>
inline void step8(State* s,const Command* cmd,Contact* out,float dt=.004f,float effort=1.f,
                  const float* friction=nullptr,const float* mass=nullptr) {
#ifdef __AVX2__
    step_pack<ground,detail::Pack8>(s,cmd,out,dt,effort,friction,mass);
#else
    step4<ground>(s,cmd,out,dt,effort,friction,mass);
    step4<ground>(s+4,cmd+4,out+4,dt,effort,friction?friction+4:nullptr,mass?mass+4:nullptr);
#endif
}

// The caller supplies the feedback law. Each callback sees the lane's current
// state and a fresh zero command. Only final states and loads are retained.
template<int N,class Feedback>
inline void rollout(State* s,Contact* out,int steps,Feedback&& feedback,float dt=.004f,float effort=1.f) {
    static_assert(N==1 || N==4 || N==8, "R1 rollout supports one, four or eight lanes");
    for(int t=0;t<steps;t++) {
        Command cmd[N]{};
        for(int i=0;i<N;i++) feedback(t,i,static_cast<const State&>(s[i]),cmd[i]);
        if constexpr (N==1) step(*s,*cmd,*out,dt,effort);
        if constexpr (N==4) step4(s,cmd,out,dt,effort);
        if constexpr (N==8) step8(s,cmd,out,dt,effort);
    }
}
#endif
#undef MS_PACK
} // namespace minisim
#undef MS_FN
#undef MS_INNER
#undef MS_DATA
#undef MS_TREE
#undef MS_REVERSE
