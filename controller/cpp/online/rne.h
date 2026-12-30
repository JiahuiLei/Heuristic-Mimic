#pragma once

#include "dynamics.h"

namespace codemimic::online::detail {
// Spatial quantities share one inertial origin (this tree's nominal center of mass).
// Working in this frame makes the child-to-parent force transform the identity.
struct Spatial {
    V3 w, v;
    Spatial operator+(const Spatial& b) const { return {w+b.w,v+b.v}; }
    Spatial operator*(double s) const { return {w*s,v*s}; }
    Spatial cross(const Spatial& b) const { return {w.cross(b.w), w.cross(b.v)+v.cross(b.w)}; }
    Spatial dual(const Spatial& b) const { return {w.cross(b.w)+v.cross(b.v),w.cross(b.v)}; }
    double dot(const Spatial& b) const { return w.dot(b.w)+v.dot(b.v); }
};

struct Inertia {
    Mat<3,3> rotation;
    V3 moment;
    double mass;
    explicit Inertia(const double* c): moment(Eigen::Map<const V3>(c+6)),mass(c[9]) {
        rotation << c[0],c[3],c[4], c[3],c[1],c[5], c[4],c[5],c[2];
    }
    Spatial operator*(const Spatial& s) const {
        return {rotation*s.w+moment.cross(s.v), mass*s.v-moment.cross(s.w)};
    }
};

// Differentiated recursive Newton-Euler. In a subtree displaced by screw S,
// use convected derivatives dV-S×V, dA-S×A, dF-S×*F. This removes dI entirely;
// at the root of the displaced subtree convert its force derivative back once.
struct Rne {
    Spatial screw[30];
    struct Link {
        Spatial velocity, acceleration, force;
        Spatial dv[60], da[60], df[60];
    } link[26];
    int columns[26][30]{}, depth[26]{};
    template<class Model> explicit Rne(const Model* m) {
        for (int b=1; b<26; ++b) {
            const int parent=m->body_parentid[b];
            depth[b]=depth[parent];
            std::copy_n(columns[parent],depth[b],columns[b]);
            for (int i=0; i<m->body_dofnum[b]; ++i)
                columns[b][depth[b]++]=m->body_dofadr[b]+i;
        }
    }

    template<class Model,class State>
    void derivative(const Model* m, const State* d, Mat<30,60>& rhs) {
        const Spatial zero{V3::Zero(),V3::Zero()};
        for (int i=0; i<30; ++i)
            screw[i]={Eigen::Map<const V3>(d->cdof+6*i),Eigen::Map<const V3>(d->cdof+6*i+3)};
        link[0].velocity=zero;
        link[0].acceleration={V3::Zero(),-Eigen::Map<const V3>(m->opt.gravity)};
        for (int b=1; b<26; ++b) {
            const auto& parent=link[m->body_parentid[b]];
            auto& h=link[b];
            const int axis=m->body_dofadr[b];
            Spatial pv=parent.velocity, pa=parent.acceleration;
            if (b==1) {
                pv.v=Eigen::Map<const V3>(d->qvel);
                pa.v+=Eigen::Map<const V3>(d->qacc);
            }
            Spatial spin=zero, accel=zero;
            for (int j=axis+(b==1 ? 3 : 0); j<axis+m->body_dofnum[b]; ++j) {
                spin=spin+screw[j]*d->qvel[j];
                accel=accel+screw[j]*d->qacc[j];
            }
            h.velocity=pv+spin;
            h.acceleration=pa+accel+pv.cross(spin);
            const Inertia I(d->cinert+10*b);
            const Spatial impulse=I*h.velocity;
            h.force=I*h.acceleration+h.velocity.dual(impulse);
            for (int col=0; col<depth[b]; ++col) {
                const int j=columns[b][col];
                for (int k : {j,j+30}) {
                    if (j<axis) {
                        h.dv[k]=parent.dv[k];
                        h.da[k]=parent.da[k]+h.dv[k].cross(spin);
                    } else if (k<3) {
                        h.dv[k]=h.da[k]=zero;
                    } else if (k<30) {
                        h.dv[k]=pv.cross(screw[j]);
                        h.da[k]=pa.cross(screw[j])+h.dv[k].cross(spin);
                    } else {
                        h.dv[k]=screw[j];
                        h.da[k]=j<3 ? screw[j].cross(spin) : pv.cross(screw[j]);
                    }
                    h.df[k]=I*h.da[k]+h.dv[k].dual(impulse)+h.velocity.dual(I*h.dv[k]);
                }
            }
        }
        rhs.setZero();
        for (int b=25; b>0; --b) {
            auto& h=link[b];
            auto& parent=link[m->body_parentid[b]];
            const int first=m->body_dofadr[b];
            for (int col=0; col<depth[b]; ++col) {
                const int j=columns[b][col];
                for (int k : {j,j+30}) {
                    if (k<3) continue;
                    for (int i=first; i<first+m->body_dofnum[b]; ++i) {
                        auto f=h.df[k];
                        if (i<3 && k<30) f=f+screw[j].dual(h.force);
                        rhs(i,k)=-screw[i].dot(f);
                    }
                    if (j<first) {
                        parent.df[k]=parent.df[k]+h.df[k];
                    } else if (b>1) {
                        auto f=h.df[k];
                        if (k<30) f=f+screw[j].dual(h.force);
                        for (int p=0; p<depth[b]-1; ++p) {
                            int i=columns[b][p];
                            rhs(i,k)=-screw[i].dot(f);
                        }
                    }
                }
            }
            if (b>1) parent.force=parent.force+h.force;
        }
    }
};

// Eliminate leaves first: independent limb branches never fill one another.
// Factor the contact-augmented inertia once for all 84 right-hand sides.
inline void transition(const int* parent, double dt, Mat<30,30>& mass, const Mat<30,60>& rhs,
                       Mat<30,84>& h, const Mat<3,3>& shift, const Mat<3,3>& integral,
                       Linearization& out, int substeps, Linearization& temp) {
    h.leftCols<60>()=rhs;
    h.rightCols<24>().setZero();
    h.bottomRightCorner<24,24>().setIdentity();
    for (int i=29;i>=0;--i) {
        const double inverse=1./mass(i,i);
        for (int j=parent[i];j>=0;j=parent[j]) {
            const double multiplier=mass(i,j)*inverse;
            for (int k=j;k>=0;k=parent[k]) mass(j,k)-=multiplier*mass(i,k);
            h.row(j)-=multiplier*h.row(i);
        }
        h.row(i)*=inverse;
    }
    for (int i=0;i<30;++i) {
        h.row(i)*=dt;
        for (int j=parent[i];j>=0;j=parent[j])
            h.row(i)-=(mass(i,j)/mass(i,i))*h.row(j);
    }
    h.middleCols<30>(30).diagonal().array()+=1.;
    out.A.bottomRows<30>()=h.leftCols<60>();
    out.B.bottomRows<30>()=h.rightCols<24>();
    out.A.topRows<30>()=dt*out.A.bottomRows<30>();
    out.A.topLeftCorner<30,30>().diagonal().array()+=1.;
    out.B.topRows<30>()=dt*out.B.bottomRows<30>();
    out.A.middleRows<3>(3)=(dt*integral*out.A.middleRows<3>(33)).eval();
    out.A.block<3,3>(3,3)+=shift;
    out.B.middleRows<3>(3).noalias()=dt*integral*out.B.middleRows<3>(33);
    if (substeps<=0 || (substeps & (substeps-1)))
        throw std::invalid_argument("Dynamics::linearize requires power-of-two substeps");
    for (int count=1;count<substeps;count*=2) {
        temp.B.noalias()=out.A*out.B;
        temp.A.noalias()=out.A*out.A;
        out.B+=temp.B;
        out.A=temp.A;
    }
}
}  // namespace codemimic::online::detail
