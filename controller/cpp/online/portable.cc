// Fixed-model mechanics, also used by the standalone C++17 controller.
#include "rne.h"
#include "soft_floor.h"
#include "../minisim/r1.hpp"

namespace codemimic::online {
namespace {
using detail::Spatial;
using detail::Inertia;
using Rotation = Mat<3,3>;
using minisim::detail::links;

struct Tree {
    int body_parentid[26]{}, body_dofadr[26]{}, body_dofnum[26]{}, parent[30]{};
    struct { double gravity[3]{0.,0.,-9.81}; } opt;
    Tree() {
        body_dofnum[1]=6;
        for (int i=0;i<6;++i) parent[i]=i-1;
        for (int b=2;b<26;++b) {
            const int p=(b==8 || b==14) ? 1 : b==21 ? 15 : b-1;
            body_parentid[b]=p;
            body_dofadr[b]=b+4;
            body_dofnum[b]=1;
            parent[b+4]=p+4;
        }
    }
};

V3 triple(const float* p) { return Eigen::Map<const Eigen::Vector3f>(p).cast<double>(); }
Rotation local_inertia(int i) {
    auto* h=links[i].inertia;
    Rotation r;
    r << h[0],h[1],h[2],h[1],h[3],h[4],h[2],h[4],h[5];
    return r;
}
}  // namespace
struct MiniDynamics::Impl {
    Tree model;
    detail::Rne rne{&model};
    double dt;
    Rotation rot[26];
    V3 pos[26];
    Spatial force[26], velocity[26], acceleration[26];
    double cdof[180], cinert[260];
    const double* qvel;
    double qacc[30];
    Mechanics mech;
    Mat<30,60> rhs;
    Mat<30,84> derivative;
    Linearization temp;
    detail::SoftFloor floor;
    explicit Impl(double step):dt(step) {}

    void kinematics(const Pose& q, const Velocity& v, Mechanics& w) {
        qvel=v.data();
        constexpr int axis[24]={1,0,2,1,1,0, 1,0,2,1,1,0, 0,2, 1,0,2,1,0, 1,0,2,1,0};
        rot[1]=Eigen::Quaterniond(q[3],q[4],q[5],q[6]).toRotationMatrix();
        pos[1].setZero();
        auto& S=rne.screw;
        for (int i=0;i<3;++i) {
            S[i]={V3::Zero(),V3::Unit(i)};
            S[3+i]={rot[1].col(i),V3::Zero()};
        }
        velocity[1]={rot[1]*v.segment<3>(3),v.head<3>()};
        acceleration[1]={V3::Zero(),velocity[1].v.cross(velocity[1].w)};
        for (int b=2;b<26;++b) {
            const int p=model.body_parentid[b], i=b+4;
            const auto& l=links[b-1];
            pos[b]=pos[p]+rot[p]*triple(l.r);
            rot[b]=rot[p];
            if (l.sine!=0.f) spin(b,0,l.cosine,l.sine);
            const V3 a=rot[b].col(axis[b-2]);
            spin(b,axis[b-2],std::cos(q[i+1]),std::sin(q[i+1]));
            S[i]={a,pos[b].cross(a)};
            const auto twist=S[i]*v[i];
            velocity[b]=velocity[p]+twist;
            acceleration[b]=acceleration[p]+velocity[p].cross(twist);
        }
        for (int i=0;i<30;++i) {
            Eigen::Map<V3>(cdof+6*i)=S[i].w;
            Eigen::Map<V3>(cdof+6*i+3)=S[i].v;
        }
        // Individual spatial inertias and bias wrenches, all about the root origin.
        double composite[26][10];
        Spatial momentum{V3::Zero(),V3::Zero()};
        for (int b=1;b<26;++b) {
            const auto& link=links[b-1];
            const V3 c=pos[b]+rot[b]*triple(link.com);
            const double mass=link.mass;
            Rotation I=rot[b]*local_inertia(b-1)*rot[b].transpose();
            I+=mass*(Rotation::Identity()*c.squaredNorm()-c*c.transpose());
            double* h=cinert+10*b;
            h[0]=I(0,0); h[1]=I(1,1); h[2]=I(2,2); h[3]=I(0,1); h[4]=I(0,2); h[5]=I(1,2);
            Eigen::Map<V3>(h+6)=mass*c;
            h[9]=mass;
            std::copy_n(h,10,composite[b]);
            const Inertia inertia(h);
            auto bias=acceleration[b];
            bias.v.z()+=9.81;
            const Spatial impulse=inertia*velocity[b];
            momentum=momentum+impulse;
            force[b]=inertia*bias+velocity[b].dual(impulse);
        }
        w.M.setZero();
        for (int b=25;b>=1;--b) {
            const int p=model.body_parentid[b];
            const Inertia inertia(composite[b]);
            for (int n=0;n<model.body_dofnum[b];++n) {
                int i=model.body_dofadr[b]+n;
                w.bias[i]=S[i].dot(force[b]);
                const Spatial col=inertia*S[i];
                for (int j=i;j>=0;j=model.parent[j]) w.M(j,i)=w.M(i,j)=S[j].dot(col);
                if (i>=6) w.M(i,i)+=.01;
            }
            if (p) {
                force[p]=force[p]+force[b];
                for (int j=0;j<10;++j) composite[p][j]+=composite[b][j];
            }
        }
        const V3 com=Eigen::Map<V3>(composite[1]+6)/composite[1][9];
        w.com=q.head<3>()+com;
        w.com_velocity=momentum.v/composite[1][9];
        w.angular_momentum=momentum.w-com.cross(momentum.v);
        w.J.setZero();
        for (int leg=0;leg<2;++leg) {
            const int b=7+leg*6;
            const V3 point=pos[b]+rot[b]*V3(.04,0,-.055);
            w.feet.row(leg)=point+q.head<3>();
            w.foot_rotation[leg]=rot[b];
            for (int j=model.body_dofadr[b];j>=0;j=model.parent[j]) {
                w.J.block<3,1>(leg*6,j)=S[j].v+S[j].w.cross(point);
                w.J.block<3,1>(leg*6+3,j)=S[j].w;
            }
            const auto& a=acceleration[b];
            const auto& twist=velocity[b];
            w.Jdot_v.segment<3>(leg*6)=a.v+a.w.cross(point)+twist.w.cross(twist.v+twist.w.cross(point));
            w.Jdot_v.segment<3>(leg*6+3)=a.w;
        }
    }

    void spin(int b,int axis,double c,double s) {
        const int a=(axis+1)%3,d=(axis+2)%3;
        const V3 next=c*rot[b].col(a)+s*rot[b].col(d);
        rot[b].col(d)=c*rot[b].col(d)-s*rot[b].col(a);
        rot[b].col(a)=next;
    }
};

MiniDynamics::MiniDynamics(double dt):impl_(std::make_unique<Impl>(dt)) {}
MiniDynamics::~MiniDynamics()=default;
void MiniDynamics::mechanics(const Pose& q,const Velocity& v,Mechanics& w) { impl_->kinematics(q,v,w); }

void MiniDynamics::linearize(const Pose& q,const Velocity& v,const Joints& u,
                             const Joints& kp,const Joints& kd,Linearization& out,int substeps) {
    auto& w=*impl_;
    const double dt=w.dt;
    constexpr double DAMPING=.05;  // Nms/rad, joints
    w.kinematics(q,v,w.mech);
    Vec<30> force=-w.mech.bias, a;
    force.tail<24>()+=u-DAMPING*v.tail<24>();
    a.setZero();
    w.floor.solve(w.rne,w.rot[7],w.pos[7],w.rot[13],w.pos[13],q[2],v,w.mech.M,force,a);
    Eigen::Map<Vec<30>>(w.qacc)=a;
    w.rne.derivative(&w.model,&w,w.rhs);
    w.floor.differentiate(w.rne,v,a,w.mech.M,w.rhs);
    for (int k=0;k<24;++k) {
        const int i=6+k;
        w.mech.M(i,i)+=dt*DAMPING;
        w.rhs(i,i)-=kp[k];
        w.rhs(i,30+i)-=kd[k]+DAMPING;
    }
    // Quaternion increment normalize([1, dt*omega/2]), as in the small simulator.
    const V3 h=.5*dt*(v.segment<3>(3)+dt*a.segment<3>(3));
    const Rotation shift=Eigen::Quaterniond(1.,-h.x(),-h.y(),-h.z()).normalized().toRotationMatrix();
    Rotation integral;
    integral << 1.,h.z(),-h.y(), -h.z(),1.,h.x(), h.y(),-h.x(),1.;
    integral/=1.+h.squaredNorm();
    detail::transition(w.model.parent,dt,w.mech.M,w.rhs,w.derivative,shift,integral,out,substeps,w.temp);
    for (int leg=0;leg<2;++leg) out.J.middleRows<3>(3*leg)=w.mech.J.middleRows<3>(6*leg);
}
}  // namespace codemimic::online
