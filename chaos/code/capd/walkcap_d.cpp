// Rigorous enclosure of the stride map of the simplest passive walker (Garcia et al. 1998) on parallelograms,
// for an interval of slopes, with CAPD (C^0 Lohner sets, nonlinear Poincare section).
//
// State (theta, thetadot, phi, phidot, gamma), gamma' = 0 (the slope is carried as a state variable so that
// its uncertainty is one more generator of the Lohner set).
//   theta'' = sin(theta - gamma),  phi'' = sin(theta - gamma) + theta'^2 sin(phi) - cos(theta - gamma) sin(phi).
// Heelstrike section h = phi - 2 theta = 0, crossed from - to + (h' > 0).
// Jump J(theta, thetadot) = (-theta, cos(2 theta) thetadot); lift L(theta, thetadot) = (theta, thetadot, 2 theta,
// (1 - cos 2theta) thetadot).
//
// Input (stdin), one job per line:
//   id  c0 c1  m  v1_0 v1_1 ... vm_0 vm_1  glo ghi
// = post-strike parallelogram { c + sum_i r_i v_i : r in [-1,1]^m } (m <= 3, doubles taken as exact),
//   slopes gamma in [glo, ghi] (doubles, exact).
// Output, one line per job:
//   id OK  y0 y1  t0 t1  n0 n1  wlo0 whi0 wlo1 whi1  Tlo Thi
// meaning: for every x in the parallelogram and every gamma in [glo,ghi], the stride map is defined (both
// heelstrike conventions select the same strike, strike time in [Tlo,Thi]) and
//   P(x, gamma) in y + w0 * t + w1 * n,  w0 in [wlo0, whi0], w1 in [wlo1, whi1]
// (y, t, n doubles, taken as exact).  Otherwise: id FAIL reason.
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include "capd/capdlib.h"
#include <cstdio>
#include <cstdlib>
// v2 (2026-12-08): numbers are exchanged with the Python driver as C99 hexadecimal floating literals.
// Parsing a hex literal with at most 53 significant bits and printing with %a are exact, independent of
// the floating-point rounding mode, so the decimal-conversion question does not arise.
static double RD(std::istringstream& in) { std::string s; in >> s; char* e = nullptr; double x = std::strtod(s.c_str(), &e);
  if (s.empty() || *e != 0) throw std::runtime_error("bad number token: " + s); return x; }
static std::string HX(double x) { char b[64]; std::snprintf(b, sizeof b, "%a", x); return std::string(b); }

using namespace capd;
using namespace std;

static const char* VF = "var:th,dth,z,dz,g;fun:dth,sin(th-g),dz,-sin(th-g)+(dth*dth-cos(th-g))*sin(z+2*th),0;";

static const int ORDER = 20;

struct Fail { string why; };

// Strong heelstrike-convention check (same conditions as the Arb modules of the earlier papers), on enclosures of
// all trajectories of the set.  Returns the strike window [Tlo, Thi].
static void conventionCheck(IMap& vf, const IVector& x, const IMatrix& C, const IVector& r0, const IVector& r,
                            interval& Tlo, interval& Thi) {
  IOdeSolver solver(vf, ORDER);
  C0Rect2Set set(x, C, r0, r);
  const int PIECES = 16;
  struct Rec { double tlo, thi; interval th, thd, h, hp; bool first; };
  vector<Rec> recs;
  bool first = true;
  double tcur = 0.0;
  for (int it = 0; it < 4000; ++it) {
    double t0 = rightBound(set.getCurrentTime());
    set.move(solver);
    const IOdeSolver::SolutionCurve& curve = solver.getCurve();
    interval hstep = curve.getRightDomain() - curve.getLeftDomain();
    bool done = false;
    for (int p = 0; p < PIECES; ++p) {
      interval s = interval(curve.getLeftDomain()) + hstep * interval(p, p + 1) / PIECES;
      IVector v = curve(s);
      interval th = v[0], h = v[2];
      interval hp = v[3];
      interval tt = interval(t0) + s - curve.getLeftDomain();
      recs.push_back({tt.leftBound(), tt.rightBound(), th, v[1], h, hp, first && p == 0});
      // stop once the set is past the strike: theta < 0 and h > 0 on a piece after t > 1
      if (tt.leftBound() > 1.0 && th < 0 && h > 0) { done = true; break; }
    }
    first = false;
    tcur = rightBound(set.getCurrentTime());
    if (done) break;
    if (tcur > 8.0) throw Fail{"no strike before t=8"};
  }
  if (recs.empty() || !(recs.back().th < 0 && recs.back().h > 0)) throw Fail{"strike not reached"};
  // window: first piece (after t>1) in which h is not certainly negative while theta<0 is possible
  size_t k0 = recs.size();
  for (size_t i = 0; i < recs.size(); ++i)
    if (recs[i].tlo > 1.0 && !(recs[i].h < 0) && !(recs[i].th > 0)) { k0 = i; break; }
  if (k0 == recs.size()) throw Fail{"window not found"};
  double wlo = recs[k0].tlo, whi = recs.back().thi;
  double cut = wlo - 0.25;
  for (size_t i = 0; i < recs.size(); ++i) {
    const Rec& R = recs[i];
    bool good;
    if (R.thi < cut)
      good = (R.h < 0) || (R.h > 0) || ((R.th > 0) && (R.hp < 0) && (R.thd < 0)) || (R.first && (R.hp > 0));
    else
      good = (R.th < 0) && (R.hp > 0);
    if (!good) {
      ostringstream o; o << "convention check failed at t=" << R.tlo << " th=" << R.th << " thd=" << R.thd << " h=" << R.h << " hp=" << R.hp;
      throw Fail{o.str()};
    }
  }
  Tlo = interval(wlo); Thi = interval(whi);
}

static IVector lift(const IVector& y, interval g) {
  IVector x(5);
  x[0] = y[0]; x[1] = y[1]; x[2] = 0; x[3] = -(1 + cos(2 * y[0])) * y[1]; x[4] = g;
  return x;
}

static void job(IMap& vf, IMap& vf2, ICoordinateSection& sec, const string& line, bool detmode = false) {
  istringstream in(line);
  string id;
  if (detmode) { string tag; in >> tag; } double c0, c1; int m;
  in >> id; c0 = RD(in); c1 = RD(in); in >> m;                   // generator 0 = slope generator
  vector<double> V(2 * m);
  for (int i = 0; i < 2 * m; ++i) V[i] = RD(in);
  double glo = RD(in), ghi = RD(in);
  try {
    if (m < 1 || m > 8) throw Fail{"need 1..8 generators (gen 0 = slope generator)"};
    interval G(glo, ghi);
    interval gm = interval(mid(G).leftBound());
    interval gdev = G - gm;
    double rg = std::max<double>(-gdev.leftBound(), gdev.rightBound());
    IVector c(2); c[0] = c0; c[1] = c1;
    // generators in (theta0, thetadot0, gamma)-space
    vector<IVector> g3;
    for (int i = 0; i < m; ++i) { IVector v(3); v[0] = V[2*i]; v[1] = V[2*i+1]; v[2] = (i == 0 ? interval(rg) : interval(0)); g3.push_back(v); }
    IVector Y(2); Y[0] = c[0]; Y[1] = c[1];
    for (int i = 0; i < m; ++i) { Y[0] += g3[i][0] * interval(-1, 1); Y[1] += g3[i][1] * interval(-1, 1); }
    IVector D(2); D[0] = Y[0] - c[0]; D[1] = Y[1] - c[1];
    auto DLf = [](const IVector& y) {          // 5x3 derivative of (theta0,thetadot0,gamma) -> 5d initial state
      IMatrix L(5, 3); L[0][0] = 1; L[1][1] = 1;
      L[3][0] = 2 * sin(2 * y[0]) * y[1]; L[3][1] = -(1 + cos(2 * y[0])); L[4][2] = 1; return L; };
    // ---- initial 5d Lohner set ----
    IVector xc = lift(c, gm);
    IMatrix DLc = DLf(c);
    interval q11 = 4 * cos(2 * Y[0]) * Y[1], q12 = 2 * sin(2 * Y[0]);
    interval rem4 = 0.5 * (q11 * D[0] * D[0] + 2 * q12 * D[0] * D[1]);
    IMatrix C(5, 5); IVector r0(5), r(5);
    IVector x(5);
    for (int k = 0; k < 5; ++k) { x[k] = mid(xc[k]); r[k] = xc[k] - x[k]; }
    for (int i = 0; i < m; ++i) {
      IVector col = DLf(Y) * g3[i];
      if (i < 5) { IVector cm0 = DLc * g3[i]; for (int k = 0; k < 5; ++k) C[k][i] = cm0[k]; r0[i] = interval(-1, 1); r += (col - cm0) * interval(-1, 1); }
      else r += col * interval(-1, 1);
    }
    IMatrix Cm = midMatrix(C);
    r += (C - Cm) * r0;
    C = Cm;
    // ---- convention check on the whole set ----
    interval Tlo, Thi;
    conventionCheck(vf, x, C, r0, r, Tlo, Thi);
    // ---- centre: value and derivative ----
    IOdeSolver solver(vf, ORDER);
    IPoincareMap pm(solver, sec, poincare::MinusPlus);
    interval rtc;
    C1Rect2Set cset(xc);
    IMatrix Dphic(5, 5);
    IVector yc = pm(cset, Dphic, rtc);
    if (!(rtc.leftBound() >= Tlo.leftBound() && rtc.rightBound() <= Thi.rightBound()))
      throw Fail{"centre return time outside window"};
    IMatrix DPc = pm.computeDP(yc, Dphic, rtc);
    auto DJf = [](const IVector& z) { IMatrix A(2, 2); A[0][0] = -1; A[0][1] = 0; A[1][0] = -2 * sin(2 * z[0]) * z[1]; A[1][1] = cos(2 * z[0]); return A; };
    IMatrix DPc2(2, 5); for (int i = 0; i < 2; ++i) for (int j = 0; j < 5; ++j) DPc2[i][j] = DPc[i][j];
    IMatrix DFc = DJf(yc) * (DPc2 * DLc);            // 2x3
    IVector Jc(2); Jc[0] = -yc[0]; Jc[1] = cos(2 * yc[0]) * yc[1];
    // ---- second derivatives over the set (C^2 Lohner) ----
    IC2OdeSolver solver2(vf2, ORDER);
    IC2PoincareMap pm2(solver2, sec, poincare::MinusPlus);
    C2Rect2Set set2(x, C, r0, r);
    IMatrix Dphi(5, 5); IHessian Hphi(5, 5);
    interval rts;
    IVector ys = pm2(set2, Dphi, Hphi, rts);
    if (!(rts.leftBound() >= Tlo.leftBound() && rts.rightBound() <= Thi.rightBound()))
      throw Fail{"set return time outside window"};
    IMatrix DPs(5, 5); IHessian HPs(5, 5);
    pm2.computeDP(ys, Dphi, Hphi, DPs, HPs, rts);   // Taylor coefficients
    IMatrix DLs = DLf(Y);
    if (detmode) {
      // local-homeomorphism test: q(x) = D(theta at strike)(x) . v(x), v = theta-flow field (thd, sin(th-g), 0) in
      // (theta, thetadot, gamma) coordinates.  Mean value form: q(B) in q(c) + sum_k dq/dx_k(B) [-h_k, h_k], with
      // dq/dx_k = D^2 f(v, e_k) + Df Dv e_k,  f = P_0 o L,  D^2 f(a,b) = D^2P_0(DL a, DL b) + DP_0[3] D^2 q(a,b).
      // The generators are axis-aligned here: gen 0 = slope, gens 1.. = (h0,0), (0,h1).
      interval G3 = gm + interval(-rg, rg);
      IVector Yg(3); Yg[0] = Y[0]; Yg[1] = Y[1]; Yg[2] = G3;
      IVector vB(3); vB[0] = Y[1]; vB[1] = sin(Y[0] - G3); vB[2] = 0;
      IVector vc(3); vc[0] = c[1]; vc[1] = sin(interval(c[0]) - gm); vc[2] = 0;
      IVector avc = DLc * vc;
      interval qc = 0; for (int l = 0; l < 5; ++l) qc += DPc[0][l] * avc[l];
      // crude enclosure (for comparison)
      IVector a5 = DLs * vB;
      interval qcrude = 0; for (int l = 0; l < 5; ++l) qcrude += DPs[0][l] * a5[l];
      // half-widths along the three coordinates
      double hk[3] = {0, 0, rg};
      for (int i = 1; i < m; ++i) { hk[0] += fabs(V[2*i]); hk[1] += fabs(V[2*i+1]); }
      hk[0] += fabs(V[0]); hk[1] += fabs(V[1]);
      interval qmv = qc;
      for (int k = 0; k < 3; ++k) {
        IVector ek(3); ek[0] = 0; ek[1] = 0; ek[2] = 0; ek[k] = 1;
        IVector A = DLs * vB, B = DLs * ek;
        interval d2 = 0;
        for (int p = 0; p < 5; ++p) for (int q = 0; q < 5; ++q) d2 += (p == q ? interval(2) : interval(1)) * HPs(0, p, q) * A[p] * B[q];
        // D^2 L component 3: q11 a0 b0 + q12 (a0 b1 + a1 b0)
        interval q11 = 4 * cos(2 * Y[0]) * Y[1], q12 = 2 * sin(2 * Y[0]);
        d2 += DPs[0][3] * (q11 * vB[0] * ek[0] + q12 * (vB[0] * ek[1] + vB[1] * ek[0]));
        // Dv e_k = (e1, cos(th-g)(e0 - e2), 0)
        IVector dv(3); dv[0] = ek[1]; dv[1] = cos(Y[0] - G3) * (ek[0] - ek[2]); dv[2] = 0;
        IVector Bd = DLs * dv;
        interval d1 = 0; for (int l = 0; l < 5; ++l) d1 += DPs[0][l] * Bd[l];
        qmv += (d2 + d1) * interval(-hk[k], hk[k]);
      }
      interval q; if (!intersection(qmv, qcrude, q)) throw Fail{"empty q intersection"};
      ostringstream o; o.precision(17);
      o << id << " OK " << HX(q.leftBound()) << " " << HX(q.rightBound()) << " " << HX(qcrude.leftBound()) << " " << HX(qcrude.rightBound()) << " " << HX(Tlo.leftBound()) << " " << HX(Thi.rightBound());
      cout << o.str() << "\n"; cout.flush(); return;
    }
    vector<IVector> a, bpre;
    for (int i = 0; i < m; ++i) {
      IVector ai = DLs * g3[i]; a.push_back(ai);
      IVector bi(2); for (int k = 0; k < 2; ++k) { bi[k] = 0; for (int l = 0; l < 5; ++l) bi[k] += DPs[k][l] * ai[l]; }
      bpre.push_back(bi);
    }
    IMatrix DJs = DJf(ys);
    IVector R(2); R[0] = 0; R[1] = 0;
    for (int i = 0; i < m; ++i) for (int j = i; j < m; ++j) {
      // bilinear second-order Taylor term of F at (g_i, g_j); for i<j the pair occurs twice (i,j),(j,i)
      IVector Bsec(2);
      for (int k = 0; k < 2; ++k) {
        interval acc = 0;
        for (int p = 0; p < 5; ++p) for (int q = 0; q < 5; ++q) acc += (p == q ? interval(1) : interval(0.5)) * HPs(k, p, q) * a[i][p] * a[j][q];  // CAPD stores Taylor coefficients c_pq (p<=q): f = ... + sum_{p<=q} c_pq h_p h_q
        Bsec[k] = acc;
      }
      // lift: 0.5 D^2 q (d_i, d_j), q = -(1+cos2th) thd (same Hessian as (1-cos2th) thd)  -> enters component 3 of the 5d state
      interval L2 = 0.5 * (q11 * g3[i][0] * g3[j][0] + q12 * (g3[i][0] * g3[j][1] + g3[i][1] * g3[j][0]));
      IVector inner(2);
      for (int k = 0; k < 2; ++k) inner[k] = Bsec[k] + DPs[k][3] * L2;
      IVector term = DJs * inner;
      // jump: 0.5 D^2 J2 (b_i, b_j)
      interval Jq11 = -4 * cos(2 * ys[0]) * ys[1], Jq12 = -2 * sin(2 * ys[0]);
      term[1] += 0.5 * (Jq11 * bpre[i][0] * bpre[j][0] + Jq12 * (bpre[i][0] * bpre[j][1] + bpre[i][1] * bpre[j][0]));
      if (i == j) for (int k = 0; k < 2; ++k) R[k] += term[k] * interval(0, 1);
      else for (int k = 0; k < 2; ++k) R[k] += 2 * term[k] * interval(-1, 1);
    }
    // ---- linear part and output ----
    IVector cm(2), err(2);
    for (int k = 0; k < 2; ++k) { cm[k] = mid(Jc[k]); err[k] = Jc[k] - cm[k] + R[k]; }
    ostringstream o; o.precision(17);
    o << id << " OK " << HX(cm[0].leftBound()) << " " << HX(cm[1].leftBound()) << " " << m;
    for (int i = 0; i < m; ++i) {
      IVector v = DFc * g3[i];
      double a0 = mid(v[0]).leftBound(), a1 = mid(v[1]).leftBound();
      err[0] += (v[0] - interval(a0)) * interval(-1, 1);
      err[1] += (v[1] - interval(a1)) * interval(-1, 1);
      o << " " << HX(a0) << " " << HX(a1);
    }
    o << " " << HX(err[0].leftBound()) << " " << HX(err[0].rightBound()) << " " << HX(err[1].leftBound()) << " " << HX(err[1].rightBound())
      << " " << HX(Tlo.leftBound()) << " " << HX(Thi.rightBound());
    cout << o.str() << "\n";
  } catch (Fail& f) {
    cout << id << " FAIL " << f.why << "\n";
  } catch (exception& e) {
    string s = e.what(); for (auto& ch : s) if (ch == '\n') ch = ' ';
    cout << id << " FAIL capd: " << s.substr(0, 200) << "\n";
  }
  cout.flush();
}

// Check-only job: heelstrike conventions + injectivity condition on all trajectories from a parallelogram.
static void checkjob(IMap& vf, const string& line) {
  istringstream in(line);
  string tag, id; double c0, c1; int m;
  in >> tag >> id; c0 = RD(in); c1 = RD(in); in >> m;
  vector<double> V(2 * m);
  for (int i = 0; i < 2 * m; ++i) V[i] = RD(in);
  double glo = RD(in), ghi = RD(in);
  try {
    interval G(glo, ghi);
    IVector Y(2); Y[0] = c0; Y[1] = c1;
    for (int i = 0; i < m; ++i) { Y[0] += interval(V[2*i]) * interval(-1, 1); Y[1] += interval(V[2*i+1]) * interval(-1, 1); }
    IVector X = lift(Y, G);                      // box enclosure of the lifted set
    IVector x(5), r(5);
    for (int k = 0; k < 5; ++k) { x[k] = mid(X[k]); r[k] = X[k] - x[k]; }
    IMatrix C(5, 5); IVector r0(5);
    for (int k = 0; k < 5; ++k) { C[k][k] = 1; r0[k] = r[k]; r[k] = 0; }
    interval Tlo, Thi;
    conventionCheck(vf, x, C, r0, r, Tlo, Thi);
    ostringstream o; o.precision(17);
    o << id << " OK " << HX(Tlo.leftBound()) << " " << HX(Thi.rightBound());
    cout << o.str() << "\n";
  } catch (Fail& f) {
    cout << id << " FAIL " << f.why << "\n";
  } catch (exception& e) {
    string s = e.what(); for (auto& ch : s) if (ch == '\n') ch = ' ';
    cout << id << " FAIL capd: " << s.substr(0, 200) << "\n";
  }
  cout.flush();
}

int main() {
  cout.precision(17);
  IMap vf(VF);
  IMap vf2(VF, 2);
  ICoordinateSection sec(5, 2);
  string line;
  while (getline(cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    if (line[0] == 'C' && line[1] == ' ') checkjob(vf, line);
    else if (line[0] == 'D' && line[1] == ' ') job(vf, vf2, sec, line, true);
    else job(vf, vf2, sec, line);
  }
  return 0;
}
