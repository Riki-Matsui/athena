//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file binary_plummer.cpp
//! \brief Multigrid Poisson solver test: a binary of two Plummer spheres.
//!
//! A smooth-source variant of binary_gravity.cpp.  That problem uses two *uniform*
//! spheres, whose density is discontinuous at the surface; there \f$\nabla^2\rho\f$ is
//! unbounded, so the leading truncation error of the 7-point Laplacian,
//! \f$(\Delta x^2/12)\nabla^4\phi = (\Delta x^2/12)4\pi G\nabla^2\rho\f$, does not scale
//! as \f$\Delta x^2\f$ near the surface and the peak error converges at only ~1.2 order.
//!
//! Replacing each sphere by a Plummer profile makes the source \f$C^\infty\f$ while
//! keeping an exact closed-form solution, so the solver should recover 2nd order
//! everywhere provided the core radius is resolved (>~ 8 cells; see below):
//!
//!   rho_i(r) = 3 m_i / (4 pi a^3) * (1 + r^2/a^2)^(-5/2)
//!   phi_i(r) = -G m_i / sqrt(r^2 + a^2)
//!   g_i(r)   = -G m_i * r_vec / (r^2 + a^2)^(3/2)
//!
//! Caveat: a Plummer profile has an infinite tail, so a little mass always falls outside
//! the domain and the multipole boundary condition (which assumes vacuum outside) leaves
//! a resolution-independent offset in phi.  The fraction outside radius R is
//! ~ (3/2)(a/R)^2, so keep a/R small; the run prints the sampled mass so the size of this
//! floor can be checked directly.
//!
//! Unlike binary_gravity.cpp this problem does NOT rescale the sampled density to the
//! exact total mass: rescaling would tilt the whole profile away from the analytic
//! solution being measured.
//========================================================================================

// C headers

// C++ headers
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../gravity/gravity.hpp"
#include "../gravity/mg_gravity.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../multigrid/multigrid.hpp"
#include "../parameter_input.hpp"

#ifdef OPENMP_PARALLEL
#include <omp.h>
#endif

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

#if SELF_GRAVITY_ENABLED != 2
#error "This problem generator requires the Multigrid gravity solver."
#endif

#if MAGNETIC_FIELDS_ENABLED
#error "This problem generator does not support magnetic fields."
#endif

namespace {
Real four_pi_G, gconst, aplum;
Real m1, m2, xc1, xc2;

//----------------------------------------------------------------------------------------
//! \fn Real PlummerRho(Real r2, Real m)
//! \brief Plummer density at squared distance r2 from a component of mass m

Real PlummerRho(Real r2, Real m) {
  Real q = 1.0 + r2/(aplum*aplum);
  return 3.0*m/(4.0*PI*aplum*aplum*aplum)/(q*q*std::sqrt(q));
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//! \brief reads the binary and Plummer parameters

void Mesh::InitUserMeshData(ParameterInput *pin) {
  four_pi_G = pin->GetReal("problem", "four_pi_G");
  gconst = four_pi_G/(4.0*PI);
  aplum = pin->GetReal("problem", "a_plummer");
  m1 = pin->GetOrAddReal("problem", "m1", 2.0);
  m2 = pin->GetOrAddReal("problem", "m2", 1.0);
  xc1 = pin->GetOrAddReal("problem", "xc1", 6.0/1024.0);
  xc2 = pin->GetOrAddReal("problem", "xc2", -12.0/1024.0);
  SetFourPiG(four_pi_G);
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//! \brief sets the superposition of two Plummer spheres, sampled at cell centres

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  for (int k = ks; k <= ke; ++k) {
    Real z = pcoord->x3v(k);
    for (int j = js; j <= je; ++j) {
      Real y = pcoord->x2v(j);
      for (int i = is; i <= ie; ++i) {
        Real x = pcoord->x1v(i);
        Real r1sq = SQR(x-xc1) + SQR(y) + SQR(z);
        Real r2sq = SQR(x-xc2) + SQR(y) + SQR(z);
        phydro->u(IDN,k,j,i) = PlummerRho(r1sq, m1) + PlummerRho(r2sq, m2);
        phydro->u(IM1,k,j,i) = 0.0;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = phydro->u(IDN,k,j,i);
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void Mesh::UserWorkAfterLoop(ParameterInput *pin)
//! \brief times the Poisson solver and measures the error against the exact solution
//!
//! Active only when nlim == 0.  The diagnostics are written into the conserved array so
//! they can be dumped: IM1 = relative potential error, IM2 = solver repeatability,
//! IM3 = relative acceleration error, IEN = exact potential.

void Mesh::UserWorkAfterLoop(ParameterInput *pin) {
  if (nlim != 0) return;

  MeshBlock *pmb = my_blocks(0);
  int is = pmb->is, ie = pmb->ie;
  int js = pmb->js, je = pmb->je;
  int ks = pmb->ks, ke = pmb->ke;

  int ncycle = pin->GetOrAddInteger("problem", "ncycle", 1);
  if (Globals::my_rank == 0) {
    std::cout << "=====================================================" << std::endl;
    std::cout << "Call Poisson Solver  " << ncycle << " times          " << std::endl;
    std::cout << "=====================================================" << std::endl;
  }

#ifdef MPI_PARALLEL
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  clock_t tstart = clock();

  // keep the first solution so repeated solves can be compared against it
  AthenaArray<Real> nsol;
  nsol.NewAthenaArray(nblocal, pmb->ncells3, pmb->ncells2, pmb->ncells1);
  for (int b = 0; b < nblocal; ++b) {
    pmb = my_blocks(b);
    for (int k = 0; k < pmb->ncells3; ++k) {
      for (int j = 0; j < pmb->ncells2; ++j) {
        for (int i = 0; i < pmb->ncells1; ++i)
          nsol(b,k,j,i) = pmb->pgrav->phi(k,j,i);
      }
    }
  }
  for (int n = 0; n < ncycle; ++n) {
    for (int b = 0; b < nblocal; ++b)
      my_blocks(b)->pgrav->phi.ZeroClear();
    pmgrd->Solve(1);
  }

  clock_t tstop = clock();
  float cpu_time = (tstop > tstart ? static_cast<Real>(tstop-tstart) : 1.0)
                 / static_cast<Real>(CLOCKS_PER_SEC);
  std::int64_t zones = GetTotalCells();

  if (Globals::my_rank == 0) {
    std::cout << "number of zones in Mesh = " << zones << std::endl;
    std::cout << "Mesh configuration = " << mesh_size.nx1 << "x"
              << mesh_size.nx2 << "x" << mesh_size.nx3 << std::endl;
    std::cout << "MeshBlock configuration = " << pmb->block_size.nx1 << "x"
              << pmb->block_size.nx2 << "x" << pmb->block_size.nx3 << std::endl;
    std::cout << "number of processors = " << Globals::nranks << std::endl;
    std::cout << "cpu time used/cycle  = " << cpu_time/static_cast<Real>(ncycle)
              << std::endl;
    std::cout << "zone-cycles/cpu_second = "
              << static_cast<double>(zones)*ncycle/cpu_time << std::endl;
    std::cout << "=====================================================" << std::endl;
  }

  // ---- error analysis -----------------------------------------------------------------
  Real perrsum = 0.0, aerrsum = 0.0, mass = 0.0, tvolsum = 0.0;
  Real pemax = 0.0, aemax = 0.0, nemax = 0.0, defmax = 0.0;
  for (int b = 0; b < nblocal; ++b) {
    pmb = my_blocks(b);
    Hydro *phydro = pmb->phydro;
    Gravity *pgrav = pmb->pgrav;
    Coordinates *pcoord = pmb->pcoord;
    Real vol = pcoord->dx1f(is)*pcoord->dx2f(js)*pcoord->dx3f(ks);
    for (int k = ks; k <= ke; ++k) {
      Real z = pcoord->x3v(k);
      for (int j = js; j <= je; ++j) {
        Real y = pcoord->x2v(j);
        for (int i = is; i <= ie; ++i) {
          Real x = pcoord->x1v(i);
          Real dx = pcoord->dx1f(i);
          Real dy = pcoord->dx2f(j);
          Real dz = pcoord->dx3f(k);

          Real s1 = SQR(x-xc1) + SQR(y) + SQR(z) + SQR(aplum);
          Real s2 = SQR(x-xc2) + SQR(y) + SQR(z) + SQR(aplum);
          Real q1 = gconst*m1/(s1*std::sqrt(s1));
          Real q2 = gconst*m2/(s2*std::sqrt(s2));

          Real pot0 = -gconst*m1/std::sqrt(s1) - gconst*m2/std::sqrt(s2);
          Real ax0 = -q1*(x-xc1) - q2*(x-xc2);
          Real ay0 = -q1*y - q2*y;
          Real az0 = -q1*z - q2*z;

          Real ax = -(pgrav->phi(k,j,i+1) - pgrav->phi(k,j,i-1))/(2.0*dx);
          Real ay = -(pgrav->phi(k,j+1,i) - pgrav->phi(k,j-1,i))/(2.0*dy);
          Real az = -(pgrav->phi(k+1,j,i) - pgrav->phi(k-1,j,i))/(2.0*dz);

          Real perr = (pot0 - pgrav->phi(k,j,i))/pot0;
          Real perr2 = (nsol(b,k,j,i) - pgrav->phi(k,j,i))/pot0;
          Real aerr = std::sqrt((SQR(ax-ax0) + SQR(ay-ay0) + SQR(az-az0))
                              / (SQR(ax0) + SQR(ay0) + SQR(az0)));

          perrsum += std::abs(perr)*vol;
          aerrsum += aerr*vol;
          mass += phydro->u(IDN,k,j,i)*vol;
          tvolsum += vol;
          pemax = std::max(pemax, std::abs(perr));
          aemax = std::max(aemax, aerr);
          nemax = std::max(nemax, std::abs(perr2));
          if (pgrav->output_defect)
            defmax = std::max(defmax, std::abs(pgrav->def(k,j,i)));

          phydro->u(IM1,k,j,i) = perr;
          phydro->u(IM2,k,j,i) = perr2;
          phydro->u(IM3,k,j,i) = aerr;
          phydro->u(IEN,k,j,i) = pot0;
        }
      }
    }
  }
#ifdef MPI_PARALLEL
  MPI_Allreduce(MPI_IN_PLACE, &perrsum, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &aerrsum, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &mass, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tvolsum, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &pemax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &aemax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &nemax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &defmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif

  // NOTE: binary_gravity.cpp prints sqrt(<|rel err|>) but labels it "L2"; the means below
  // are the volume-weighted mean of |relative error| itself, without the square root.
  Real perrmean = perrsum/tvolsum;
  Real aerrmean = aerrsum/tvolsum;

  if (Globals::my_rank == 0) {
    std::cout << std::scientific
              << std::setprecision(std::numeric_limits<Real>::max_digits10 - 1);
    std::cout << "=====================================================" << std::endl;
    std::cout << "Plummer a             : " << aplum << std::endl;
    std::cout << "Potential mean|rel|   : " << perrmean << std::endl;
    std::cout << "Potential max|rel|    : " << pemax << std::endl;
    std::cout << "Accel     mean|rel|   : " << aerrmean << std::endl;
    std::cout << "Accel     max|rel|    : " << aemax << std::endl;
    std::cout << "Max Discretized Error : " << nemax << std::endl;
    std::cout << "Max Defect            : " << defmax << std::endl;
    std::cout << "Sampled mass / exact  : " << mass/(m1+m2) << std::endl;
    std::cout << "=====================================================" << std::endl;
  }
  return;
}
