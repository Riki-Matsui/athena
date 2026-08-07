//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file boss_bodenheimer.cpp
//! \brief Boss & Bodenheimer (1979) rotating-collapse / fragmentation test.
//!
//! A uniform-density, uniformly rotating sphere carrying an m = 2 azimuthal density
//! perturbation of *constant* amplitude, embedded in a low-density static ambient
//! medium, collapsing isothermally.  The standard modern variant (Burkert &
//! Bodenheimer 1993; Truelove et al. 1998) uses a 10% perturbation.
//!
//! Derived from collapse.cpp (Tomida & Stone 2023), which solves a *different*
//! problem: a Bonnor-Ebert sphere whose m = 2 seed is weighted by (r/R)^2 and so
//! vanishes at the centre, with a barotropic EOS that halts the collapse at a first
//! hydrostatic core.  Three things change here:
//!   1. uniform density inside R, explicit ambient outside  (collapse.cpp clamps r
//!      to R, which for a uniform profile would leave no cloud boundary at all)
//!   2. m = 2 amplitude constant in radius -- the seed must exist where it collapses
//!   3. mass normalisation for a uniform sphere, (4/3) pi R^3, not the BE mass
//!
//! Units: 4 pi G = 1, c_s = 1, rho_cloud = 1.  In these units the two dimensionless
//! numbers that define the test reduce to
//!       alpha = E_thermal / |E_grav| = (15/2) / R^2      ->  R     = sqrt(7.5/alpha)
//!       beta  = E_rot     / |E_grav| = Omega^2           ->  Omega = sqrt(beta)
//! so alpha and beta are the natural inputs and the geometry follows.  The canonical
//! test is alpha = 0.26, beta = 0.16, which gives R = 5.371, Omega = 0.4 and
//! Omega * t_ff = 0.770.

// C headers

// C++ headers
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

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

#if SELF_GRAVITY_ENABLED != 2
#error "This problem generator requires the Multigrid gravity solver."
#endif

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

#if MAGNETIC_FIELDS_ENABLED
#error "This problem generator does not support magnetic fields."
#endif

namespace {

// dimension-less constants
constexpr Real four_pi_G = 1.0;

// dimensional constants
constexpr Real pi   = M_PI;
// Isothermal sound speed at 10 K adopted by the BB79 test (mu ~ 3).  This is the
// value that reproduces the canonical M = 1 Msun, R = 5e16 cm, rho = 3.8e-18 g/cm^3
// cloud; collapse.cpp uses 1.9e4 for a lighter mean molecular weight.
constexpr Real cs10 = 1.66e4;       // cm / s
constexpr Real msun = 1.9891e33;    // solar mass, g
constexpr Real pc   = 3.0857000e18; // parsec, cm
constexpr Real au   = 1.4959787e13; // astronomical unit, cm
constexpr Real yr   = 3.15569e7;    // year, s
constexpr Real G    = 6.67259e-8;   // gravitational constant, dyn cm^2 g^-2

// units in cgs
Real m0, v0, t0, l0, rho0;

// parameters and derivatives
Real mass, temp, alpha, beta, amp, damb, rhocrit;
Real rcloud, omega, cloudmass;

// AMR parameter
Real njeans; // Real is used intentionally
} // namespace


//! Mask the Poisson source outside the initial sphere, so the multipole boundary
//! condition does not pick up the ambient medium near the domain edges.
void SourceMask(AthenaArray<Real> &src, int is, int ie, int js, int je,
                int ks, int ke, const MGCoordinates &coord) {
  const Real rc2 = rcloud*rcloud;
  for (int k=ks; k<=ke; ++k) {
    Real z = coord.x3v(k);
    for (int j=js; j<=je; ++j) {
      Real y = coord.x2v(j);
      for (int i=is; i<=ie; ++i) {
        Real x = coord.x1v(i);
        if (x*x + y*y + z*z > rc2)
          src(k, j, i) = 0.0;
      }
    }
  }
  return;
}


//! Refine where the local Jeans length is resolved by fewer than njeans cells.
//! Identical in form to collapse.cpp: with 4 pi G = 1, lambda_J = 2 pi sqrt(gamma P)/rho.
int JeansCondition(MeshBlock *pmb) {
  Real njmin = 1e300;
  const Real dx = pmb->pcoord->dx1f(0); // assuming uniform cubic cells
  const Real gamma = pmb->peos->GetGamma();
  const Real fac = 2.0 * pi * std::sqrt(gamma) / dx;
  for (int k = pmb->ks-NGHOST; k<=pmb->ke+NGHOST; ++k) {
    for (int j = pmb->js-NGHOST; j<=pmb->je+NGHOST; ++j) {
      for (int i = pmb->is-NGHOST; i<=pmb->ie+NGHOST; ++i) {
        Real nj = std::sqrt(pmb->phydro->w(IPR,k,j,i)) / pmb->phydro->w(IDN,k,j,i);
        njmin = std::min(njmin, nj);
      }
    }
  }
  njmin *= fac;
  if (njmin < njeans)
    return 1;
  if (njmin > njeans * 2.5)
    return -1;
  return 0;
}


//! Hold the ambient medium static and put the gas on the barotropic relation.
//! With rhocrit set far above any density reached, this is simply isothermal.
void Cooling(MeshBlock *pmb, const Real time, const Real dt,
             const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
             const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
             AthenaArray<Real> &cons_scalar) {
  const Real gm1 = pmb->peos->GetGamma() - 1.0;
  const Real igm1 = 1.0 / gm1;

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    Real z = pmb->pcoord->x3v(k);
    for (int j=pmb->js; j<=pmb->je; ++j) {
      Real y = pmb->pcoord->x2v(j);
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real x = pmb->pcoord->x1v(i);
        if (std::sqrt(SQR(x) + SQR(y) + SQR(z)) > rcloud) {
          cons(IM1,k,j,i) = 0.0;
          cons(IM2,k,j,i) = 0.0;
          cons(IM3,k,j,i) = 0.0;
        }
      }
    }
  }

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real ke = 0.5 / cons(IDN,k,j,i)
                * (SQR(cons(IM1,k,j,i)) + SQR(cons(IM2,k,j,i)) + SQR(cons(IM3,k,j,i)));
        Real te = igm1 * cons(IDN,k,j,i)
                * std::sqrt(1.0 + std::pow(cons(IDN,k,j,i)/rhocrit, 2.0*gm1));
        cons(IEN,k,j,i) = te + ke;
      }
    }
  }
  return;
}


//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//========================================================================================

void Mesh::InitUserMeshData(ParameterInput *pin) {
  SetFourPiG(four_pi_G); // 4 pi G = 1
  mass  = pin->GetReal("problem", "mass");           // solar mass
  temp  = pin->GetReal("problem", "temperature");    // K
  alpha = pin->GetReal("problem", "alpha");          // E_thermal / |E_grav|
  beta  = pin->GetReal("problem", "beta");           // E_rot     / |E_grav|
  amp   = pin->GetOrAddReal("problem", "amp", 0.1);  // m = 2 amplitude
  damb  = pin->GetOrAddReal("problem", "damb", 0.01); // ambient / cloud density

  // geometry follows from alpha and beta in these units
  rcloud    = std::sqrt(7.5/alpha);
  omega     = std::sqrt(beta);
  cloudmass = 4.0/3.0*pi*rcloud*rcloud*rcloud;

  v0   = cs10 * std::sqrt(temp/10.0);
  m0   = mass * msun / cloudmass;
  rho0 = (v0*v0*v0*v0*v0*v0) / (m0*m0) / (64.0*pi*pi*pi*G*G*G);
  t0   = 1.0/std::sqrt(4.0*pi*G*rho0);
  l0   = v0 * t0;

  rhocrit = pin->GetOrAddReal("problem", "rhocrit", 1.0e-3) / rho0;

  Real tff = pi*std::sqrt(3.0/8.0);   // uniform sphere, rho = 1, 4 pi G = 1

  if (Globals::my_rank == 0 && ncycle == 0) {
    std::cout << std::endl
      << "---  Boss & Bodenheimer (1979) rotating collapse  ---" << std::endl
      << "alpha = E_th/|E_g|  : " << alpha     << std::endl
      << "beta  = E_rot/|E_g| : " << beta      << std::endl
      << "m=2 perturbation    : " << amp       << std::endl
      << "Omega * t_ff        : " << omega*tff << std::endl << std::endl
      << "---  Dimensionless  ---" << std::endl
      << "Cloud radius        : " << rcloud    << std::endl
      << "Cloud mass          : " << cloudmass << std::endl
      << "Angular velocity    : " << omega     << std::endl
      << "Free fall time      : " << tff       << std::endl
      << "Ambient density     : " << damb      << std::endl
      << "rho_crit            : " << rhocrit   << std::endl << std::endl
      << "---  Dimensional  ---" << std::endl
      << "Total mass          : " << mass       << " \t\t[Msun]" << std::endl
      << "Temperature         : " << temp       << " \t\t[K]" << std::endl
      << "Sound speed         : " << v0         << " \t\t[cm s^-1]" << std::endl
      << "Cloud density       : " << rho0       << " \t[g cm^-3]" << std::endl
      << "Cloud radius        : " << rcloud*l0  << " \t[cm]" << std::endl
      << "Cloud radius        : " << rcloud*l0/au << " \t\t[au]" << std::endl
      << "Angular velocity    : " << omega/t0   << " \t[s^-1]" << std::endl
      << "Free fall time      : " << tff*t0/yr  << " \t\t[yr]" << std::endl << std::endl
      << "---  Units  ---" << std::endl
      << "Mass                : " << m0    << " \t[g]" << std::endl
      << "Length              : " << l0    << " \t[cm]" << std::endl
      << "Time                : " << t0    << " \t[s]" << std::endl
      << "Density             : " << rho0  << " \t[g cm^-3]" << std::endl << std::endl;
  }

  EnrollUserMGGravitySourceMaskFunction(SourceMask);

  if (NON_BAROTROPIC_EOS)
    EnrollUserExplicitSourceFunction(Cooling);

  if (adaptive) {
    njeans = pin->GetReal("problem", "njeans");
    EnrollUserRefinementCondition(JeansCondition);
  }

  return;
}

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//========================================================================================

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real igm1 = 1.0 / (peos->GetGamma() - 1.0);

  for (int k=ks; k<=ke; ++k) {
    Real z = pcoord->x3v(k);
    for (int j=js; j<=je; ++j) {
      Real y = pcoord->x2v(j);
      for (int i=is; i<=ie; ++i) {
        Real x = pcoord->x1v(i);
        Real r = std::sqrt(SQR(x) + SQR(y) + SQR(z));

        if (r < rcloud) {
          // uniform sphere with a constant-amplitude m = 2 seed
          Real den = 1.0 + amp*std::cos(2.0*std::atan2(y, x));
          phydro->u(IDN,k,j,i) = den;
          phydro->u(IM1,k,j,i) = -den*omega*y;   // solid body rotation about +z
          phydro->u(IM2,k,j,i) =  den*omega*x;
          phydro->u(IM3,k,j,i) = 0.0;
        } else {
          phydro->u(IDN,k,j,i) = damb;
          phydro->u(IM1,k,j,i) = 0.0;
          phydro->u(IM2,k,j,i) = 0.0;
          phydro->u(IM3,k,j,i) = 0.0;
        }

        if (NON_BAROTROPIC_EOS) {
          phydro->u(IEN,k,j,i) = igm1 * phydro->u(IDN,k,j,i)   // c_s = 1
              + 0.5*(SQR(phydro->u(IM1,k,j,i)) + SQR(phydro->u(IM2,k,j,i))
                   + SQR(phydro->u(IM3,k,j,i)))/phydro->u(IDN,k,j,i);
        }
      }
    }
  }
  return;
}
