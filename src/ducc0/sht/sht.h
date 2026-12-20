/*
 *  This code is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This code is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this code; if not, write to the Free Software
 *  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 */

/*! \file sht.h
 *  Functionality related to spherical harmonic transforms
 *
 *  \copyright Copyright (C) 2020-2025 Max-Planck-Society
 *  \author Martin Reinecke
 */

#ifndef DUCC0_SHT_H
#define DUCC0_SHT_H

#include <cmath>
#include <cstddef>
#include <string>
#include <complex>
#include "ducc0/infra/useful_macros.h"
#include "ducc0/infra/mav.h"
#include "ducc0/infra/type_concepts.h"

namespace DUCC0_NAMESPACE {

namespace detail_sht {

using namespace std;

enum SHT_mode { STANDARD, GRAD_ONLY, DERIV1 };

void get_gridweights(const string &type, const vmav<double,1> &wgt);
vmav<double,1> get_gridweights(const string &type, size_t nrings);

// returns the maximum l moment that can be safely stored (i.e. is guaranteed
// to be recoverable using analysis_2d) in a map with the specified geometry
// and number of rings.
size_t maximum_safe_l(const string &geometry, size_t ntheta);

template<DUCC0_FPSCALAR T> void alm2leg(  // associated Legendre transform
  const cmav<complex<T>,2> &alm, // (ncomp, lmidx)
  const vmav<complex<T>,3> &leg, // (ncomp, nrings, nm)
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mval, // (nm)
  const cmav<size_t,1> &mstart, // (nm)
  ptrdiff_t lstride,
  const cmav<double,1> &theta, // (nrings)
  size_t nthreads,
  SHT_mode mode,
  bool theta_interpol=false);
template<DUCC0_FPSCALAR T> void leg2alm(  // associated Legendre transform
  const vmav<complex<T>,2> &alm, // (ncomp, lmidx)
  const cmav<complex<T>,3> &leg, // (ncomp, nrings, nm)
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mval, // (nm)
  const cmav<size_t,1> &mstart, // (nm)
  ptrdiff_t lstride,
  const cmav<double,1> &theta, // (nrings)
  size_t nthreads,
  SHT_mode mode,
  bool theta_interpol=false);

template<DUCC0_FPSCALAR T> void map2leg(  // FFT
  const cmav<T,2> &map, // (ncomp, pix)
  const vmav<complex<T>,3> &leg, // (ncomp, nrings, mmax+1)
  const cmav<size_t,1> &nphi, // (nrings)
  const cmav<double,1> &phi0, // (nrings)
  const cmav<size_t,1> &ringstart, // (nrings)
  const cmav<double,1> &ringfactor, // (nrings)
  ptrdiff_t pixstride,
  size_t nthreads);
template<DUCC0_FPSCALAR T> void leg2map(  // FFT
  const vmav<T,2> &map, // (ncomp, pix)
  const cmav<complex<T>,3> &leg, // (ncomp, nrings, mmax+1)
  const cmav<size_t,1> &nphi, // (nrings)
  const cmav<double,1> &phi0, // (nrings)
  const cmav<size_t,1> &ringstart, // (nrings)
  const cmav<double,1> &ringfactor, // (nrings)
  ptrdiff_t pixstride,
  size_t nthreads);

template<DUCC0_FPSCALAR T> void synthesis(
  const cmav<complex<T>,2> &alm, // (ncomp, *)
  const vmav<T,2> &map, // (ncomp, *)
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const cmav<double,1> &theta, // (nrings)
  const cmav<size_t,1> &nphi, // (nrings)
  const cmav<double,1> &phi0, // (nrings)
  const cmav<size_t,1> &ringstart, // (nrings)
  const cmav<double,1> &ringfactor, // (nrings)
  ptrdiff_t pixstride,
  size_t nthreads,
  SHT_mode mode,
  bool theta_interpol=false);
template<DUCC0_FPSCALAR T> void synthesis_2d(
  const cmav<complex<T>,2> &alm,
  const vmav<T,3> &map,
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const string &geometry,
  double phi0,
  const cmav<double,1> &ringfactor, // (ntheta)
  size_t nthreads,
  SHT_mode mode);
template<DUCC0_FPSCALAR T, DUCC0_FPSCALAR Tloc> void synthesis_general(
  const cmav<complex<T>,2> &alm,
  const vmav<T,2> &map,
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const cmav<Tloc,2> &loc,
  double epsilon,
  double sigma_min, double sigma_max,
  size_t nthreads,
  SHT_mode mode,
  bool verbose=false);

template<DUCC0_FPSCALAR T> void adjoint_synthesis(
  const vmav<complex<T>,2> &alm, // (ncomp, *)
  const cmav<T,2> &map, // (ncomp, *)
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const cmav<double,1> &theta, // (nrings)
  const cmav<size_t,1> &nphi, // (nrings)
  const cmav<double,1> &phi0, // (nrings)
  const cmav<size_t,1> &ringstart, // (nrings)
  const cmav<double,1> &ringfactor, // (nrings)
  ptrdiff_t pixstride,
  size_t nthreads,
  SHT_mode mode,
  bool theta_interpol=false);
template<DUCC0_FPSCALAR T> void adjoint_synthesis_2d(
  const vmav<complex<T>,2> &alm,
  const cmav<T,3> &map,
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const string &geometry,
  double phi0,
  const cmav<double,1> &ringfactor, // (ntheta)
  size_t nthreads,
  SHT_mode mode);
template<DUCC0_FPSCALAR T, DUCC0_FPSCALAR Tloc> void adjoint_synthesis_general(
  const vmav<complex<T>,2> &alm,
  const cmav<T,2> &map,
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart,
  ptrdiff_t lstride,
  const cmav<Tloc,2> &loc,
  double epsilon,
  double sigma_min, double sigma_max,
  size_t nthreads,
  SHT_mode mode,
  bool verbose=false);

template<DUCC0_FPSCALAR T> tuple<size_t, size_t, double, double> pseudo_analysis(
  const vmav<complex<T>,2> &alm, // (ncomp, *)
  const cmav<T,2> &map, // (ncomp, *)
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const cmav<double,1> &theta, // (nrings)
  const cmav<size_t,1> &nphi, // (nrings)
  const cmav<double,1> &phi0, // (nrings)
  const cmav<size_t,1> &ringstart, // (nrings)
  const cmav<double,1> &ringfactor, // (nrings)
  ptrdiff_t pixstride,
  size_t nthreads,
  size_t maxiter,
  double epsilon,
  bool theta_interpol=false,
  bool alm_contains_initial_guess=false);
template<DUCC0_FPSCALAR T> void analysis_2d(
  const vmav<complex<T>,2> &alm,
  const cmav<T,3> &map,
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const string &geometry,
  double phi0,
  const cmav<double,1> &ringfactor, // (ntheta)
  size_t nthreads);
template<DUCC0_FPSCALAR T> tuple<size_t, size_t, double, double> pseudo_analysis_general(
  const vmav<complex<T>,2> &alm, // (ncomp, *)
  const cmav<T,2> &map, // (ncomp, npix)
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart,
  ptrdiff_t lstride,
  const cmav<double,2> &loc, // (npix,2)
  double sigma_min, double sigma_max,
  size_t nthreads,
  size_t maxiter,
  double epsilon,
  bool verbose=false,
  bool alm_contains_initial_guess=false);

template<DUCC0_FPSCALAR T> void adjoint_analysis_2d(
  const cmav<complex<T>,2> &alm,
  const vmav<T,3> &map,
  size_t spin,
  size_t lmax,
  const cmav<size_t,1> &mstart, // (mmax+1)
  ptrdiff_t lstride,
  const string &geometry,
  double phi0,
  const cmav<double,1> &ringfactor, // (ntheta)
  size_t nthreads);
}

using detail_sht::SHT_mode;
using detail_sht::STANDARD;
using detail_sht::GRAD_ONLY;
using detail_sht::DERIV1;
using detail_sht::get_gridweights;
using detail_sht::maximum_safe_l;
using detail_sht::alm2leg;
using detail_sht::leg2alm;
using detail_sht::map2leg;
using detail_sht::leg2map;
using detail_sht::synthesis;
using detail_sht::synthesis_2d;
using detail_sht::synthesis_general;
using detail_sht::adjoint_synthesis;
using detail_sht::adjoint_synthesis_2d;
using detail_sht::adjoint_synthesis_general;
using detail_sht::pseudo_analysis;
using detail_sht::analysis_2d;
using detail_sht::pseudo_analysis_general;
using detail_sht::adjoint_analysis_2d;
}

#endif
